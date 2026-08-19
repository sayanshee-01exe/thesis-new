#!/usr/bin/env python3
"""
Qwen2.5-VL-3B-Instruct object detection and recognition -> CSV.

Scope of this script (Phase 1 perception only):

    Image -> Qwen2.5-VL -> detected-object list -> CSV row

It performs *only* visual perception: object detection, recognition, subtype
identification, localization, visible-attribute extraction and OCR/price
reading. It deliberately does NOT do any of the following, because the
downstream thesis experiment must be able to attribute reasoning behaviour to
the reasoning stage rather than to the perception stage:

  * user-question answering
  * context-aware object selection
  * reasoning, ranking, comparison or filtering
  * cheapest / largest / safest / nearest / best selection
  * Phi-2 inference, fine-tuning or knowledge-graph lookup
  * action / verb / affordance association

The prompt is fixed and task-independent: every image in the dataset sees the
exact same instruction, so the perception output is a function of the image
alone.

Usage
-----
    python scripts/qwen_detect_objects_to_csv.py images/tools.png
    python scripts/qwen_detect_objects_to_csv.py dataset/images/
    python scripts/qwen_detect_objects_to_csv.py dataset/images/ --recursive
    python scripts/qwen_detect_objects_to_csv.py dataset/images/ \
        --output-csv results/experiment_1_objects.csv
    python scripts/qwen_detect_objects_to_csv.py dataset/images/ --overwrite
    python scripts/qwen_detect_objects_to_csv.py images/tools.png \
        --max-new-tokens 400

The run is resumable: every image is written to the CSV immediately, and a
re-run skips images that already succeeded.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from PIL import Image, UnidentifiedImageError
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "qwen2.5-vl-3b-instruct"
DEFAULT_OUTPUT_CSV = ROOT / "results" / "qwen_detected_objects.csv"

MODEL_NAME = "Qwen2.5-VL-3B-Instruct"


# ============================================================
# MODEL / MEMORY CONFIG  (memory-safe values for Apple Silicon)
# ============================================================

# Visual-token budget handed to the processor. Qwen counts tokens in 28x28
# pixel blocks, so these bound how much the vision encoder has to chew on.
MIN_PIXELS = 128 * 28 * 28
MAX_PIXELS = 384 * 28 * 28

# Extra guard applied with PIL before the processor ever sees the image.
MAX_IMAGE_SIDE = 1024

# Qwen2.5-VL vision patch size. Used to recover, from `image_grid_thw`, the
# exact resolution the vision encoder processed. See BOUNDING BOXES below.
VISION_PATCH_SIZE = 14

# One generation attempt per image. Automatic multi-attempt regeneration is
# intentionally absent: on a 1,000-image run each retry costs another full
# forward pass, and a failed row is cheap to retry selectively on a later run.
DEFAULT_MAX_NEW_TOKENS = 600

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


# ============================================================
# CSV CONFIG
# ============================================================

CSV_COLUMNS = [
    "image",
    "detected_objects",
    "inference_time_seconds",
    "raw_output",
]

STATUS_SUCCESS = "success"
STATUS_EMPTY = "empty_objects"
STATUS_PARSE_FAILURE = "parse_failure"
STATUS_INFERENCE_ERROR = "inference_error"
STATUS_IMAGE_ERROR = "image_error"

# The status values above still drive console output and the run summary, but
# they are no longer persisted: the CSV carries only image, detected_objects,
# inference_time_seconds and raw_output. Resume therefore reads success back
# off `detected_objects` -- see row_succeeded().

# raw_output can be a few kB of JSON; the csv module's default field cap is
# smaller than a pathological response, so raise it for reading.
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


# ============================================================
# FIXED TASK-INDEPENDENT PROMPT
# ============================================================

# One fixed prompt for every image. It carries no user question and no
# downstream task, by design -- see the module docstring.
DETECTION_PROMPT = """You are a visual object-detection and recognition module.

Inspect the image carefully and identify every distinct meaningful foreground object.

For every physical object:

- provide a broad object name;
- provide a more specific subtype when visually supported;
- provide a bounding box in the format [x1, y1, x2, y2];
- record directly visible attributes such as color, material, condition, brand, label, visible text, and price;
- provide a short factual visual description.

Rules:

- List every distinct meaningful physical object separately.
- List the same physical object only once.
- Do not include walls, floors, tables, shadows, reflections, or background surfaces as separate objects.
- Do not answer any user task.
- Do not recommend, rank, compare, filter, or select objects.
- Do not associate verbs, actions, affordances, or possible uses with objects.
- Do not infer hidden properties.
- Record only visually supported information.
- Return valid JSON only.
- Do not use markdown fences.
- Do not add commentary before or after the JSON.

Return exactly this structure:

{
  "objects": [
    {
      "name": "broad object category",
      "specific_type": "more specific visually supported subtype or empty string",
      "bounding_box": [x1, y1, x2, y2],
      "visible_attributes": {
        "attribute_name": "visible value"
      },
      "description": "short factual visual description"
    }
  ]
}"""


def build_prompt() -> str:
    """
    Return the single fixed, task-independent detection prompt.

    Takes no arguments by design: the same prompt must reach the model for
    every image in the dataset, and no task information may leak into the
    perception stage.
    """

    return DETECTION_PROMPT


# ============================================================
# DEVICE AND DTYPE
# ============================================================

DTYPE_BY_NAME = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def select_device_and_dtype() -> Tuple[str, torch.dtype]:
    """
    Choose the inference device and dtype.

    Default: float16 on MPS, float32 on CPU.

    WARNING -- known numerical hazard. Qwen2.5-VL is trained in bfloat16.
    float16 has a much smaller exponent range, and on long generations
    activations can overflow to inf/NaN partway through, after which argmax
    returns token id 0 and the response degenerates into a run of "!"
    characters. Such a row lands in the CSV as `parse_failure` with the
    degenerate text preserved in `raw_output`, so nothing is silently lost,
    but the image is wasted. If parse failures cluster on long, object-dense
    scenes, re-run with:

        PERCEPTION_DTYPE=bfloat16 python scripts/qwen_detect_objects_to_csv.py ...

    bfloat16 has the same exponent range as float32 and costs no extra memory.

    The PERCEPTION_DTYPE environment variable overrides the default and
    accepts exactly: float16, bfloat16, float32. Any other value is a hard
    error rather than a silent fallback -- a thesis run must never quietly
    use a dtype other than the one that was asked for.
    """

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    override = os.environ.get("PERCEPTION_DTYPE", "").strip().lower()

    if override:
        if override not in DTYPE_BY_NAME:
            raise ValueError(
                f"Invalid PERCEPTION_DTYPE={override!r}. "
                f"Expected one of: {', '.join(sorted(DTYPE_BY_NAME))}."
            )
        return device, DTYPE_BY_NAME[override]

    dtype = torch.float16 if device == "mps" else torch.float32

    return device, dtype


def load_model() -> Tuple[Any, Any, str, torch.dtype]:
    """
    Load Qwen2.5-VL-3B-Instruct and its processor exactly once per run.

    Raises on failure: a missing model or an unloadable checkpoint is not
    recoverable per-image, so it must stop the program rather than turn every
    row into an error.
    """

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Qwen model directory not found:\n  {MODEL_DIR}\n"
            f"Expected the local checkpoint at <project root>/qwen2.5-vl-3b-instruct/"
        )

    device, dtype = select_device_and_dtype()

    print(f"Loading {MODEL_NAME} on {device} ({dtype}) ...")

    if device == "mps" and dtype == torch.float16:
        print(
            "  note: float16 on MPS can overflow to NaN on long generations, "
            "collapsing the reply into repeated characters.\n"
            "        Set PERCEPTION_DTYPE=bfloat16 if parse failures cluster "
            "on object-dense images."
        )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )

    model = model.to(device)
    model.eval()

    processor = AutoProcessor.from_pretrained(
        MODEL_DIR,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
        use_fast=False,
    )

    print(f"Model loaded.\n")

    return model, processor, device, dtype


# ============================================================
# IMAGE PREPARATION
# ============================================================

def prepare_image(image_path: Path) -> Tuple[Image.Image, Tuple[int, int], Tuple[int, int]]:
    """
    Load an image and downscale it so neither side exceeds MAX_IMAGE_SIDE.

    Aspect ratio is preserved. `thumbnail` only ever shrinks, so small images
    pass through untouched.

    Returns (image, original_size, processed_size) with sizes as (w, h).
    """

    image = Image.open(image_path)
    image = image.convert("RGB")

    original_size = image.size

    image.thumbnail(
        (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE),
        Image.Resampling.LANCZOS,
    )

    return image, original_size, image.size


# ============================================================
# INFERENCE
# ============================================================

def model_input_resolution(inputs: Any) -> Optional[Tuple[int, int]]:
    """
    Recover the (w, h) resolution the vision encoder actually processed.

    The processor applies its own smart-resize under min_pixels/max_pixels, so
    this generally differs from the PIL image size handed in. `image_grid_thw`
    reports the patch grid, and multiplying by the vision patch size recovers
    the pixel resolution the model saw. See BOUNDING BOXES below for why that
    matters.
    """

    grid = inputs.get("image_grid_thw")

    if grid is None:
        return None

    try:
        values = grid[0].tolist()
    except (AttributeError, IndexError, TypeError):
        return None

    if len(values) != 3:
        return None

    _, grid_h, grid_w = values

    return (int(grid_w) * VISION_PATCH_SIZE, int(grid_h) * VISION_PATCH_SIZE)


def release_memory(device: str) -> None:
    """Drop cached blocks after each image so a long run does not creep upward."""

    gc.collect()

    if device == "mps":
        torch.mps.empty_cache()


def run_qwen_detection(
    model: Any,
    processor: Any,
    device: str,
    image: Image.Image,
    max_new_tokens: int,
) -> Tuple[str, float, Optional[Tuple[int, int]]]:
    """
    Run one greedy generation pass for a single image.

    Batch size is 1 and exactly one attempt is made. Returns
    (raw_output, inference_time_seconds, model_input_size).
    """

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": build_prompt()},
            ],
        }
    ]

    text_prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=[text_prompt],
        images=[image],
        padding=True,
        return_tensors="pt",
    )

    input_size = model_input_resolution(inputs)

    inputs = inputs.to(device)

    started = time.time()

    try:
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )

        # Decode only the newly generated tokens: everything up to the length
        # of the input ids is the prompt echoed back.
        trimmed = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]

        raw_output = processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        elapsed = time.time() - started

    finally:
        # Free the activation-heavy tensors before the next image regardless of
        # whether generation succeeded.
        del inputs
        try:
            del generated_ids
        except NameError:
            pass
        release_memory(device)

    return raw_output, elapsed, input_size


# ============================================================
# BOUNDING BOXES
# ============================================================
#
# COORDINATE CONVENTION
# ---------------------
# Qwen2.5-VL emits absolute pixel coordinates in the order [x1, y1, x2, y2],
# with the origin at the top-left corner, x growing rightwards and y growing
# downwards.
#
# The crucial detail is *which* image those pixels refer to. The coordinates
# are expressed in the model-input space -- the resolution produced by the
# processor's smart-resize under min_pixels/max_pixels -- and NOT in the space
# of the PIL image passed in. Those two differ whenever smart-resize changes
# the resolution, which is the normal case here.
#
# So there are three spaces in play:
#
#   original space   the image file on disk
#   processed space  after prepare_image()'s MAX_IMAGE_SIDE thumbnail
#   model space      after the processor's smart-resize; what Qwen sees,
#                    recovered via image_grid_thw * VISION_PATCH_SIZE
#
# Boxes are validated in model space and then linearly rescaled into processed
# space, so every box stored in the CSV is expressed against the processed
# image size. Rescaling is a pure geometric transform -- it uses no semantic
# assumption about what the object is.

def _is_number(value: Any) -> bool:
    """True for real numbers, excluding bool (bool is an int subclass)."""

    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _box_fits(box: Sequence[float], size: Tuple[int, int]) -> bool:
    """True if a geometrically valid box lies inside `size` (w, h)."""

    x1, y1, x2, y2 = box
    width, height = size

    return x1 >= 0 and y1 >= 0 and x2 <= width and y2 <= height


def validate_bounding_box(
    raw_box: Any,
    model_input_size: Optional[Tuple[int, int]],
    processed_size: Tuple[int, int],
) -> List[int]:
    """
    Validate a model-emitted bounding box and express it in processed space.

    Accepts only [x1, y1, x2, y2]. A box is valid when:
      * it is a list/tuple of exactly 4 entries,
      * every entry is numeric,
      * x1 < x2 and y1 < y2,
      * no coordinate is negative,
      * the box lies within the relevant image space.

    The relevant space is model space when it could be recovered, with a
    fallback to processed space for the case where a response quotes
    processed-image coordinates instead. If neither space accepts the box it
    is rejected and [] is returned -- coordinates are never fabricated or
    semantically repaired.
    """

    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        return []

    if not all(_is_number(value) for value in raw_box):
        return []

    x1, y1, x2, y2 = (float(value) for value in raw_box)

    # Degenerate or inverted boxes are rejected rather than reordered:
    # swapping corners would be a guess about what the model meant.
    if not (x1 < x2 and y1 < y2):
        return []

    if x1 < 0 or y1 < 0:
        return []

    box = (x1, y1, x2, y2)

    if model_input_size and _box_fits(box, model_input_size):
        scale_x = processed_size[0] / model_input_size[0]
        scale_y = processed_size[1] / model_input_size[1]
        box = (x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y)

    elif _box_fits(box, processed_size):
        # Already in processed space; nothing to rescale.
        pass

    else:
        return []

    # Round to integer pixels and clamp to the processed frame. This absorbs
    # float rounding from the rescale only -- it cannot rescue an out-of-frame
    # box, which was already rejected above.
    width, height = processed_size

    result = [
        max(0, min(width, int(round(box[0])))),
        max(0, min(height, int(round(box[1])))),
        max(0, min(width, int(round(box[2])))),
        max(0, min(height, int(round(box[3])))),
    ]

    # Rounding can collapse a sub-pixel-thin box into a zero-area one.
    if result[0] >= result[2] or result[1] >= result[3]:
        return []

    return result


# ============================================================
# OBJECT RECORD VALIDATION
# ============================================================

def _clean_text(value: Any) -> str:
    """Coerce a model-supplied scalar to a trimmed string; non-scalars -> ''."""

    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    if _is_number(value):
        return str(value)

    return ""


def clean_visible_attributes(raw_attributes: Any) -> Dict[str, str]:
    """
    Normalise `visible_attributes` into a flat dict of non-empty strings.

    Always returns a dict. Empty keys and empty values are dropped. Nested
    structures are serialised rather than discarded, so nothing the model
    actually observed is lost.
    """

    if not isinstance(raw_attributes, dict):
        return {}

    cleaned: Dict[str, str] = {}

    for raw_key, raw_value in raw_attributes.items():
        key = _clean_text(raw_key)

        if not key:
            continue

        if isinstance(raw_value, (list, tuple)):
            value = ", ".join(
                part for part in (_clean_text(item) for item in raw_value) if part
            )
        elif isinstance(raw_value, dict):
            value = json.dumps(raw_value, ensure_ascii=False)
        else:
            value = _clean_text(raw_value)

        if not value:
            continue

        cleaned[key] = value

    return cleaned


def validate_object_record(
    raw_object: Any,
    model_input_size: Optional[Tuple[int, int]],
    processed_size: Tuple[int, int],
) -> Optional[Dict[str, Any]]:
    """
    Normalise one model-emitted object into the final schema.

    Returns None when the record carries no usable identity (no name), which
    is the only rejection applied. Object identities are never semantically
    corrected, and no missing object is ever invented.
    """

    if not isinstance(raw_object, dict):
        return None

    name = _clean_text(raw_object.get("name"))

    if not name:
        return None

    specific_type = _clean_text(raw_object.get("specific_type"))

    # A subtype that merely repeats the broad name carries no extra
    # information; the schema wants an empty string in that case.
    if specific_type.lower() == name.lower():
        specific_type = ""

    return {
        # Placeholder: assign_object_ids() overwrites this with the sequential
        # id, so any id the model invented is discarded.
        "object_id": "",
        "name": name,
        "specific_type": specific_type,
        "bounding_box": validate_bounding_box(
            raw_object.get("bounding_box"),
            model_input_size,
            processed_size,
        ),
        "visible_attributes": clean_visible_attributes(
            raw_object.get("visible_attributes")
        ),
        "description": _clean_text(raw_object.get("description")),
    }


def assign_object_ids(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Assign sequential ids O1, O2, O3, ... overwriting any model-supplied id."""

    for index, record in enumerate(records, start=1):
        record["object_id"] = f"O{index}"

    return records


# ============================================================
# JSON PARSING
# ============================================================

def _strip_code_fences(text: str) -> str:
    """Remove accidental ```json / ``` markers the prompt asked the model to omit."""

    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    return cleaned.strip()


def parse_model_output(
    raw_output: str,
    model_input_size: Optional[Tuple[int, int]] = None,
    processed_size: Tuple[int, int] = (0, 0),
) -> List[Dict[str, Any]]:
    """
    Parse a raw Qwen response into a validated, sequentially-numbered list.

    Steps, in order:
      1. strip surrounding whitespace,
      2. remove accidental ```json / ``` fences,
      3. json.loads() the whole response,
      4. on failure, retry on the span from the first "{" to the last "}",
      5. require a dict,
      6. require an "objects" list,
      7. validate every object record,
      8. assign sequential object ids,
      9. return the cleaned list.

    Raises ValueError when the response cannot be parsed, so the caller can
    record it as `parse_failure` with the raw output preserved. No semantic
    repair of the JSON is attempted.
    """

    if not isinstance(raw_output, str) or not raw_output.strip():
        raise ValueError("model returned an empty response")

    cleaned = _strip_code_fences(raw_output)

    payload: Any = None

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start == -1 or end == -1 or end <= start:
            raise ValueError("no JSON object found in model output")

        try:
            payload = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError as error:
            raise ValueError(f"malformed JSON in model output: {error}") from error

    if not isinstance(payload, dict):
        raise ValueError(
            f"expected a JSON object at the top level, got {type(payload).__name__}"
        )

    if "objects" not in payload:
        raise ValueError("model output has no 'objects' key")

    raw_objects = payload["objects"]

    if not isinstance(raw_objects, list):
        raise ValueError(
            f"'objects' must be a list, got {type(raw_objects).__name__}"
        )

    records: List[Dict[str, Any]] = []

    for raw_object in raw_objects:
        record = validate_object_record(raw_object, model_input_size, processed_size)

        if record is not None:
            records.append(record)

    return assign_object_ids(records)


# ============================================================
# IMAGE DISCOVERY
# ============================================================

def normalize_image_path(path: Path) -> str:
    """
    Return the CSV key for an image: project-relative POSIX path when the file
    lives under the project root, otherwise the absolute POSIX path.

    Stability matters more than prettiness here -- this string is the identity
    used for resume and de-duplication, so it must be identical across runs
    regardless of the working directory the script was launched from.
    """

    resolved = path.resolve()

    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def collect_image_paths(target: Path, recursive: bool) -> List[Path]:
    """
    Resolve the positional argument into a sorted list of image paths.

    A file is returned as a single-element list; a directory is scanned with
    glob (or rglob under --recursive) and filtered by supported extension.
    Sorting makes the processing order deterministic, so an interrupted run
    resumes predictably.
    """

    if not target.exists():
        raise FileNotFoundError(f"Input path does not exist: {target}")

    if target.is_file():
        if target.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported image extension {target.suffix!r}. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
        return [target]

    if not target.is_dir():
        raise ValueError(f"Input path is neither a file nor a directory: {target}")

    pattern = "*"
    candidates = target.rglob(pattern) if recursive else target.glob(pattern)

    images = [
        path
        for path in candidates
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    return sorted(images, key=lambda item: item.as_posix())


# ============================================================
# DURATION FORMATTING
# ============================================================

def format_duration(seconds: float) -> str:
    """
    Format a duration compactly: '42s', '5m 12s', '2h 18m', '1d 3h'.

    Only the two most significant units are shown -- on a multi-hour run the
    seconds column is noise.
    """

    if seconds is None or seconds < 0 or seconds != seconds:  # NaN-safe
        return "unknown"

    total = int(round(seconds))

    if total < 60:
        return f"{total}s"

    minutes, secs = divmod(total, 60)

    if minutes < 60:
        return f"{minutes}m {secs}s"

    hours, minutes = divmod(minutes, 60)

    if hours < 24:
        return f"{hours}h {minutes}m"

    days, hours = divmod(hours, 24)

    return f"{days}d {hours}h"


# ============================================================
# CSV PERSISTENCE
# ============================================================

def load_existing_rows(csv_path: Path) -> "dict[str, Dict[str, str]]":
    """
    Read an existing CSV into an ordered dict keyed by normalized image path.

    Insertion order is preserved so rewriting the file keeps rows in their
    original order. A missing file yields an empty dict. Rows without an
    `image` value are dropped, since they have no usable identity.

    Raises on an unreadable file: continuing would risk overwriting completed
    work with a fresh, empty CSV.
    """

    rows: "dict[str, Dict[str, str]]" = {}

    if not csv_path.exists():
        return rows

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)

        for record in reader:
            key = (record.get("image") or "").strip()

            if not key:
                continue

            rows[key] = {column: (record.get(column) or "") for column in CSV_COLUMNS}

    return rows


def row_succeeded(record: Dict[str, str]) -> bool:
    """
    Decide from a stored CSV row alone whether that image succeeded.

    The CSV no longer carries a `status` column, so success is recovered from
    `detected_objects`. This is an exact reconstruction rather than a guess:
    process_one_image() reports `success` if and only if the parsed object
    list is non-empty, and every failure path (image_error, inference_error,
    parse_failure, empty_objects) returns an empty list. So a non-empty
    detected_objects array is equivalent to status == success.

    A row whose JSON is unreadable counts as failed, so a corrupted cell gets
    retried rather than silently accepted.
    """

    raw = (record.get("detected_objects") or "").strip()

    if not raw:
        return False

    try:
        objects = json.loads(raw)
    except json.JSONDecodeError:
        return False

    return isinstance(objects, list) and len(objects) > 0


def should_skip_image(
    key: str,
    existing_rows: "dict[str, Dict[str, str]]",
    overwrite: bool,
    skip_failures: bool,
) -> bool:
    """
    Decide whether an already-present image should be skipped.

    Priority order:
      --overwrite      reprocess everything, ignoring existing rows.
      --skip-failures  skip any image already present, successful or not.
      default          skip rows that produced objects, retry rows that did
                       not (the four failure statuses all store an empty
                       detected_objects array -- see row_succeeded()).
    """

    if overwrite:
        return False

    record = existing_rows.get(key)

    if record is None:
        return False

    if skip_failures:
        return True

    return row_succeeded(record)


def upsert_result_row(
    rows: "dict[str, Dict[str, str]]",
    result: Dict[str, Any],
) -> Dict[str, str]:
    """
    Insert or replace the row for one image, keyed by normalized path.

    Replacing in place is what keeps a re-run (or --overwrite) from appending
    a duplicate row for an image that is already in the file.
    """

    row = {
        "image": result["image"],
        "detected_objects": json.dumps(result["objects"], ensure_ascii=False),
        "inference_time_seconds": (
            f"{result['inference_time_seconds']:.3f}"
            if result.get("inference_time_seconds") is not None
            else ""
        ),
        "raw_output": result.get("raw_output", "") or "",
    }

    rows[result["image"]] = row

    return row


def write_rows_atomically(csv_path: Path, rows: "dict[str, Dict[str, str]]") -> None:
    """
    Write the complete CSV via a temporary file and an atomic replace.

    The sequence is: write all rows to a sibling temp file, flush, fsync,
    then os.replace() onto the target. os.replace is atomic within a
    filesystem, so a crash mid-write leaves the previous complete CSV intact
    rather than a truncated one. The header is written exactly once.
    """

    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Same directory as the target, so os.replace stays within one filesystem.
    temp_path = csv_path.with_name(f".{csv_path.name}.tmp")

    with temp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()

        for row in rows.values():
            writer.writerow(row)

        handle.flush()
        os.fsync(handle.fileno())

    os.replace(temp_path, csv_path)


# ============================================================
# CONSOLE OUTPUT
# ============================================================

SEPARATOR = "=" * 60


def print_objects(objects: List[Dict[str, Any]]) -> None:
    """Print the detected objects in a readable, per-object block format."""

    print(f"Objects detected: {len(objects)}")

    for record in objects:
        print()
        print(record["object_id"])
        print(f"name: {record['name']}")
        print(f"specific_type: {record['specific_type']}")
        print(f"bounding_box: {record['bounding_box']}")

        print("visible_attributes:")

        if record["visible_attributes"]:
            for key, value in record["visible_attributes"].items():
                print(f"  {key}: {value}")
        else:
            print("  (none)")

        print()
        print("description:")
        print(record["description"] or "(none)")


# ============================================================
# PER-IMAGE PROCESSING
# ============================================================

def _describe_exception(error: BaseException) -> str:
    """Render an exception as a single-line, CSV-safe message."""

    text = f"{type(error).__name__}: {error}".strip()
    text = " ".join(text.split())

    return text[:2000]


def process_one_image(
    model: Any,
    processor: Any,
    device: str,
    image_path: Path,
    key: str,
    max_new_tokens: int,
) -> Dict[str, Any]:
    """
    Run the full perception pipeline for one image and return a result dict.

    Never raises for a per-image problem: every failure mode is converted into
    a result carrying a status and an error message, so one bad image cannot
    stop a 1,000-image run. Raw output is preserved whenever the model
    produced any.
    """

    result: Dict[str, Any] = {
        "image": key,
        "objects": [],
        "status": STATUS_IMAGE_ERROR,
        "error_message": "",
        "inference_time_seconds": None,
        "raw_output": "",
        "processed_size": None,
    }

    # --- Stage 1: load and downscale ---------------------------------------
    try:
        image, _original_size, processed_size = prepare_image(image_path)
        result["processed_size"] = processed_size
    except (UnidentifiedImageError, OSError, ValueError) as error:
        result["status"] = STATUS_IMAGE_ERROR
        result["error_message"] = _describe_exception(error)
        return result

    # --- Stage 2: generate --------------------------------------------------
    try:
        raw_output, elapsed, model_input_size = run_qwen_detection(
            model,
            processor,
            device,
            image,
            max_new_tokens,
        )
        result["raw_output"] = raw_output
        result["inference_time_seconds"] = elapsed

    except Exception as error:  # noqa: BLE001 - one image must never kill the run
        # Catches MPS backend failures and out-of-memory conditions (both
        # surface as RuntimeError on Apple Silicon), MemoryError, and anything
        # else the backend throws. A single image must never end the run.
        result["status"] = STATUS_INFERENCE_ERROR
        result["error_message"] = _describe_exception(error)
        return result

    finally:
        image.close()

    # --- Stage 3: parse and validate ---------------------------------------
    try:
        objects = parse_model_output(raw_output, model_input_size, processed_size)
    except ValueError as error:
        # Raw output is already stored, so a parse failure stays fully
        # recoverable offline without re-running inference.
        result["status"] = STATUS_PARSE_FAILURE
        result["error_message"] = _describe_exception(error)
        return result

    result["objects"] = objects
    result["status"] = STATUS_SUCCESS if objects else STATUS_EMPTY

    if not objects:
        result["error_message"] = "model returned an empty objects list"

    return result


# ============================================================
# SUMMARY
# ============================================================

def print_final_summary(
    stats: Dict[str, Any],
    csv_path: Path,
    interrupted: bool,
) -> None:
    """Print the end-of-run report."""

    times: List[float] = stats["inference_times"]
    mean_time = sum(times) / len(times) if times else None

    print()
    print(SEPARATOR)
    print("RUN SUMMARY" + (" (INTERRUPTED)" if interrupted else ""))
    print(SEPARATOR)
    print()
    print(f"Images discovered: {stats['discovered']}")
    print(f"Images skipped: {stats['skipped']}")
    print(f"Images attempted: {stats['attempted']}")
    print(f"Successful: {stats[STATUS_SUCCESS]}")
    print(f"Empty results: {stats[STATUS_EMPTY]}")
    print(f"Parse failures: {stats[STATUS_PARSE_FAILURE]}")
    print(f"Inference errors: {stats[STATUS_INFERENCE_ERROR]}")
    print(f"Image errors: {stats[STATUS_IMAGE_ERROR]}")

    if mean_time is not None:
        print(f"Mean inference time: {mean_time:.2f} seconds")
    else:
        print("Mean inference time: n/a")

    print(f"Total elapsed time: {format_duration(time.time() - stats['started_at'])}")
    print(f"CSV: {normalize_image_path(csv_path)}")

    if interrupted:
        print()
        print("Interrupted by user. All completed rows were saved; re-run the")
        print("same command to resume from where it stopped.")


# ============================================================
# CLI
# ============================================================

def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the command-line interface."""

    parser = argparse.ArgumentParser(
        prog="qwen_detect_objects_to_csv.py",
        description=(
            "Detect and describe objects in images with Qwen2.5-VL-3B-Instruct "
            "and store the results in a CSV. Perception only: no user question, "
            "no reasoning, no object selection."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  %(prog)s images/tools.png\n"
            "  %(prog)s dataset/images/\n"
            "  %(prog)s dataset/images/ --recursive\n"
            "  %(prog)s dataset/images/ --output-csv results/experiment_1_objects.csv\n"
            "  %(prog)s dataset/images/ --overwrite\n"
            "  %(prog)s images/tools.png --max-new-tokens 400\n"
        ),
    )

    parser.add_argument(
        "input",
        metavar="IMAGE_OR_DIRECTORY",
        type=Path,
        help="a single image file, or a directory of images",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help=f"CSV destination (default: {DEFAULT_OUTPUT_CSV.relative_to(ROOT)})",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help=f"generation budget per image (default: {DEFAULT_MAX_NEW_TOKENS})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="reprocess every selected image, replacing existing rows in place",
    )
    parser.add_argument(
        "--skip-failures",
        action="store_true",
        help="skip every image already in the CSV, including failed rows",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="search nested directories as well",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="print one progress line per image instead of the full object dump",
    )

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point. Returns a process exit code."""

    args = build_arg_parser().parse_args(argv)

    if args.max_new_tokens < 1:
        print("Error: --max-new-tokens must be at least 1", file=sys.stderr)
        return 2

    # --- Discover images ----------------------------------------------------
    try:
        image_paths = collect_image_paths(args.input, args.recursive)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    if not image_paths:
        print(f"No supported images found in: {args.input}")
        print(f"Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        return 1

    csv_path = args.output_csv if args.output_csv.is_absolute() else Path.cwd() / args.output_csv
    csv_path = csv_path.resolve()

    # --- Load prior results, then decide what still needs work ---------------
    try:
        rows = load_existing_rows(csv_path)
    except (OSError, csv.Error) as error:
        # Unrecoverable: proceeding would overwrite completed work.
        print(f"Error: cannot read existing CSV {csv_path}: {error}", file=sys.stderr)
        return 1

    pending: List[Tuple[Path, str]] = []
    skipped = 0

    for path in image_paths:
        key = normalize_image_path(path)

        if should_skip_image(key, rows, args.overwrite, args.skip_failures):
            skipped += 1
            continue

        pending.append((path, key))

    print(SEPARATOR)
    print("QWEN2.5-VL OBJECT DETECTION -> CSV")
    print(SEPARATOR)
    print(f"Input:        {args.input}")
    print(f"Discovered:   {len(image_paths)} image(s)")
    print(f"Already done: {skipped} (skipped)")
    print(f"To process:   {len(pending)}")
    print(f"Output CSV:   {csv_path}")
    print()

    stats: Dict[str, Any] = {
        "discovered": len(image_paths),
        "skipped": skipped,
        "attempted": 0,
        STATUS_SUCCESS: 0,
        STATUS_EMPTY: 0,
        STATUS_PARSE_FAILURE: 0,
        STATUS_INFERENCE_ERROR: 0,
        STATUS_IMAGE_ERROR: 0,
        "inference_times": [],
        "started_at": time.time(),
    }

    if not pending:
        print("Nothing to do: every discovered image is already in the CSV.")
        print_final_summary(stats, csv_path, interrupted=False)
        return 0

    # --- Load the model exactly once for the whole run -----------------------
    try:
        model, processor, device, _dtype = load_model()
    except Exception as error:  # noqa: BLE001 - model loading failure is fatal
        print(f"Error: failed to load the model: {error}", file=sys.stderr)
        return 1

    total = len(pending)
    interrupted = False

    try:
        for index, (path, key) in enumerate(pending, start=1):
            if not args.quiet:
                print()
                print(SEPARATOR)
                print(f"[{index}/{total}] IMAGE: {path.name}")
                print(SEPARATOR)
                print()

            result = process_one_image(
                model,
                processor,
                device,
                path,
                key,
                args.max_new_tokens,
            )

            stats["attempted"] += 1
            stats[result["status"]] += 1

            if result["inference_time_seconds"] is not None:
                stats["inference_times"].append(result["inference_time_seconds"])

            # Persist immediately: the row is durable before the next image
            # starts, so an interruption never loses completed work.
            upsert_result_row(rows, result)

            try:
                write_rows_atomically(csv_path, rows)
            except OSError as error:
                print(f"Error: cannot write CSV {csv_path}: {error}", file=sys.stderr)
                print_final_summary(stats, csv_path, interrupted=False)
                return 1

            times = stats["inference_times"]
            average = sum(times) / len(times) if times else None
            remaining = average * (total - index) if average is not None else None

            if args.quiet:
                print(
                    f"[{index}/{total}] {key} | {result['status']} | "
                    f"{len(result['objects'])} objects | "
                    f"{(result['inference_time_seconds'] or 0):.2f}s | "
                    f"eta {format_duration(remaining) if remaining is not None else 'unknown'}"
                )
            else:
                if result["processed_size"]:
                    print(f"Processed image size: {result['processed_size']}")

                print_objects(result["objects"])

                print()
                print(f"Status: {result['status']}")

                if result["error_message"]:
                    print(f"Error: {result['error_message']}")

                if result["inference_time_seconds"] is not None:
                    print(
                        f"Inference time: {result['inference_time_seconds']:.2f} seconds"
                    )

                if average is not None:
                    print(f"Average time: {average:.2f} seconds")

                print(
                    "Estimated remaining time: "
                    f"{format_duration(remaining) if remaining is not None else 'unknown'}"
                )
                print(f"CSV saved to: {normalize_image_path(csv_path)}")

    except KeyboardInterrupt:
        # Every completed row is already on disk; just stop cleanly.
        interrupted = True
        print()
        print("Interrupted.")

    print_final_summary(stats, csv_path, interrupted)

    return 130 if interrupted else 0


if __name__ == "__main__":
    sys.exit(main())
