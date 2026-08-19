"""
Phase 1 -- Task-independent visual perception module.

Pipeline position
-----------------
    Image
    -> [ OBJECT PERCEPTION ]        <-- this file, and only this file
    -> General Object-Action Knowledge Base
    -> User Action Matching
    -> Candidate Filtering
    -> Attribute Filtering / Ranking
    -> Final Response

Only the first stage is implemented here.

Scope
-----
Given ONLY an image, this module answers:

    1. What distinct objects are visible?
    2. Where is each object located?
    3. What is each object?
    4. What specific subtype is visually identifiable?
    5. What visible information/attributes belong to each object?

The user task/question is NEVER shown to the perception model, so a single
perception result stays reusable across arbitrary downstream tasks.

This module does NOT rank, compare, recommend, filter, or reason about
affordances, suitability, safety, edibility, or price. Those belong to later
project stages.

Python here only loads the model, prepares images, runs inference, parses and
validates JSON, normalizes object IDs, validates bounding boxes, measures
latency/memory, prints and saves results. It performs no semantic reasoning.

Usage
-----
Predefined test images:
    python scripts/perception_qwen.py 1
    python scripts/perception_qwen.py 2
    python scripts/perception_qwen.py 3
    python scripts/perception_qwen.py 4
    python scripts/perception_qwen.py 5

All predefined images in one run (model loaded once):
    python scripts/perception_qwen.py all

Custom image:
    python scripts/perception_qwen.py path/to/image.png

Options:
    --no-overlay          do not write the bounding-box overlay image
    --max-new-tokens N    generation budget (default 1024)

Results
-------
    results/perception/<image_stem>.json
    results/perception/overlays/<image_stem>_boxes.png   (if boxes survived validation)
"""

import argparse
import gc
import json
import os
import re
import resource
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

QWEN_DIR = ROOT / "qwen2.5-vl-3b-instruct"

RESULTS_DIR = ROOT / "results/perception"
OVERLAY_DIR = RESULTS_DIR / "overlays"

# Image lookup order. The thesis text refers to data/images/, while the
# current working copy keeps them in images/. Both are supported so no
# existing file has to be moved.
IMAGE_SEARCH_DIRS = [
    ROOT / "data/images",
    ROOT / "images",
]


# ============================================================
# MODEL / MEMORY CONFIG  (memory-safe values for Apple Silicon)
# ============================================================

MODEL_NAME = "Qwen2.5-VL-3B-Instruct"

MIN_PIXELS = 128 * 28 * 28
MAX_PIXELS = 512 * 28 * 28

# Extra guard applied before Qwen preprocessing.
MAX_IMAGE_SIDE = 1280

# Scenes with many text-bearing objects overrun a 1024-token budget, and a
# truncated response costs whole objects. Raised again to 2048 once the prompt
# began asking for every text block on an object rather than just the product
# name: the transcriptions grew, and a cluttered scene was hitting 1536.
# Unused budget is not paid for -- generation stops at the EOS token.
DEFAULT_MAX_NEW_TOKENS = 800
DEFAULT_GENERATION_ATTEMPTS = 1

# Qwen2.5-VL vision patch size; used to recover the exact resolution the
# model actually saw from `image_grid_thw`.
VISION_PATCH_SIZE = 14


# ============================================================
# VALIDATION CONFIG
# ============================================================

MAX_FIELD_CHARS = 500

# A box smaller than this fraction of the image area is treated as degenerate.
MIN_BOX_AREA_FRACTION = 1e-5

# Boxes may overhang the image edge by this fraction before being rejected;
# small overhangs are clamped instead of discarded.
BOX_OVERHANG_TOLERANCE = 0.05

# IoU above which two records are *flagged* (never silently merged) as a
# possible duplicate detection, for later evaluation.
DUPLICATE_IOU_THRESHOLD = 0.85

RULE = "=" * 78


# ============================================================
# TEST IMAGES  (no user questions -- perception is task-independent)
# ============================================================

TEST_IMAGES = [
    "bottles_5drinks.png",
    "expired_beverage.png",
    "tools.png",
    "allergens_items.png",
    "closest_tool_tight_screw.png",
]


# ============================================================
# FIXED TASK-INDEPENDENT PERCEPTION PROMPT
# ============================================================
#
# One fixed prompt is used for every image. It contains no task, no question,
# no verb, and no hint about downstream usage.
#
# `bbox_2d` is deliberately the box key: it is the key Qwen2.5-VL is trained
# to emit for grounding, so staying on that name measurably improves box
# quality over an invented key such as "bounding_box". The parser renames it
# to `bounding_box` for the Phase 1 output schema.

PERCEPTION_PROMPT = """You are a visual perception module. Inspect this image carefully and produce a complete object-level inventory of what is visible.

Your job is observation only.

For every distinct meaningful foreground object in the image:
- Identify the most specific object subtype that the image visually supports, and put it in "specific_type".
- Identify the broad category that subtype belongs to, and put it in "general_category".
- Localize the object with a bounding box in absolute pixel coordinates [x1, y1, x2, y2] of this image, where x1 < x2 and y1 < y2.
- Read any visible label, brand, price, or printed text on that object, and record the text exactly as printed.
- Attach each piece of visible text to the object it physically belongs to.
- Record the directly observable attributes of that object.
- Write a short factual description of its visible appearance.

Every object needs BOTH identity fields, and they are two different levels of the same identity.

Write "specific_type" first, as the most specific identity the image visually justifies. Then write "general_category" by taking that specific type and deleting its qualifying words, leaving one broad everyday category word:
- specific_type "office chair" -> general_category "chair"
- specific_type "leather handbag" -> general_category "bag"
- specific_type "running shoe" -> general_category "shoe"
- specific_type "desk lamp" -> general_category "lamp"
- specific_type "claw hammer" -> general_category "hammer"

"general_category" must always be one broad word, never a compound like "office chair". "specific_type" must always be narrower than "general_category", never broader: with general_category "hammer", a specific_type of "claw hammer" is right and "hand tool" or "tool" is wrong. If the image does not visually justify any narrower kind, leave "specific_type" as an empty string and still fill in "general_category".

READING TEXT IS MANDATORY. Look at every object, and at any tag, label, sticker, sign, or packaging attached to it or resting directly beside it. If you can see any text, number, price, brand, date, or ingredient list, you must transcribe it exactly as printed into that object's "visible_attributes". Never leave visible text unrecorded, and never attach one object's text to a different object. Put a price in a "price" key, a brand in a "brand" key, and the full transcription in a "visible_text" key.

Most objects carry MORE THAN ONE block of text: a large brand or product name, and further smaller lines printed elsewhere on the same object. Transcribe all of them, not only the largest. Read the small print: dates, weights, volumes, counts, warnings, and any statement of what the object contains, wherever it sits on the object -- above the main label, below it, or off to one side. "visible_text" must contain every line you can read on that object, joined together in one string. Give a prominent secondary line its own key as well, for example a date line in an "expiry_text" key and a contents or ingredient line in an "ingredient_text" key. An object whose only transcribed text is its product name has been read incompletely.

"visible_attributes" is a free-form dictionary describing that one object. Choose keys that fit that particular object, and use different keys for different kinds of object. Beyond any text you transcribed, record its visible colour and, where the image shows them, the materials and construction of its distinct parts. Possible keys include brand, label, visible_text, price, color, state, condition, material, handle_color, handle_material, head_material, blade, cap_state, package_state, ingredient_text, expiry_text. Whatever visible detail appears in the description must also appear as an attribute. Do not include a key whose value would be empty, unknown, or a filler phrase, and do not pad an entry with generic values such as "round" or "medium".

Rules:
- List each distinct physical object separately, as its own entry.
- Do not list the same physical object twice.
- Do not list background, surfaces, walls, shadows, or reflections as objects.
- Record only what is directly visible. Do not guess hidden or implied properties.
- Omit any field you cannot support with visible evidence instead of inventing a value.
- Do not answer any question or task.
- Do not rank, compare, recommend, choose, or judge the objects.
- Do not state what an object is used for, what can be done with it, or what it is suitable for.

Return ONLY valid JSON. Fill every entry as completely as the image allows, at the level of detail shown here:
{
  "scene_summary": "short factual description of the scene",
  "objects": [
    {
      "specific_type": "leather handbag",
      "general_category": "bag",
      "bbox_2d": [x1, y1, x2, y2],
      "visible_attributes": {
        "price": "$45.00",
        "brand": "MILANO",
        "visible_text": "MILANO $45.00",
        "color": "tan",
        "material": "leather",
        "handle_color": "dark brown"
      },
      "description": "A tan leather handbag with dark brown handles and a MILANO label."
    },
    {
      "specific_type": "office chair",
      "general_category": "chair",
      "bbox_2d": [x1, y1, x2, y2],
      "visible_attributes": {
        "color": "black",
        "material": "mesh back, padded fabric seat",
        "base": "five-spoke chrome base on castors"
      },
      "description": "A black office chair with a mesh back and a chrome castor base."
    }
  ]
}

Those two entries show the required level of detail, not the contents of this image. Describe only the objects actually present in this image, with attribute keys chosen to fit them.

Do not use markdown fences. Do not add commentary before or after the JSON."""


# ============================================================
# SMALL HELPERS
# ============================================================

def header(title):
    print("\n" + RULE)
    print(title)
    print(RULE)


def truncate(text, limit=MAX_FIELD_CHARS):
    text = str(text if text is not None else "").strip()

    if len(text) <= limit:
        return text

    return text[:limit].rstrip() + " ..."


def normalize_key(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def peak_rss_gb():
    """Peak resident set size of this process, in GB."""

    # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    if sys.platform != "darwin":
        peak *= 1024

    return round(peak / (1024 ** 3), 3)


# Running maximum of the MPS driver allocation. torch exposes only an
# instantaneous reading, so the value is sampled at the point of peak usage --
# immediately after generation, before the cache is released -- and the
# largest reading seen so far is kept.
_mps_peak_bytes = 0


def sample_mps_memory():
    """Sample MPS driver allocation and update the running maximum."""

    global _mps_peak_bytes

    if not torch.backends.mps.is_available():
        return

    try:
        _mps_peak_bytes = max(
            _mps_peak_bytes,
            torch.mps.driver_allocated_memory(),
        )
    except Exception:
        pass


def mps_peak_gb():
    """Peak observed MPS driver allocation in GB, or None when not on MPS."""

    if not torch.backends.mps.is_available():
        return None

    return round(_mps_peak_bytes / (1024 ** 3), 3)


def resolve_image_path(argument):
    """
    Resolve a CLI argument into an image path.

    Accepts a 1-based test-image index or an explicit path.
    """

    text = str(argument).strip()

    if text.isdigit():
        index = int(text)

        if not 1 <= index <= len(TEST_IMAGES):
            raise ValueError(
                f"Test image index must be 1..{len(TEST_IMAGES)}, got {index}."
            )

        return find_test_image(TEST_IMAGES[index - 1])

    path = Path(text).expanduser()

    if not path.is_absolute():
        candidate = (ROOT / path).resolve()

        if candidate.exists():
            return candidate

    if not path.exists():
        raise FileNotFoundError(f"Image not found: {text}")

    return path.resolve()


def find_test_image(filename):
    for directory in IMAGE_SEARCH_DIRS:
        candidate = directory / filename

        if candidate.exists():
            return candidate.resolve()

    searched = "\n  ".join(str(d) for d in IMAGE_SEARCH_DIRS)

    raise FileNotFoundError(
        f"Test image '{filename}' not found in:\n  {searched}"
    )


# ============================================================
# MODEL LOADING
# ============================================================

def select_dtype(device):
    """
    Pick the inference dtype.

    bfloat16 on MPS, not float16. Qwen2.5-VL is trained in bfloat16, and
    float16 has far less exponent range: activations overflow to inf/NaN part
    way through a long generation, after which argmax returns token id 0 and
    the response degenerates into a run of "!" characters. It survives short
    replies, which is what makes it easy to miss -- it surfaced here only on
    the longer multi-object JSON responses. bfloat16 has the same exponent
    range as float32 and costs no extra memory.

    Set PERCEPTION_DTYPE=float16 to reproduce the original setting.
    """

    override = os.environ.get("PERCEPTION_DTYPE", "").strip().lower()

    if override:
        return {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }.get(override, torch.float32)

    if device != "mps":
        return torch.float32

    if torch.backends.mps.is_available():
        return torch.bfloat16

    return torch.float32


def load_model():
    """Load Qwen2.5-VL-3B-Instruct and its processor."""

    if not QWEN_DIR.exists():
        raise FileNotFoundError(f"Qwen model folder not found:\n{QWEN_DIR}")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = select_dtype(device)

    print(f"Loading {MODEL_NAME} on {device} ({dtype}) ...")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_DIR,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)

    model.eval()

    processor = AutoProcessor.from_pretrained(
        QWEN_DIR,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
        use_fast=False,
    )

    return model, processor, device


# ============================================================
# IMAGE PREPARATION
# ============================================================

def prepare_image(image_path):
    """
    Load an image and downscale it so that neither side exceeds
    MAX_IMAGE_SIDE. Aspect ratio is preserved.

    Returns (image, original_size, processed_size) with sizes as (w, h).
    """

    image = Image.open(image_path).convert("RGB")

    original_size = image.size

    image.thumbnail(
        (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE),
        Image.Resampling.LANCZOS,
    )

    return image, original_size, image.size


# ============================================================
# PROMPT
# ============================================================

def build_perception_prompt():
    """
    Return the single fixed, task-independent perception prompt.

    It takes no arguments by design: the same prompt must be used for every
    image, and no task information may reach the perception model.
    """

    return PERCEPTION_PROMPT


# ============================================================
# INFERENCE
# ============================================================

def run_qwen_perception(
    model,
    processor,
    device,
    image,
    prompt,
    max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
):
    """
    Run one perception pass.

    Returns (raw_text, info) where info carries the resolution the model
    actually saw, which defines the coordinate space of any emitted boxes.
    """

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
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

    model_input_size = model_input_resolution(inputs)

    inputs = {
        key: (value.to(device) if isinstance(value, torch.Tensor) else value)
        for key, value in inputs.items()
    }

    started = time.perf_counter()

    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )

    elapsed = time.perf_counter() - started

    # Peak allocation point: after generation, before the cache is released.
    sample_mps_memory()

    input_length = inputs["input_ids"].shape[1]
    trimmed = generated[:, input_length:]

    raw_text = processor.batch_decode(
        trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()

    generated_tokens = int(trimmed.shape[1])
    hit_token_limit = generated_tokens >= max_new_tokens

    del inputs
    del generated
    del trimmed

    gc.collect()

    if device == "mps":
        torch.mps.empty_cache()

    info = {
        "inference_time_seconds": round(elapsed, 2),
        "model_input_size": model_input_size,
        "generated_tokens": generated_tokens,
        "hit_token_limit": hit_token_limit,
    }

    return raw_text, info


def model_input_resolution(inputs):
    """
    Recover the (w, h) resolution the vision encoder actually processed.

    The processor applies its own smart-resize under min_pixels/max_pixels, so
    this generally differs from the PIL image size. Qwen2.5-VL emits box
    coordinates in *this* space, which is why it has to be recovered.
    """

    grid = inputs.get("image_grid_thw")

    if grid is None:
        return None

    grid = grid[0].tolist()

    if len(grid) != 3:
        return None

    _, grid_h, grid_w = grid

    return [int(grid_w) * VISION_PATCH_SIZE, int(grid_h) * VISION_PATCH_SIZE]


# ============================================================
# JSON PARSING
# ============================================================

def detect_degenerate_output(raw_text):
    """
    Detect a collapsed generation.

    A long run of one repeated character -- classically "!!!!!!", token id 0 --
    means the logits went to NaN mid-generation rather than that the model
    described the scene badly. The two look identical in a parse failure, so
    they are distinguished explicitly: this one points at the dtype, not the
    prompt. See select_dtype().
    """

    match = re.search(r"(\S)\1{19,}", raw_text)

    if not match:
        return None

    return (
        f"model output collapsed into a repeated {match.group(1)!r} run, "
        f"which indicates numerical instability (NaN logits) rather than a "
        f"perception failure -- check the inference dtype"
    )


def parse_perception_json(raw_text):
    """
    Parse the model output into a dict.

    Structural parsing only -- no semantic repair, no task reasoning.

    Returns (data, warnings). `data` is None only when nothing at all could be
    recovered.
    """

    text = raw_text.strip()

    # Strip accidental markdown fences.
    text = re.sub(r"^\s*```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```\s*$", "", text)

    candidates = [text]

    if "{" in text and "}" in text:
        candidates.append(text[text.find("{"): text.rfind("}") + 1])

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue

        if isinstance(data, dict):
            return data, []

    # Strict parsing failed. A single malformed field -- a garbled box, a
    # missing bracket, a truncated tail -- otherwise discards every correctly
    # produced object in the response, so fall back to recovering the
    # individual object blocks. This is JSON-level salvage only: no value is
    # repaired, invented, or reinterpreted.
    return salvage_perception_json(text)


def salvage_perception_json(text):
    """
    Recover whatever survives from a response that is not valid JSON.

    Each brace-balanced block inside the response is parsed independently;
    blocks that are themselves malformed are dropped and counted.
    """

    warnings = ["Model output was not valid JSON; recovered it block by block."]

    scene_summary = ""

    match = re.search(r'"scene_summary"\s*:\s*"((?:[^"\\]|\\.)*)"', text)

    if match:
        try:
            scene_summary = json.loads(f'"{match.group(1)}"')
        except json.JSONDecodeError:
            scene_summary = match.group(1)

    objects = []
    dropped = 0
    repaired = 0
    boxes_discarded = 0

    for block in iter_brace_blocks(text):
        # Skip the document wrapper; only per-object blocks are salvaged.
        if '"objects"' in block:
            continue

        if (
            '"name"' not in block
            and '"specific_type"' not in block
            and '"general_category"' not in block
        ):
            continue

        try:
            parsed = json.loads(block)
        except json.JSONDecodeError:
            attempt = repair_bbox_field(block)

            if attempt is None:
                dropped += 1
                continue

            candidate, box_discarded = attempt

            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                dropped += 1
                continue

            if box_discarded:
                boxes_discarded += 1
            else:
                repaired += 1

        if isinstance(parsed, dict):
            objects.append(parsed)

    if repaired:
        warnings.append(
            f"repaired the bbox syntax of {repaired} object block(s)"
        )

    if boxes_discarded:
        warnings.append(
            f"{boxes_discarded} object block(s) had an unrecoverable bbox; "
            f"the record was kept without a box"
        )

    if dropped:
        warnings.append(
            f"{dropped} malformed object block(s) could not be recovered "
            f"and were dropped"
        )

    if not objects:
        return None, ["Model did not return parseable JSON."]

    warnings.append(f"recovered {len(objects)} object block(s)")

    return {"scene_summary": scene_summary, "objects": objects}, warnings


def repair_bbox_field(block):
    """
    Repair the one malformation the model produces often enough to matter:
    a garbled `bbox_2d` field that breaks JSON syntax, such as

        "bbox_2d Rectangle(378, 114, 460, 382)",
        "bbox_2d": [66 @(663, 126, 686, 323),

    An otherwise complete, correct object record is lost to this, so the line
    is rewritten as `"bbox_2d": [a, b, c, d]` using the model's own four
    numbers. Syntax is repaired; no coordinate is invented or altered.

    The line is only trusted when it carries exactly four numbers. The second
    example above carries five, so which four are the box is a guess -- there
    the box is discarded and the rest of the record kept, since dropping an
    unreliable box is required but dropping a real detection is not.

    Returns (repaired_block, box_discarded), or None when there is no
    repairable bbox line.
    """

    lines = block.splitlines()
    changed = False
    box_discarded = False

    for index, line in enumerate(lines):
        if "bbox_2d" not in line:
            continue

        # Scan only past the key, so the "2" in "bbox_2d" is not read as a
        # coordinate.
        tail = line[line.rindex("bbox_2d") + len("bbox_2d"):]

        numbers = re.findall(r"-?\d+(?:\.\d+)?", tail)

        indent = line[: len(line) - len(line.lstrip())]
        trailing = "," if line.rstrip().endswith(",") else ""

        if len(numbers) == 4:
            value = "[" + ", ".join(numbers) + "]"
        else:
            value = "null"
            box_discarded = True

        lines[index] = f'{indent}"bbox_2d": {value}{trailing}'
        changed = True

    if not changed:
        return None

    return "\n".join(lines), box_discarded


def iter_brace_blocks(text):
    """
    Yield every brace-balanced `{...}` substring at every nesting depth,
    ignoring braces that appear inside JSON string literals.

    Nested blocks matter: a response can be brace-balanced overall and still
    fail to parse because of one bad value, in which case the intact object
    blocks are only reachable by descending into the wrapper.
    """

    starts = []
    in_string = False
    escaped = False

    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False

            continue

        if char == '"':
            in_string = True
        elif char == "{":
            starts.append(index)
        elif char == "}" and starts:
            yield text[starts.pop(): index + 1]


# ============================================================
# BOUNDING-BOX VALIDATION
# ============================================================

def validate_bounding_box(raw_box, model_input_size, processed_size):
    """
    Validate one raw box and map it into the processed-image pixel space.

    Qwen2.5-VL is trained to emit absolute pixel coordinates in the space of
    the image the vision encoder saw (`model_input_size`). Two other
    conventions are accepted defensively, since a 3B model does drift:
    0-1 fractions and 0-1000 normalized coordinates. The convention is
    inferred from the magnitudes, never assumed.

    Returns (box_pixels, box_normalized, reason). Both boxes are None when the
    box is unusable -- coordinates are never fabricated or repaired into
    plausibility.
    """

    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        return None, None, "box is not a 4-element list"

    try:
        values = [float(value) for value in raw_box]
    except (TypeError, ValueError):
        return None, None, "box contains non-numeric values"

    if any(value != value for value in values):  # NaN
        return None, None, "box contains NaN"

    if any(value < 0 for value in values):
        return None, None, "box has negative coordinates"

    reference_w, reference_h = (
        model_input_size if model_input_size else processed_size
    )

    largest = max(values)

    fits_reference = (
        max(values[0], values[2]) <= reference_w * (1 + BOX_OVERHANG_TOLERANCE)
        and max(values[1], values[3]) <= reference_h * (1 + BOX_OVERHANG_TOLERANCE)
    )

    if largest <= 1.0:
        # 0-1 fractions.
        norm = list(values)
    elif fits_reference:
        # Absolute pixels in the model-input space (the expected case).
        norm = [
            values[0] / reference_w,
            values[1] / reference_h,
            values[2] / reference_w,
            values[3] / reference_h,
        ]
    elif largest <= 1000.0:
        # 0-1000 normalized (Qwen2-VL style fallback).
        norm = [value / 1000.0 for value in values]
    else:
        return None, None, "box coordinates exceed the image bounds"

    # Clamp small overhangs; reject anything degenerate.
    norm = [min(max(value, 0.0), 1.0) for value in norm]

    x1, y1, x2, y2 = norm

    if not x1 < x2:
        return None, None, "invalid box: x1 >= x2"

    if not y1 < y2:
        return None, None, "invalid box: y1 >= y2"

    if (x2 - x1) * (y2 - y1) < MIN_BOX_AREA_FRACTION:
        return None, None, "degenerate box: near-zero area"

    processed_w, processed_h = processed_size

    box_pixels = [
        int(round(x1 * processed_w)),
        int(round(y1 * processed_h)),
        int(round(x2 * processed_w)),
        int(round(y2 * processed_h)),
    ]

    box_normalized = [round(value, 4) for value in norm]

    return box_pixels, box_normalized, None


def box_iou(box_a, box_b):
    """IoU of two normalized boxes."""

    inter_x1 = max(box_a[0], box_b[0])
    inter_y1 = max(box_a[1], box_b[1])
    inter_x2 = min(box_a[2], box_b[2])
    inter_y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)

    intersection = inter_w * inter_h

    if intersection <= 0:
        return 0.0

    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


# ============================================================
# OBJECT RECORD VALIDATION
# ============================================================

def validate_object_record(raw_object, model_input_size, processed_size):
    """
    Coerce one raw model object into the Phase 1 record schema.

    Type validation and field normalization only. Returns (record, warnings),
    with record None when the entry carries no usable identity.
    """

    warnings = []

    if not isinstance(raw_object, dict):
        return None, ["dropped a non-object entry in 'objects'"]

    # The model is asked for "general_category" rather than "name": the word
    # "name" reads to it as "what is this called", which reliably pulls the
    # subtype into the wrong field. "name" is accepted as a fallback.
    name = truncate(
        raw_object.get("general_category") or raw_object.get("name", "")
    )

    specific_type = truncate(raw_object.get("specific_type", ""))

    if not name and not specific_type:
        return None, ["dropped an object entry with no name"]

    if not name and specific_type:
        # Keep the entry rather than lose a detection; the identity error is
        # left visible for evaluation instead of being silently corrected.
        name = specific_type
        warnings.append(
            f"object '{specific_type}' had no 'name'; reused specific_type"
        )

    if specific_type and normalize_key(specific_type) == normalize_key(name):
        specific_type = ""

    # --- visible attributes -------------------------------------------------
    raw_attributes = raw_object.get("visible_attributes", {})

    attributes = {}

    if isinstance(raw_attributes, dict):
        for key, value in raw_attributes.items():
            key = str(key).strip()

            if not key:
                continue

            if isinstance(value, (list, tuple)):
                value = ", ".join(
                    str(item).strip() for item in value if str(item).strip()
                )
            elif isinstance(value, dict):
                value = json.dumps(value, ensure_ascii=False)
            elif isinstance(value, bool):
                value = "yes" if value else "no"

            value = truncate(value)

            # Drop empty / unknown placeholders so no empty keys survive.
            if not value or normalize_key(value) in {
                "none",
                "n a",
                "na",
                "null",
                "unknown",
                "not visible",
                "not applicable",
                "empty",
            }:
                continue

            attributes[key] = value

    elif raw_attributes:
        warnings.append(
            f"object '{name}': 'visible_attributes' was not a dict; dropped"
        )

    # --- bounding box -------------------------------------------------------
    raw_box = raw_object.get("bbox_2d", raw_object.get("bounding_box"))

    box_pixels = None
    box_normalized = None
    box_status = "absent"

    if raw_box is not None:
        box_pixels, box_normalized, reason = validate_bounding_box(
            raw_box,
            model_input_size,
            processed_size,
        )

        if box_pixels is None:
            box_status = "rejected"
            warnings.append(f"object '{name}': {reason}; box dropped")
        else:
            box_status = "ok"

    record = {
        "object_id": "",
        "name": name,
        "specific_type": specific_type,
        "bounding_box": box_pixels if box_pixels else [],
        "bounding_box_normalized": box_normalized if box_normalized else [],
        "bounding_box_status": box_status,
        "visible_attributes": attributes,
        "description": truncate(raw_object.get("description", "")),
    }

    return record, warnings


def assign_object_ids(records):
    """Assign sequential O1..On IDs, overriding whatever the model produced."""

    for index, record in enumerate(records, start=1):
        record["object_id"] = f"O{index}"

    return records


def flag_possible_duplicates(records):
    """
    Flag -- never merge -- record pairs that look like the same physical
    object detected twice.

    Duplicate detection is a Phase 1 evaluation metric, so duplicates are
    reported rather than silently removed.
    """

    warnings = []

    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            first, second = records[i], records[j]

            box_a = first["bounding_box_normalized"]
            box_b = second["bounding_box_normalized"]

            if not box_a or not box_b:
                continue

            iou = box_iou(box_a, box_b)

            if iou >= DUPLICATE_IOU_THRESHOLD:
                warnings.append(
                    f"possible duplicate detection: "
                    f"{first['object_id']} ({first['name']}) and "
                    f"{second['object_id']} ({second['name']}) overlap "
                    f"at IoU {iou:.2f}"
                )

    return warnings


# ============================================================
# PERCEPTION (single image, end to end)
# ============================================================

def generate_perception(
    model,
    processor,
    device,
    image,
    prompt,
    max_new_tokens,
    attempts,
):
    """
    Generate a perception response, retrying a structurally corrupt one.

    Returns (attempt, attempt_log). The chosen attempt is the first clean one,
    or -- if none is clean -- the least damaged, ranked purely on structural
    integrity. See DEFAULT_GENERATION_ATTEMPTS.
    """

    best = None
    attempt_log = []

    for index in range(1, attempts + 1):
        raw_text, info = run_qwen_perception(
            model,
            processor,
            device,
            image,
            prompt,
            max_new_tokens=max_new_tokens,
        )

        degenerate = detect_degenerate_output(raw_text)
        data, parse_warnings = parse_perception_json(raw_text)

        parsed_cleanly = data is not None and not parse_warnings
        truncated = info["hit_token_limit"]

        recovered = len(data.get("objects", [])) if isinstance(data, dict) else 0

        attempt = {
            "raw_text": raw_text,
            "info": info,
            "data": data,
            "parse_warnings": parse_warnings,
            "degenerate": degenerate,
            "clean": parsed_cleanly and not degenerate and not truncated,
            "rank": (
                degenerate is None,
                data is not None,
                parsed_cleanly,
                not truncated,
                recovered,
            ),
        }

        attempt_log.append(
            {
                "attempt": index,
                "generated_tokens": info["generated_tokens"],
                "inference_time_seconds": info["inference_time_seconds"],
                "parsed_cleanly": parsed_cleanly,
                "degenerate": bool(degenerate),
                "truncated": truncated,
                "object_blocks": recovered,
            }
        )

        if best is None or attempt["rank"] > best["rank"]:
            best = attempt

        if attempt["clean"]:
            break

        if index < attempts:
            print(
                f"  attempt {index} produced a structurally corrupt "
                f"response; regenerating ..."
            )

    return best, attempt_log


def perceive_image(
    model,
    processor,
    device,
    image_path,
    max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
    attempts=DEFAULT_GENERATION_ATTEMPTS,
):  # noqa: C901
    """Run the full perception pass for one image and build the result dict."""

    image, original_size, processed_size = prepare_image(image_path)

    prompt = build_perception_prompt()

    attempt, attempt_log = generate_perception(
        model,
        processor,
        device,
        image,
        prompt,
        max_new_tokens,
        attempts,
    )

    raw_text = attempt["raw_text"]
    info = attempt["info"]
    data = attempt["data"]
    parse_warnings = attempt["parse_warnings"]

    warnings = []

    if len(attempt_log) > 1:
        warnings.append(
            f"regenerated {len(attempt_log) - 1} time(s) after a structurally "
            f"corrupt response; kept "
            f"{'a clean' if attempt['clean'] else 'the least damaged'} attempt"
        )

    if attempt["degenerate"]:
        warnings.append(attempt["degenerate"])

    warnings.extend(parse_warnings)
    records = []
    scene_summary = ""
    parse_status = "ok"

    # Truncation matters even when parsing succeeds: the salvage path can
    # return a clean set of records while the objects that would have followed
    # the cut-off were never generated at all.
    if info["hit_token_limit"]:
        warnings.append(
            "generation hit the token limit; the response is truncated and "
            "objects may be missing"
        )

    if data is None:
        parse_status = "failed"
    else:
        scene_summary = truncate(data.get("scene_summary", ""))

        raw_objects = data.get("objects")

        if not isinstance(raw_objects, list):
            parse_status = "failed"
            warnings.append("JSON has no valid 'objects' list.")
        else:
            for raw_object in raw_objects:
                record, record_warnings = validate_object_record(
                    raw_object,
                    info["model_input_size"],
                    processed_size,
                )

                warnings.extend(record_warnings)

                if record is not None:
                    records.append(record)

            if not records:
                parse_status = "empty"
            elif parse_warnings:
                parse_status = "recovered"
            else:
                parse_status = "ok"

    assign_object_ids(records)
    warnings.extend(flag_possible_duplicates(records))

    boxed = sum(1 for record in records if record["bounding_box"])

    result = {
        "image": Path(image_path).name,
        "image_path": str(image_path),
        "original_image_size": list(original_size),
        "processed_image_size": list(processed_size),
        "model": MODEL_NAME,
        "device": device,
        "inference_time_seconds": info["inference_time_seconds"],
        "scene_summary": scene_summary,
        "objects": records,
        "raw_model_output": raw_text,

        # ---- diagnostics for later, separately implemented evaluation ----
        "perception_meta": {
            "prompt_is_task_independent": True,
            "dtype": str(next(model.parameters()).dtype).replace("torch.", ""),
            "generation_attempts": len(attempt_log),
            "attempt_log": attempt_log,
            "total_inference_time_seconds": round(
                sum(entry["inference_time_seconds"] for entry in attempt_log), 2
            ),
            "perception_prompt": prompt,
            "parse_status": parse_status,
            "object_count": len(records),
            "objects_with_bounding_box": boxed,
            "generated_tokens": info["generated_tokens"],
            "hit_token_limit": info["hit_token_limit"],
            "max_new_tokens": max_new_tokens,
            "model_input_size": info["model_input_size"],
            "bounding_box_coordinate_space": (
                "absolute pixels in the processed-image space given by "
                "'processed_image_size' (origin top-left, [x1, y1, x2, y2]); "
                "'bounding_box_normalized' holds the same box as 0-1 "
                "fractions of image width/height"
            ),
            "min_pixels": MIN_PIXELS,
            "max_pixels": MAX_PIXELS,
            "max_image_side": MAX_IMAGE_SIDE,
            "peak_process_rss_gb": peak_rss_gb(),
            "peak_mps_driver_memory_gb": mps_peak_gb(),
            "warnings": warnings,
        },
    }

    return result, image


# ============================================================
# OUTPUT
# ============================================================

def print_perception_results(result):
    """Print one perception result in the Phase 1 console format."""

    meta = result["perception_meta"]

    print(f"\nIMAGE: {result['image']}\n")
    print(f"Original image size: {tuple(result['original_image_size'])}")
    print(f"Processed image size: {tuple(result['processed_image_size'])}")

    if meta["model_input_size"]:
        print(f"Model input size: {tuple(meta['model_input_size'])}")

    if result["scene_summary"]:
        print(f"\nScene summary: {result['scene_summary']}")

    print(f"\nObjects detected: {len(result['objects'])}")

    for record in result["objects"]:
        print(f"\n\n{record['object_id']}")
        print(f"name: {record['name']}")
        print(f"specific_type: {record['specific_type']}")

        if record["bounding_box"]:
            print(f"bounding_box: {record['bounding_box']}")
        else:
            print(f"bounding_box: [] ({record['bounding_box_status']})")

        print("visible_attributes:")

        if record["visible_attributes"]:
            for key, value in record["visible_attributes"].items():
                print(f"  {key}: {value}")
        else:
            print("  (none)")

        print("\ndescription:")
        print(record["description"] or "(none)")

    print(f"\n\nInference time: {result['inference_time_seconds']:.2f} seconds")

    if meta["generation_attempts"] > 1:
        print(
            f"Generation attempts: {meta['generation_attempts']} "
            f"(total {meta['total_inference_time_seconds']:.2f} seconds)"
        )

    if meta["peak_mps_driver_memory_gb"] is not None:
        print(f"Peak MPS memory: {meta['peak_mps_driver_memory_gb']:.2f} GB")

    print(f"Peak process RSS: {meta['peak_process_rss_gb']:.2f} GB")

    if meta["parse_status"] != "ok":
        print(f"\nParse status: {meta['parse_status'].upper()}")

    if meta["warnings"]:
        print("\nWarnings:")

        for warning in meta["warnings"]:
            print(f"  - {warning}")


def save_results(result, image_stem):
    """Write the perception JSON and return its path."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RESULTS_DIR / f"{image_stem}.json"

    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)

    return output_path


def save_overlay(result, image, image_stem):
    """
    Draw validated boxes on the processed image.

    Debugging/inspection aid for judging localization quality. It reads the
    already-produced result and never feeds back into perception.
    """

    boxed = [record for record in result["objects"] if record["bounding_box"]]

    if not boxed:
        return None

    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)

    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)

    palette = [
        (255, 59, 48),
        (52, 199, 89),
        (0, 122, 255),
        (255, 149, 0),
        (175, 82, 222),
        (255, 45, 145),
        (90, 200, 250),
        (255, 214, 10),
    ]

    for index, record in enumerate(boxed):
        x1, y1, x2, y2 = record["bounding_box"]
        color = palette[index % len(palette)]

        draw.rectangle([x1, y1, x2, y2], outline=color, width=4)

        label = f"{record['object_id']} {record['name']}"

        text_box = draw.textbbox((x1 + 3, y1 + 3), label)
        draw.rectangle(text_box, fill=color)
        draw.text((x1 + 3, y1 + 3), label, fill=(255, 255, 255))

    output_path = OVERLAY_DIR / f"{image_stem}_boxes.png"
    canvas.save(output_path)

    return output_path


# ============================================================
# MAIN
# ============================================================

def print_usage():
    print(__doc__.strip())
    print("\nPredefined test images:")

    for index, filename in enumerate(TEST_IMAGES, start=1):
        print(f"  {index}  {filename}")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Phase 1 task-independent visual perception "
            "with Qwen2.5-VL-3B-Instruct."
        ),
        add_help=True,
    )

    parser.add_argument(
        "target",
        nargs="?",
        help="test image index (1-5), 'all', or a path to an image",
    )

    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="do not write the bounding-box overlay image",
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help=f"generation budget (default {DEFAULT_MAX_NEW_TOKENS})",
    )

    parser.add_argument(
        "--attempts",
        type=int,
        default=DEFAULT_GENERATION_ATTEMPTS,
        help=(
            f"maximum generation attempts per image, retried only on a "
            f"structurally corrupt response (default "
            f"{DEFAULT_GENERATION_ATTEMPTS}; use 1 to disable)"
        ),
    )

    args = parser.parse_args()

    if not args.target:
        print_usage()
        return 0

    if args.target.strip().lower() == "all":
        image_paths = [find_test_image(name) for name in TEST_IMAGES]
    else:
        image_paths = [resolve_image_path(args.target)]

    model, processor, device = load_model()

    for image_path in image_paths:
        header(f"PERCEPTION: {image_path.name}")

        result, image = perceive_image(
            model,
            processor,
            device,
            image_path,
            max_new_tokens=args.max_new_tokens,
            attempts=max(1, args.attempts),
        )

        print_perception_results(result)

        output_path = save_results(result, image_path.stem)
        print(f"\nSaved: {output_path.relative_to(ROOT)}")

        if not args.no_overlay:
            overlay_path = save_overlay(result, image, image_path.stem)

            if overlay_path:
                print(f"Saved: {overlay_path.relative_to(ROOT)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
