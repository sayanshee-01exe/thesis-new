# Phase 1 — Task-independent visual perception

Stage 1 of the pipeline:

```
Image
-> [ OBJECT PERCEPTION ]        <-- implemented
-> General Object-Action Knowledge Base
-> User Action Matching
-> Candidate Filtering
-> Attribute Filtering / Ranking
-> Final Response
```

Nothing after the first stage is implemented. No knowledge base, no verb/action
association, no semantic matching, no candidate filtering, no cheapest/safest
selection, no Phi-2 reasoning, no task answering.

## What this stage answers

Given **only** an image:

1. What distinct objects are visible?
2. Where is each object located?
3. What is each object?
4. What specific subtype is visually identifiable?
5. What visible information belongs to each object?

The user's task or question is never given to the model, so one perception run
stays reusable for any downstream task.

## Files

| Path | Role |
| --- | --- |
| `scripts/perception_qwen.py` | Perception + inference. Loads Qwen, runs it, parses, validates, saves. |
| `scripts/evaluate_perception.py` | Evaluation only. Never loads the model. |
| `scripts/test_evaluate_perception.py` | Self-checks for the evaluator. Run it after editing the scoring. |
| `data/annotations/<stem>.json` | Hand-written ground truth. Never reaches the model. |
| `results/perception/<stem>.json` | Perception output, including the raw model response. |
| `results/perception/overlays/<stem>_boxes.png` | Validated boxes drawn on the processed image. |
| `results/evaluation/<stem>.json` | Per-image scores. |
| `results/evaluation/summary.json` | Aggregate scores. |
| `results/perception_baseline/`, `results/evaluation_baseline/` | The pre-prompt-change run, kept for the comparison below. |

Only the three `scripts/*.py` files above were added or changed. No Florence or
Qwen + Phi-2 experiment scripts exist inside this project directory, so there
was nothing of theirs to touch; if they live elsewhere on disk they are
untouched too.

## Running

```bash
python scripts/perception_qwen.py 1      # bottles_5drinks.png
python scripts/perception_qwen.py 2      # expired_beverage.png
python scripts/perception_qwen.py 3      # tools.png
python scripts/perception_qwen.py 4      # allergens_items.png
python scripts/perception_qwen.py 5      # closest_tool_tight_screw.png

python scripts/perception_qwen.py all                    # all five, model loaded once
python scripts/perception_qwen.py path/to/image.png      # any image

python scripts/evaluate_perception.py    # score every annotated image
python scripts/evaluate_perception.py 3  # score one

python scripts/test_evaluate_perception.py   # check the evaluator itself
```

Options: `--no-overlay`, `--max-new-tokens N`, `--attempts N` for perception;
`--iou-threshold F`, `--quiet`, `--results-dir DIR`, `--output-dir DIR` for
evaluation.

Perception needs an environment with torch and transformers; evaluation and its
tests need neither.

## Model and device

`Qwen2.5-VL-3B-Instruct` from the local `qwen2.5-vl-3b-instruct/` folder, on
Apple Silicon MPS when available, under `torch.inference_mode()`.

Memory-safe settings are unchanged:

```python
MIN_PIXELS = 128 * 28 * 28
MAX_PIXELS = 512 * 28 * 28
MAX_IMAGE_SIDE = 1280
```

### One deviation: dtype

The brief specified `float16` on MPS. The implementation uses **bfloat16**,
overridable with `PERCEPTION_DTYPE=float16`.

Under float16, long multi-object JSON responses degenerated part way through
into a run of `!` characters. That is token id 0 returned by argmax after the
activations overflowed to inf/NaN: Qwen2.5-VL is trained in bfloat16, and
float16 has far less exponent range. Short replies survive, which is what makes
it easy to miss — it only surfaced on the longer responses this stage needs.
bfloat16 has float32's exponent range at the same memory cost.

`detect_degenerate_output()` still watches for the collapse and reports it as a
numerical fault rather than a perception failure, so a dtype regression cannot
be silently misread as the model describing a scene badly.

## Output schema

```json
{
  "image": "",
  "original_image_size": [],
  "processed_image_size": [],
  "model": "Qwen2.5-VL-3B-Instruct",
  "inference_time_seconds": 0.0,
  "scene_summary": "",
  "objects": [
    {
      "object_id": "O1",
      "name": "",
      "specific_type": "",
      "bounding_box": [],
      "bounding_box_normalized": [],
      "bounding_box_status": "ok | rejected | absent",
      "visible_attributes": {},
      "description": ""
    }
  ],
  "raw_model_output": "",
  "perception_meta": {}
}
```

`raw_model_output` preserves the complete untouched model response.
`perception_meta` carries the diagnostics evaluation needs: parse status,
attempt log, token counts, latency, peak memory, and the exact prompt used.

### Bounding-box coordinate system

`bounding_box` is **absolute pixels in the processed-image space**, i.e. the
space given by `processed_image_size`, origin top-left, `[x1, y1, x2, y2]`.

`bounding_box_normalized` carries the same box as 0–1 fractions of image width
and height, which is what evaluation compares against and what survives any
later change of resize policy.

This needs care, because three pixel spaces are in play:

1. the original image (e.g. 2816×1536),
2. the processed image after `MAX_IMAGE_SIDE` downscaling (e.g. 1280×698),
3. the resolution the vision encoder actually saw after the processor's own
   smart-resize under `min_pixels`/`max_pixels` (e.g. 840×448).

Qwen2.5-VL emits coordinates in space 3, not space 2. That resolution is
recovered from `image_grid_thw` in `model_input_resolution()` and used as the
reference frame before mapping into the processed space. Skipping that step
silently shrinks every box by the ratio between the two.

`validate_bounding_box()` also accepts 0–1 fractions and 0–1000 normalized
coordinates, inferring the convention from the magnitudes rather than assuming
it, since a 3B model does occasionally drift between them.

Validation enforces `x1 < x2`, `y1 < y2`, non-negative coordinates, and a
minimum area. Small overhangs past the image edge are clamped; anything worse
is rejected, and a rejected box is dropped rather than repaired into
plausibility. `bounding_box_status` records which happened.

## Is Qwen2.5-VL-3B localization reliable enough?

**Yes.** This was the open question in the brief, and boxes are kept.

Measured over the five test images: **95.2% of expected boxes correct at
IoU ≥ 0.5, mean IoU 0.91**. On the four uncluttered scenes it is 100% with mean
IoU 0.87–0.98 — every foreground object gets a tight box assigned to the right
object. The overlays in `results/perception/overlays/` show this directly.

Localization is in fact the *strongest* dimension of the module, ahead of
subtype recognition and text transcription. No second detector was added.

`validate_bounding_box()` is nonetheless isolated from the rest of the
pipeline, so a dedicated detector can be substituted later without touching
parsing, validation, or the output schema.

The one caveat is that this holds for boxes the model *emits*. On the cluttered
workshop scene it omits objects entirely (see limitations); that is a detection
failure, not a localization one.

## The fixed prompt

One prompt, in `PERCEPTION_PROMPT`, used unchanged for every image. It contains
no task, no question, no verb, and no hint about downstream use. It explicitly
forbids ranking, comparing, recommending, judging, and stating what an object is
used for or suitable for.

Two details in it are load-bearing:

- **`bbox_2d` is the box key.** It is the key Qwen2.5-VL is trained to emit for
  grounding, and staying on that name measurably improves box quality over an
  invented key like `bounding_box`. The parser renames it to `bounding_box` for
  the Phase 1 schema.
- **The model is asked for `general_category`, not `name`.** The word "name"
  reads to it as "what is this called", which reliably pulls the subtype into
  the wrong field. `name` is still accepted as a fallback.

The prompt derives `general_category` from `specific_type` by deletion —
"office chair" → "chair" — which is what keeps the two identity levels
genuinely distinct rather than duplicated.

## Reliability handling

Generation on MPS is not reproducible even under greedy decoding: identical
inputs give different outputs across runs, and a run occasionally corrupts part
way through.

Three mechanisms handle this, and all three are strictly structural:

- **Retry** (`DEFAULT_GENERATION_ATTEMPTS = 3`) on malformed JSON, a degenerate
  character run, or a truncated response. The retry condition never inspects
  *what* was perceived, so it cannot become "generate until the answer looks
  good". The attempt log is saved.
- **Block-level salvage** when the response is not valid JSON. Each
  brace-balanced block is parsed independently so one bad field does not
  discard every correctly produced object. No value is invented or
  reinterpreted.
- **bbox syntax repair** for the one malformation the model produces often
  enough to matter, e.g. `"bbox_2d Rectangle(378, 114, 460, 382)"`. The line is
  rewritten using the model's own four numbers. If the line carries anything
  other than four numbers, which four are the box would be a guess, so the box
  is dropped and the rest of the record kept.

Duplicate detections are **flagged, never merged** — duplicates are a Phase 1
evaluation metric, so silently removing them would hide the thing being
measured.

## Evaluation

`scripts/evaluate_perception.py` scores saved results against
`data/annotations/`. It never imports torch and never loads the model, which is
the structural guarantee that ground truth cannot reach inference.

Metrics: expected/detected count, missed, hallucinated, duplicates, identity
errors, subtype errors, OCR errors, price errors, object-text association
errors, localization error, latency, peak memory.

Matching is greedy on identity (category alias overlap) plus IoU. Identity
outranks overlap and overlap breaks ties, which is what separates five bottles
standing in a row that all answer to "bottle".

Two annotation conventions keep the scores honest:

- **`optional_objects`.** A cluttered workshop scene does not contain exactly
  four objects. Objects listed as optional may be reported without counting as
  hallucinations, and their absence is not a miss.
- **Alias lists, not single strings.** Both container-based and contents-based
  category names are accepted for packaged food ("box" and "granola" are both
  correct readings of "general object category"), and the printed product name
  is accepted as a `specific_type`. Accepting only one phrasing would score a
  wording preference as a perception error.

Subtype matching is deliberately one-directional: a prediction must contain the
whole accepted subtype. "yellow utility knife" counts for "utility knife"; a
bare "knife" does not, since accepting it would score a *missing* subtype as a
correct one.

Ground-truth boxes are hand-estimated to roughly ±2% of image side, so the
default IoU threshold is a tolerant 0.5.

`scripts/test_evaluate_perception.py` covers the scoring branches the real runs
rarely reach — duplicates, hallucinations, optional detections, misattributed
text, text bleed, missing subtypes, missing and poor boxes, plural labels, and
the two matching rules below. Run it after any change to the evaluator; the
Phase 1 numbers depend on it being right.

Three of those rules exist because the first version of the evaluator got them
wrong, each time in the direction of flattering the model:

- **Duplicates are found across predictions, not just against matched ground
  truth.** The workshop scene emitted the same screw eight times; the first
  version scored all eight as legitimate optional detections.
- **Geometry outranks a weak lexical match** (`IDENTITY_MATCH_WEIGHT = 0.5`).
  A hammer prediction named "tool" was being pulled onto a "pocket knife" it
  overlapped at IoU 0.03, because "tool" is a token of the alias "multi-tool",
  which then reported the hammer as missed.
- **Two localized boxes sharing no pixels are never the same object.** Without
  that guard the same lexical accident rescued a genuinely missed pocket knife
  by matching it to a vise clamp at the far edge of the image.

## Results

Five test images, 21 required objects. Both columns scored with the same
evaluator; "baseline" is the original prompt, "current" is the prompt that asks
for every text block on an object (see below).

| Metric | Baseline | Current |
| --- | --- | --- |
| Detection recall | 95.2% | 95.2% |
| Identity (general category) | 95.0% | 85.0% |
| Subtype | 55.6% | 55.6% |
| Visible text | 75.9% | **86.2%** |
| Price | 88.9% | 88.9% |
| Localization (IoU ≥ 0.5) | 95.2% | 95.2% |
| Mean IoU | 0.92 | 0.91 |
| Duplicate detections | 7 | **1** |
| Hallucinated objects | 0 | 0 |
| Text association errors | 0 | 1 |
| Mean latency | 179.3 s | **147.7 s** |
| Peak MPS memory | 19.9 GB | 16.6 GB |

Per image (current):

| Image | Exp | Det | Match | Miss | Ident | Subtype | Text | Price | Loc | IoU | s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bottles_5drinks | 5 | 5 | 5 | 0 | 100% | 100% | 100% | 80% | 100% | 0.87 | 121 |
| expired_beverage | 4 | 4 | 4 | 0 | 100% | 0% | 100% | – | 100% | 0.98 | 133 |
| tools | 4 | 4 | 4 | 0 | 75% | 25% | 100% | 100% | 100% | 0.94 | 121 |
| allergens_items | 4 | 4 | 4 | 0 | 100% | 100% | 67% | – | 100% | 0.89 | 137 |
| closest_tool_tight_screw | 4 | 11 | 3 | 1 | 33% | 0% | – | – | 75% | 0.85 | 226 |

### The one prompt change made after measuring

The baseline transcribed each object's *primary* brand or product text and
dropped every secondary block — no expiry dates at all on `expired_beverage`,
no allergen statements on `allergens_items`. Since `expiry_text` and
`ingredient_text` are named in the Phase 1 schema, the fixed prompt was
extended to demand every text block on an object rather than only the largest,
and the token budget went to 2048 to fit the longer transcriptions.

Effect: dates are now read on all four `expired_beverage` objects (62% → 100%),
which is what lifts overall text accuracy to 86.2%.

It is not a free win, and the honest reading is:

- **Gained** date transcription, and the workshop scene stopped collapsing into
  a repetition loop (7 duplicates → 1, latency 375 s → 226 s).
- **Cost** one text-association error: the juice carton, which carries no date,
  was given the can's "BEST BY: 11/2021". Pushing harder for text raises recall
  and invites bleed between objects.
- **Unchanged** allergen statements — still not transcribed, on either prompt.
- The identity drop (95% → 85%) is entirely the workshop scene answering "tool"
  and "fastener" instead of "hammer" and "screw". The other four images are
  identical across runs.

Because generation on MPS is non-deterministic, single-run differences on the
one unstable image should not be over-read. The date result is systematic (four
of four objects, absent in both baseline runs); the workshop differences are
not.

## Known limitations

Ordered by how much they matter to the later stages.

1. **Subtype recognition is the weakest dimension (55.6%).** On
   `expired_beverage` the model returns an empty `specific_type` for all four
   objects despite clearly branded products. It also missed "claw hammer"
   (gave "hammer") and called tin snips "pruning shears".
2. **Secondary text panels are still dropped.** The allergen statements on
   `allergens_items` are large, high-contrast, and in their own white boxes,
   and the model transcribes the product name beside them while ignoring them,
   under both prompts. Any downstream stage needing that text cannot yet rely
   on Phase 1 for it.
3. **One systematic OCR error.** Evian's price reads as `$3.39` against a
   printed `$2.39`, reproducibly in every run. Single-digit misreads are not
   random noise here.
4. **One systematic identity error.** The precision/hobby knife in `tools.png`
   is called a screwdriver in every run.
5. **`general_category` sometimes climbs one level too far**, giving "tool",
   "fastener", or "container" where the schema wants "hammer", "screw", or
   "jar" — the identity then sits in `specific_type` and the category field
   carries nothing useful. Seen on the workshop scene for the hammer and
   screwdriver, and on `tools.png` for the precision knife, so it is not
   confined to cluttered images. The prompt already derives the category by
   deleting qualifiers ("claw hammer" → "hammer"); it needs to also rule out
   climbing to a superordinate class. This is the most tractable of the
   remaining issues.
6. **Cluttered scenes degrade in several ways at once.** On
   `closest_tool_tight_screw` the model repeats objects, over-generalizes, and
   misses the pocket knife entirely despite boxing eight other things
   correctly. Both prompts needed all three generation attempts on this image.
   This is the scene type to be careful about downstream.
7. **Latency.** 121–226 s per image on MPS, plus retries. Fine for offline
   batch perception, not for anything interactive.
8. **Ground-truth boxes are hand-estimated**, so IoU figures carry roughly ±2%
   of image side of annotation noise. The 0.5 threshold is chosen to absorb it.

## What Phase 1 does not do

No knowledge base, no verb or action association, no affordances, no semantic
matching, no candidate filtering, no cheapest/safest/edible/suitable
determination, no ranking or comparison, no task answering. The perception
prompt forbids all of it explicitly, and the Python here does none of it: it
loads, preprocesses, infers, parses, validates, measures, prints, and saves.
