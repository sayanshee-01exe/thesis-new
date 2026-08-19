"""
Phase 1 -- evaluation of the task-independent perception module.

This file scores what `perception_qwen.py` already produced. It is strictly
separate from perception and inference:

  * it never loads the model,
  * it never runs inference,
  * ground-truth annotations therefore cannot reach the model, which is what
    keeps the perception result task- and answer-independent.

It reads
    results/perception/<image_stem>.json     (produced by perception_qwen.py)
    data/annotations/<image_stem>.json       (hand-written ground truth)

and writes
    results/evaluation/<image_stem>.json
    results/evaluation/summary.json

Metrics
-------
    expected / detected object count
    missed objects
    hallucinated objects
    duplicate detections
    wrong object identities
    subtype recognition errors
    OCR errors
    price-reading errors
    object-text association errors
    bounding-box / localization errors
    inference latency
    peak memory

Matching
--------
A prediction is matched to a ground-truth object by identity (category alias
overlap) and, when both carry a box, by IoU. Matching is greedy on the combined
score. Leftover predictions are classified as duplicates, as legitimate
optional detections, or as hallucinations -- in that order.

Cluttered scenes list an `optional_objects` set in the annotation. Those may be
reported by the model without being counted as hallucinations, and their
absence is not counted as a miss. This keeps a busy workshop scene from being
scored as if it had exactly four objects in it.

Usage
-----
    python scripts/evaluate_perception.py              # every annotated image
    python scripts/evaluate_perception.py 3            # test image by index
    python scripts/evaluate_perception.py tools        # by image stem
    python scripts/evaluate_perception.py tools.png    # by file name

Options
    --iou-threshold F   IoU at which a box counts as correctly localized
                        (default 0.5)
    --quiet             print only the summary table
    --results-dir DIR   score a different set of perception results, e.g. a
                        saved baseline, with the current evaluator
    --output-dir DIR    write the reports somewhere other than
                        results/evaluation
"""

import argparse
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

PERCEPTION_DIR = ROOT / "results/perception"
ANNOTATION_DIR = ROOT / "data/annotations"
EVALUATION_DIR = ROOT / "results/evaluation"

# Same ordering as perception_qwen.TEST_IMAGES, so `3` means the same image in
# both tools. Duplicated rather than imported: importing perception_qwen would
# pull torch and transformers into a script that must never touch the model.
TEST_IMAGES = [
    "bottles_5drinks.png",
    "expired_beverage.png",
    "tools.png",
    "allergens_items.png",
    "closest_tool_tight_screw.png",
]

# IoU at or above which a predicted box counts as correctly localized.
DEFAULT_IOU_THRESHOLD = 0.5

# IoU below which two boxes are too far apart to be the same object, used when
# deciding whether an unmatched prediction is a duplicate or something new.
IOU_CANDIDATE_THRESHOLD = 0.3

# How much an identity match is worth relative to IoU when choosing between
# competing assignments.
#
# It must be below 1.0, so that a strong geometric match cannot be overturned
# by a weak lexical one. At 1.0 a hammer prediction named "tool" was pulled
# away from the hammer it overlapped at IoU 0.92 and assigned to a "pocket
# knife" it overlapped at IoU 0.03, purely because "tool" is a token of the
# alias "multi-tool" -- which then reported the hammer as missed.
IDENTITY_MATCH_WEIGHT = 0.5

RULE = "=" * 78


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize(text):
    """Lowercase and strip everything that is not a letter or a digit.

    Text comparison here is about whether the model read the same characters,
    not whether it punctuated them the same way:

        "$1.29"                  -> "129"
        "CONTAINS PEANUTS, SOY"  -> "containspeanutssoy"

    so spacing, case, and punctuation differences stop producing false OCR
    errors.
    """

    return re.sub(r"[^a-z0-9]", "", str(text or "").lower())


def singular(word):
    """
    Crude singularization, applied to both sides of every label comparison.

    It only has to be consistent, not linguistically correct: it exists so
    "clamps" matches the alias "clamp" and "cookies" matches "cookie" instead
    of being scored as a different object. Words ending in "ss" ("glass",
    "brass") are left alone.
    """

    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]

    return word


def tokens(text):
    """Lowercase, singularized word tokens of a label."""

    return [
        singular(word)
        for word in re.split(r"[^a-z0-9]+", str(text or "").lower())
        if word
    ]


def label_matches(text, aliases):
    """
    True when `text` names the same category as any accepted alias.

    Token containment in either direction, so "food package" matches the alias
    "package" and "glass bottle" matches "bottle".
    """

    text_tokens = set(tokens(text))

    if not text_tokens:
        return False

    for alias in aliases:
        alias_tokens = set(tokens(alias))

        if not alias_tokens:
            continue

        if alias_tokens <= text_tokens or text_tokens <= alias_tokens:
            return True

    return False


def subtype_matches(text, accepted):
    """
    True when `text` is at least as specific as an accepted subtype.

    Containment is one-directional here, unlike label_matches: the prediction
    must contain the whole accepted subtype. "yellow utility knife" counts for
    "utility knife", but a bare "knife" does not -- accepting it would score a
    missing subtype as a correct one.
    """

    text_tokens = set(tokens(text))

    if not text_tokens:
        return False

    for alias in accepted:
        alias_tokens = set(tokens(alias))

        if alias_tokens and alias_tokens <= text_tokens:
            return True

    return False


# ============================================================
# GEOMETRY
# ============================================================

def box_iou(box_a, box_b):
    """IoU of two normalized [x1, y1, x2, y2] boxes."""

    if not box_a or not box_b or len(box_a) != 4 or len(box_b) != 4:
        return 0.0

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
# RECORD ACCESS
# ============================================================

def predicted_box(record):
    """Normalized box of a prediction, or None."""

    box = record.get("bounding_box_normalized")

    return box if isinstance(box, list) and len(box) == 4 else None


def attribute_text(record):
    """All transcribed attribute values of one prediction, joined."""

    attributes = record.get("visible_attributes") or {}

    if not isinstance(attributes, dict):
        return ""

    return " ".join(str(value) for value in attributes.values())


def searchable_text(record):
    """
    Everything the model wrote about one object that could carry visible text.

    The description is included: a model that transcribes a price into the
    description rather than into an attribute has still read it correctly, and
    scoring that as an OCR failure would measure formatting, not perception.
    """

    return " ".join(
        [
            attribute_text(record),
            str(record.get("description") or ""),
            str(record.get("specific_type") or ""),
            str(record.get("name") or ""),
        ]
    )


def stated_price(record):
    """
    The price this prediction claims, if any.

    Prefers a price-like attribute key; otherwise falls back to any attribute
    value that looks like a currency amount.
    """

    attributes = record.get("visible_attributes") or {}

    if not isinstance(attributes, dict):
        return None

    for key, value in attributes.items():
        if "price" in str(key).lower() or "cost" in str(key).lower():
            return str(value)

    for value in attributes.values():
        if re.search(r"[$€£]\s?\d", str(value)):
            return str(value)

    return None


# ============================================================
# MATCHING
# ============================================================

def find_duplicate_predictions(predictions, iou_threshold):
    """
    Find predictions that re-report an object an earlier prediction already
    reported.

    This has to compare predictions against each other, not just against
    matched ground truth: the model's worst duplication happens on objects
    that are not in the required set at all. On the cluttered workshop scene
    it emitted the same screw eight times with byte-identical boxes, and
    checking only against matched ground truth counted all eight as
    legitimate optional detections.

    Returns {duplicate_index: index_it_duplicates}. The earliest prediction in
    a group is the canonical one.
    """

    duplicates = {}

    for later in range(len(predictions)):
        box_later = predicted_box(predictions[later])

        if not box_later:
            continue

        for earlier in range(later):
            if earlier in duplicates:
                continue

            box_earlier = predicted_box(predictions[earlier])

            if not box_earlier:
                continue

            if box_iou(box_earlier, box_later) < iou_threshold:
                continue

            # Overlap alone is not enough: a label on a bottle legitimately
            # sits inside the bottle's box. Identity has to agree too.
            if not label_matches(
                predictions[later].get("name"),
                [predictions[earlier].get("name")],
            ):
                continue

            duplicates[later] = earlier
            break

    return duplicates


def match_predictions(predictions, truth_objects, excluded=None):
    """
    Greedily assign predictions to ground-truth objects.

    `excluded` prediction indices (duplicates) are still measured against every
    ground-truth object, so their IoU stays available for reporting, but they
    cannot claim a match and displace the canonical prediction.

    Returns (assignment, iou_lookup):
        assignment   {prediction_index: truth_index}
        iou_lookup   {(prediction_index, truth_index): iou}
    """

    candidates = []
    iou_lookup = {}

    excluded = excluded or set()

    for p_index, prediction in enumerate(predictions):
        p_box = predicted_box(prediction)

        for t_index, truth in enumerate(truth_objects):
            t_box = truth.get("bounding_box")

            iou = box_iou(p_box, t_box) if p_box and t_box else 0.0
            iou_lookup[(p_index, t_index)] = iou

            identity = label_matches(
                prediction.get("name"), truth.get("name", [])
            ) or subtype_matches(
                prediction.get("specific_type"), truth.get("specific_type", [])
            )

            if p_index in excluded:
                continue

            # When both sides are localized and the boxes share no pixels at
            # all, they are not the same physical object, whatever the labels
            # say. Without this, a prediction named "tool" was matched to a
            # pocket knife it did not overlap at all -- "tool" being a token of
            # the alias "multi-tool" -- which reported a genuinely missed
            # object as detected. A merely inaccurate box still overlaps, so
            # poor localization is still scored as a match plus a localization
            # error rather than as a miss.
            if p_box and t_box and iou <= 0.0:
                continue

            if not identity and iou < IOU_CANDIDATE_THRESHOLD:
                continue

            # Identity contributes, but overlap dominates: identity breaks
            # ties when boxes are absent or comparable, and geometry decides
            # when they are not. This is what separates five bottles standing
            # in a row, all of which answer to "bottle".
            candidates.append(
                (
                    IDENTITY_MATCH_WEIGHT * float(identity) + iou,
                    p_index,
                    t_index,
                )
            )

    candidates.sort(reverse=True)

    assignment = {}
    used_truth = set()

    for _, p_index, t_index in candidates:
        if p_index in assignment or t_index in used_truth:
            continue

        assignment[p_index] = t_index
        used_truth.add(t_index)

    return assignment, iou_lookup


def classify_leftover(prediction, p_index, truth_objects,
                      assignment, iou_lookup, optional_objects):
    """
    Classify a prediction that was not matched to a ground-truth object.

    Returns ("duplicate", truth_index) | ("optional", None) | ("hallucination", None).
    """

    p_box = predicted_box(prediction)

    # Duplicate: the same physical object as one already matched.
    for t_index in set(assignment.values()):
        truth = truth_objects[t_index]

        identity = label_matches(prediction.get("name"), truth.get("name", []))
        iou = iou_lookup.get((p_index, t_index), 0.0)

        if p_box and truth.get("bounding_box"):
            # Both localized, so overlap decides. Identity alone must not:
            # five separate bottles all answer to "bottle".
            if iou >= DEFAULT_IOU_THRESHOLD:
                return "duplicate", t_index
        elif identity:
            # Without boxes there is nothing better to go on than identity.
            return "duplicate", t_index

    for optional in optional_objects:
        if label_matches(prediction.get("name"), optional.get("name", [])) or \
                subtype_matches(prediction.get("specific_type"), optional.get("name", [])):
            return "optional", None

    return "hallucination", None


# ============================================================
# PER-IMAGE EVALUATION
# ============================================================

def evaluate_image(result, annotation, iou_threshold):  # noqa: C901
    """Score one perception result against its ground truth."""

    predictions = result.get("objects") or []
    truth_objects = annotation.get("objects") or []
    optional_objects = annotation.get("optional_objects") or []

    # Duplicates are identified before matching so a repeated emission cannot
    # claim the ground-truth object its own original already accounts for.
    duplicate_map = find_duplicate_predictions(predictions, iou_threshold)

    assignment, iou_lookup = match_predictions(
        predictions, truth_objects, excluded=set(duplicate_map)
    )

    reverse = {t_index: p_index for p_index, t_index in assignment.items()}

    # Pre-compute per-prediction text once, for association checks.
    prediction_text = [normalize(searchable_text(p)) for p in predictions]

    # Only predictions matched to a required object are checked for text
    # bleed. An optional detection legitimately repeats nearby text -- a price
    # tag reported as its own object carries the same price as the tool it
    # belongs to, and that is correct perception, not misattribution.
    matched_prediction_indices = set(assignment)

    missed = []
    duplicates = []
    hallucinated = []
    optional_detections = []

    identity_errors = []
    subtype_errors = []
    ocr_errors = []
    price_errors = []
    association_errors = []
    localization_errors = []

    identity_checked = 0
    identity_correct = 0
    subtype_checked = 0
    subtype_correct = 0
    ocr_checked = 0
    ocr_correct = 0
    price_checked = 0
    price_correct = 0
    boxes_expected = 0
    boxes_present = 0
    boxes_correct = 0
    iou_values = []

    per_object = []

    for t_index, truth in enumerate(truth_objects):
        gt_id = truth.get("gt_id", f"G{t_index + 1}")
        gt_label = (truth.get("name") or [""])[0]

        if t_index not in reverse:
            missed.append(f"{gt_id} ({gt_label})")

            # A missed object still owes its text to somebody: if the text
            # turns up on another object, that is an association error rather
            # than an OCR failure.
            for required in truth.get("required_text") or []:
                ocr_checked += 1
                needle = normalize(required)

                found_on = [
                    predictions[i].get("object_id", f"P{i + 1}")
                    for i, text in enumerate(prediction_text)
                    if needle and needle in text
                ]

                if found_on:
                    association_errors.append(
                        f"{gt_id} ({gt_label}) was not detected, but its text "
                        f"{required!r} was attached to {', '.join(found_on)}"
                    )
                else:
                    ocr_errors.append(
                        f"{gt_id} ({gt_label}): {required!r} not read "
                        f"(object not detected)"
                    )

            if truth.get("price"):
                price_checked += 1
                price_errors.append(
                    f"{gt_id} ({gt_label}): price {truth['price']} not read "
                    f"(object not detected)"
                )

            if truth.get("bounding_box"):
                boxes_expected += 1
                localization_errors.append(
                    f"{gt_id} ({gt_label}): no box (object not detected)"
                )

            per_object.append(
                {
                    "gt_id": gt_id,
                    "gt_label": gt_label,
                    "matched": False,
                    "prediction_id": None,
                }
            )

            continue

        p_index = reverse[t_index]
        prediction = predictions[p_index]
        prediction_id = prediction.get("object_id", f"P{p_index + 1}")

        entry = {
            "gt_id": gt_id,
            "gt_label": gt_label,
            "matched": True,
            "prediction_id": prediction_id,
            "predicted_name": prediction.get("name", ""),
            "predicted_specific_type": prediction.get("specific_type", ""),
        }

        # --- identity ------------------------------------------------------
        identity_checked += 1

        if label_matches(prediction.get("name"), truth.get("name", [])):
            identity_correct += 1
            entry["identity"] = "correct"
        else:
            entry["identity"] = "wrong"
            identity_errors.append(
                f"{gt_id}/{prediction_id}: name {prediction.get('name', '')!r}, "
                f"expected one of {truth.get('name', [])}"
            )

        # --- subtype -------------------------------------------------------
        accepted_subtypes = truth.get("specific_type") or []

        if accepted_subtypes and truth.get("specific_type_required", True):
            subtype_checked += 1
            predicted_subtype = prediction.get("specific_type", "")

            if subtype_matches(predicted_subtype, accepted_subtypes):
                subtype_correct += 1
                entry["subtype"] = "correct"
            elif not predicted_subtype:
                entry["subtype"] = "missing"
                subtype_errors.append(
                    f"{gt_id}/{prediction_id}: no specific_type given, "
                    f"expected one of {accepted_subtypes}"
                )
            else:
                entry["subtype"] = "wrong"
                subtype_errors.append(
                    f"{gt_id}/{prediction_id}: specific_type "
                    f"{predicted_subtype!r}, expected one of "
                    f"{accepted_subtypes}"
                )
        else:
            entry["subtype"] = "not required"

        # --- visible text (OCR + association) ------------------------------
        own_text = prediction_text[p_index]
        text_results = []

        for required in truth.get("required_text") or []:
            ocr_checked += 1
            needle = normalize(required)

            if needle and needle in own_text:
                ocr_correct += 1

                # Reading it correctly is not the whole story: the same string
                # may ALSO have been copied onto another object. That is a
                # text-association error even though nothing was missed, and
                # checking only for absence would score it as clean. This is
                # a real failure mode -- the juice carton was given the can's
                # "BEST BY: 11/2021".
                bled_onto = [
                    predictions[i].get("object_id", f"P{i + 1}")
                    for i in matched_prediction_indices
                    if i != p_index and needle in prediction_text[i]
                ]

                if bled_onto:
                    text_results.append({"text": required, "status": "bled"})
                    association_errors.append(
                        f"{gt_id}/{prediction_id}: text {required!r} belongs "
                        f"only to this object but was also copied onto "
                        f"{', '.join(bled_onto)}"
                    )
                else:
                    text_results.append({"text": required, "status": "read"})

                continue

            found_on = [
                predictions[i].get("object_id", f"P{i + 1}")
                for i, text in enumerate(prediction_text)
                if i != p_index and needle and needle in text
            ]

            if found_on:
                text_results.append({"text": required, "status": "misattributed"})
                association_errors.append(
                    f"{gt_id}/{prediction_id}: text {required!r} belongs to this "
                    f"object but was attached to {', '.join(found_on)}"
                )
            else:
                text_results.append({"text": required, "status": "missing"})
                ocr_errors.append(
                    f"{gt_id}/{prediction_id}: did not read {required!r}"
                )

        entry["text"] = text_results

        # --- price ---------------------------------------------------------
        truth_price = truth.get("price")

        if truth_price:
            price_checked += 1
            needle = normalize(truth_price)
            claimed = stated_price(prediction)

            if needle and needle in normalize(claimed):
                price_correct += 1
                entry["price"] = "correct"
            elif needle and needle in own_text:
                # Right number, recorded somewhere other than a price field.
                price_correct += 1
                entry["price"] = "correct (not in a price field)"
            else:
                found_on = [
                    predictions[i].get("object_id", f"P{i + 1}")
                    for i, text in enumerate(prediction_text)
                    if i != p_index and needle and needle in text
                ]

                if found_on:
                    entry["price"] = "misattributed"
                    association_errors.append(
                        f"{gt_id}/{prediction_id}: price {truth_price} belongs "
                        f"to this object but was attached to "
                        f"{', '.join(found_on)}"
                    )
                elif claimed:
                    entry["price"] = f"wrong ({claimed})"
                    price_errors.append(
                        f"{gt_id}/{prediction_id}: read price {claimed!r}, "
                        f"expected {truth_price}"
                    )
                else:
                    entry["price"] = "missing"
                    price_errors.append(
                        f"{gt_id}/{prediction_id}: price {truth_price} not read"
                    )

        # --- localization --------------------------------------------------
        truth_box = truth.get("bounding_box")

        if truth_box:
            boxes_expected += 1
            p_box = predicted_box(prediction)

            if not p_box:
                entry["localization"] = "no box"
                localization_errors.append(
                    f"{gt_id}/{prediction_id}: no bounding box "
                    f"({prediction.get('bounding_box_status', 'absent')})"
                )
            else:
                boxes_present += 1
                iou = iou_lookup.get((p_index, t_index), 0.0)
                iou_values.append(iou)
                entry["iou"] = round(iou, 3)

                if iou >= iou_threshold:
                    boxes_correct += 1
                    entry["localization"] = "correct"
                else:
                    entry["localization"] = "poor"
                    localization_errors.append(
                        f"{gt_id}/{prediction_id}: IoU {iou:.2f} < "
                        f"{iou_threshold:.2f}"
                    )

        per_object.append(entry)

    # --- leftover predictions ---------------------------------------------
    for p_index, prediction in enumerate(predictions):
        if p_index in assignment:
            continue

        label = (
            f"{prediction.get('object_id', f'P{p_index + 1}')} "
            f"({prediction.get('name', '')})"
        )

        if p_index in duplicate_map:
            original = predictions[duplicate_map[p_index]]
            duplicates.append(
                f"{label} duplicates "
                f"{original.get('object_id', '')} ({original.get('name', '')})"
            )
            continue

        kind, t_index = classify_leftover(
            prediction,
            p_index,
            truth_objects,
            assignment,
            iou_lookup,
            optional_objects,
        )

        if kind == "duplicate":
            truth = truth_objects[t_index]
            duplicates.append(
                f"{label} duplicates "
                f"{truth.get('gt_id', '')} ({(truth.get('name') or [''])[0]})"
            )
        elif kind == "optional":
            optional_detections.append(label)
        else:
            hallucinated.append(label)

    meta = result.get("perception_meta") or {}

    def ratio(correct, total):
        return round(correct / total, 3) if total else None

    return {
        "image": result.get("image", ""),
        "parse_status": meta.get("parse_status"),

        "counts": {
            "expected_objects": len(truth_objects),
            "detected_objects": len(predictions),
            "matched_objects": len(assignment),
            "missed_objects": len(missed),
            "duplicate_detections": len(duplicates),
            "optional_detections": len(optional_detections),
            "hallucinated_objects": len(hallucinated),
        },

        "identity": {
            "checked": identity_checked,
            "correct": identity_correct,
            "accuracy": ratio(identity_correct, identity_checked),
        },
        "subtype": {
            "checked": subtype_checked,
            "correct": subtype_correct,
            "accuracy": ratio(subtype_correct, subtype_checked),
        },
        "ocr": {
            "checked": ocr_checked,
            "correct": ocr_correct,
            "accuracy": ratio(ocr_correct, ocr_checked),
        },
        "price": {
            "checked": price_checked,
            "correct": price_correct,
            "accuracy": ratio(price_correct, price_checked),
        },
        "text_association": {
            "errors": len(association_errors),
        },
        "localization": {
            "boxes_expected": boxes_expected,
            "boxes_present": boxes_present,
            "boxes_correct": boxes_correct,
            "iou_threshold": iou_threshold,
            "mean_iou": (
                round(sum(iou_values) / len(iou_values), 3) if iou_values else None
            ),
            "accuracy": ratio(boxes_correct, boxes_expected),
        },

        "performance": {
            "inference_time_seconds": result.get("inference_time_seconds"),
            "total_inference_time_seconds": meta.get(
                "total_inference_time_seconds"
            ),
            "generation_attempts": meta.get("generation_attempts"),
            "generated_tokens": meta.get("generated_tokens"),
            "hit_token_limit": meta.get("hit_token_limit"),
            "peak_mps_driver_memory_gb": meta.get("peak_mps_driver_memory_gb"),
            "peak_process_rss_gb": meta.get("peak_process_rss_gb"),
            "device": result.get("device"),
            "dtype": meta.get("dtype"),
        },

        "missed": missed,
        "duplicates": duplicates,
        "hallucinated": hallucinated,
        "optional_detected": optional_detections,

        "identity_errors": identity_errors,
        "subtype_errors": subtype_errors,
        "ocr_errors": ocr_errors,
        "price_errors": price_errors,
        "association_errors": association_errors,
        "localization_errors": localization_errors,

        "per_object": per_object,
    }


# ============================================================
# REPORTING
# ============================================================

def percent(value):
    return "  n/a" if value is None else f"{value * 100:5.1f}%"


def print_image_report(report):
    counts = report["counts"]

    print("\n" + RULE)
    print(f"EVALUATION: {report['image']}")
    print(RULE)

    if report["parse_status"] and report["parse_status"] != "ok":
        print(f"\nParse status: {report['parse_status'].upper()}")

    print(f"\nExpected objects: {counts['expected_objects']}")
    print(f"Detected objects: {counts['detected_objects']}")
    print(f"Matched:          {counts['matched_objects']}")
    print(f"Missed:           {counts['missed_objects']}")
    print(f"Duplicates:       {counts['duplicate_detections']}")
    print(f"Hallucinated:     {counts['hallucinated_objects']}")
    print(f"Optional extras:  {counts['optional_detections']}")

    print("\nAccuracy")
    print(f"  identity        {percent(report['identity']['accuracy'])}"
          f"   ({report['identity']['correct']}/{report['identity']['checked']})")
    print(f"  subtype         {percent(report['subtype']['accuracy'])}"
          f"   ({report['subtype']['correct']}/{report['subtype']['checked']})")
    print(f"  visible text    {percent(report['ocr']['accuracy'])}"
          f"   ({report['ocr']['correct']}/{report['ocr']['checked']})")
    print(f"  price           {percent(report['price']['accuracy'])}"
          f"   ({report['price']['correct']}/{report['price']['checked']})")

    localization = report["localization"]
    mean_iou = localization["mean_iou"]

    print(f"  localization    {percent(localization['accuracy'])}"
          f"   ({localization['boxes_correct']}/"
          f"{localization['boxes_expected']} at IoU >= "
          f"{localization['iou_threshold']:.2f}"
          f"{'' if mean_iou is None else f', mean IoU {mean_iou:.2f}'})")

    print(f"  text association errors: {report['text_association']['errors']}")

    for title, key in [
        ("Missed objects", "missed"),
        ("Duplicate detections", "duplicates"),
        ("Hallucinated objects", "hallucinated"),
        ("Identity errors", "identity_errors"),
        ("Subtype errors", "subtype_errors"),
        ("OCR errors", "ocr_errors"),
        ("Price errors", "price_errors"),
        ("Text association errors", "association_errors"),
        ("Localization errors", "localization_errors"),
    ]:
        entries = report[key]

        if not entries:
            continue

        print(f"\n{title}:")

        for entry in entries:
            print(f"  - {entry}")

    performance = report["performance"]

    print("\nPerformance")
    print(f"  inference time      {performance['inference_time_seconds']} s")

    if performance.get("generation_attempts", 1) and \
            (performance.get("generation_attempts") or 1) > 1:
        print(f"  attempts            {performance['generation_attempts']} "
              f"(total {performance['total_inference_time_seconds']} s)")

    print(f"  generated tokens    {performance['generated_tokens']}")

    if performance["peak_mps_driver_memory_gb"] is not None:
        print(f"  peak MPS memory     "
              f"{performance['peak_mps_driver_memory_gb']} GB")

    print(f"  peak process RSS    {performance['peak_process_rss_gb']} GB")


def build_summary(reports, iou_threshold):
    """Aggregate per-image reports into one Phase 1 summary."""

    def total(section, field):
        return sum((report[section][field] or 0) for report in reports)

    def ratio(correct, checked):
        return round(correct / checked, 3) if checked else None

    latencies = [
        report["performance"]["inference_time_seconds"]
        for report in reports
        if report["performance"]["inference_time_seconds"] is not None
    ]

    memories = [
        report["performance"]["peak_mps_driver_memory_gb"]
        for report in reports
        if report["performance"]["peak_mps_driver_memory_gb"] is not None
    ]

    iou_means = [
        report["localization"]["mean_iou"]
        for report in reports
        if report["localization"]["mean_iou"] is not None
    ]

    return {
        "images_evaluated": len(reports),
        "iou_threshold": iou_threshold,

        "counts": {
            "expected_objects": total("counts", "expected_objects"),
            "detected_objects": total("counts", "detected_objects"),
            "matched_objects": total("counts", "matched_objects"),
            "missed_objects": total("counts", "missed_objects"),
            "duplicate_detections": total("counts", "duplicate_detections"),
            "hallucinated_objects": total("counts", "hallucinated_objects"),
            "optional_detections": total("counts", "optional_detections"),
        },

        "detection_recall": ratio(
            total("counts", "matched_objects"),
            total("counts", "expected_objects"),
        ),
        "identity_accuracy": ratio(
            total("identity", "correct"), total("identity", "checked")
        ),
        "subtype_accuracy": ratio(
            total("subtype", "correct"), total("subtype", "checked")
        ),
        "ocr_accuracy": ratio(total("ocr", "correct"), total("ocr", "checked")),
        "price_accuracy": ratio(
            total("price", "correct"), total("price", "checked")
        ),
        "text_association_errors": total("text_association", "errors"),
        "localization_accuracy": ratio(
            total("localization", "boxes_correct"),
            total("localization", "boxes_expected"),
        ),
        "mean_iou": (
            round(sum(iou_means) / len(iou_means), 3) if iou_means else None
        ),

        "mean_inference_time_seconds": (
            round(sum(latencies) / len(latencies), 2) if latencies else None
        ),
        "max_inference_time_seconds": max(latencies) if latencies else None,
        "max_peak_mps_driver_memory_gb": max(memories) if memories else None,

        "per_image": [
            {
                "image": report["image"],
                "expected": report["counts"]["expected_objects"],
                "detected": report["counts"]["detected_objects"],
                "matched": report["counts"]["matched_objects"],
                "missed": report["counts"]["missed_objects"],
                "hallucinated": report["counts"]["hallucinated_objects"],
                "duplicates": report["counts"]["duplicate_detections"],
                "identity_accuracy": report["identity"]["accuracy"],
                "subtype_accuracy": report["subtype"]["accuracy"],
                "ocr_accuracy": report["ocr"]["accuracy"],
                "price_accuracy": report["price"]["accuracy"],
                "localization_accuracy": report["localization"]["accuracy"],
                "mean_iou": report["localization"]["mean_iou"],
                "inference_time_seconds":
                    report["performance"]["inference_time_seconds"],
            }
            for report in reports
        ],
    }


def print_summary(summary):
    print("\n" + RULE)
    print("PHASE 1 SUMMARY")
    print(RULE)

    counts = summary["counts"]

    print(f"\nImages evaluated: {summary['images_evaluated']}")
    print(f"Expected objects: {counts['expected_objects']}")
    print(f"Detected objects: {counts['detected_objects']}")
    print(f"Matched:          {counts['matched_objects']}")
    print(f"Missed:           {counts['missed_objects']}")
    print(f"Duplicates:       {counts['duplicate_detections']}")
    print(f"Hallucinated:     {counts['hallucinated_objects']}")
    print(f"Optional extras:  {counts['optional_detections']}")

    print("\nOverall")
    print(f"  detection recall   {percent(summary['detection_recall'])}")
    print(f"  identity           {percent(summary['identity_accuracy'])}")
    print(f"  subtype            {percent(summary['subtype_accuracy'])}")
    print(f"  visible text       {percent(summary['ocr_accuracy'])}")
    print(f"  price              {percent(summary['price_accuracy'])}")
    print(f"  localization       {percent(summary['localization_accuracy'])}"
          f"  (IoU >= {summary['iou_threshold']:.2f}"
          f"{'' if summary['mean_iou'] is None else f', mean IoU {summary['mean_iou']:.2f}'})")
    print(f"  text association errors: {summary['text_association_errors']}")

    print("\nPerformance")
    print(f"  mean inference time  {summary['mean_inference_time_seconds']} s")
    print(f"  max inference time   {summary['max_inference_time_seconds']} s")

    if summary["max_peak_mps_driver_memory_gb"] is not None:
        print(f"  peak MPS memory      "
              f"{summary['max_peak_mps_driver_memory_gb']} GB")

    header = (
        f"\n{'image':<30}{'exp':>4}{'det':>4}{'match':>6}{'miss':>5}"
        f"{'hall':>5}{'dup':>4}{'ident':>7}{'subtp':>7}{'text':>7}"
        f"{'price':>7}{'loc':>7}{'IoU':>6}{'sec':>8}"
    )

    print(header)
    print("-" * len(header.strip("\n")))

    for row in summary["per_image"]:
        def cell(value):
            return "   -" if value is None else f"{value * 100:4.0f}"

        iou_cell = "     -" if row["mean_iou"] is None else f"{row['mean_iou']:6.2f}"

        seconds = row["inference_time_seconds"]
        seconds_cell = "       -" if seconds is None else f"{seconds:8.1f}"

        print(
            f"{row['image'][:29]:<30}"
            f"{row['expected']:>4}{row['detected']:>4}{row['matched']:>6}"
            f"{row['missed']:>5}{row['hallucinated']:>5}{row['duplicates']:>4}"
            f"{cell(row['identity_accuracy']):>7}"
            f"{cell(row['subtype_accuracy']):>7}"
            f"{cell(row['ocr_accuracy']):>7}"
            f"{cell(row['price_accuracy']):>7}"
            f"{cell(row['localization_accuracy']):>7}"
            f"{iou_cell}"
            f"{seconds_cell}"
        )

    print("\n(accuracies are percentages)")


# ============================================================
# IO
# ============================================================

def resolve_stems(target):
    """Resolve a CLI target into a list of image stems to evaluate."""

    if target is None:
        stems = sorted(path.stem for path in ANNOTATION_DIR.glob("*.json"))

        if not stems:
            raise FileNotFoundError(
                f"No annotations found in {ANNOTATION_DIR}"
            )

        # Keep the canonical test-image ordering, then anything extra.
        ordered = [Path(name).stem for name in TEST_IMAGES
                   if Path(name).stem in stems]

        return ordered + [stem for stem in stems if stem not in ordered]

    text = str(target).strip()

    if text.isdigit():
        index = int(text)

        if not 1 <= index <= len(TEST_IMAGES):
            raise ValueError(
                f"Test image index must be 1..{len(TEST_IMAGES)}, got {index}."
            )

        return [Path(TEST_IMAGES[index - 1]).stem]

    return [Path(text).stem]


def resolve_dir(value, default):
    """Resolve a directory option, treating a relative path as project-relative."""

    if not value:
        return default

    path = Path(value).expanduser()

    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def display_path(path):
    """Project-relative path when possible, absolute otherwise."""

    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path


def load_json(path, description):
    if not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")

    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate saved Phase 1 perception results against ground-truth "
            "annotations. Never loads the model."
        )
    )

    parser.add_argument(
        "target",
        nargs="?",
        help="test image index (1-5), image stem, or file name; "
             "omit to evaluate every annotated image",
    )

    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=DEFAULT_IOU_THRESHOLD,
        help=f"IoU for a correct box (default {DEFAULT_IOU_THRESHOLD})",
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="print only the summary",
    )

    parser.add_argument(
        "--results-dir",
        default=None,
        help="directory of perception results to score "
             "(default results/perception; useful for scoring a saved "
             "baseline with the current evaluator)",
    )

    parser.add_argument(
        "--output-dir",
        default=None,
        help="directory to write evaluation reports to "
             "(default results/evaluation)",
    )

    args = parser.parse_args()

    perception_dir = resolve_dir(args.results_dir, PERCEPTION_DIR)
    evaluation_dir = resolve_dir(args.output_dir, EVALUATION_DIR)

    stems = resolve_stems(args.target)

    reports = []
    skipped = []

    evaluation_dir.mkdir(parents=True, exist_ok=True)

    for stem in stems:
        annotation_path = ANNOTATION_DIR / f"{stem}.json"
        result_path = perception_dir / f"{stem}.json"

        if not annotation_path.exists():
            skipped.append(f"{stem}: no annotation at {annotation_path}")
            continue

        if not result_path.exists():
            skipped.append(
                f"{stem}: no perception result at {result_path} "
                f"-- run scripts/perception_qwen.py first"
            )
            continue

        annotation = load_json(annotation_path, "Annotation")
        result = load_json(result_path, "Perception result")

        report = evaluate_image(result, annotation, args.iou_threshold)
        reports.append(report)

        output_path = evaluation_dir / f"{stem}.json"

        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)

        if not args.quiet:
            print_image_report(report)
            print(f"\nSaved: {display_path(output_path)}")

    if skipped:
        print("\nSkipped:")

        for entry in skipped:
            print(f"  - {entry}")

    if not reports:
        print("\nNothing evaluated.")
        return 1

    summary = build_summary(reports, args.iou_threshold)

    summary_path = evaluation_dir / "summary.json"

    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print_summary(summary)
    print(f"\nSaved: {display_path(summary_path)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
