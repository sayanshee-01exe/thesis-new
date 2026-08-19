"""Synthetic checks for the evaluation branches the real runs never hit."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_perception import evaluate_image

ANN = {
    "objects": [
        {
            "gt_id": "G1",
            "name": ["hammer"],
            "specific_type": ["claw hammer"],
            "specific_type_required": True,
            "bounding_box": [0.1, 0.1, 0.3, 0.6],
            "price": "$1.29",
            "required_text": ["1.29"],
        },
        {
            "gt_id": "G2",
            "name": ["knife"],
            "specific_type": ["utility knife"],
            "specific_type_required": True,
            "bounding_box": [0.5, 0.1, 0.7, 0.6],
            "price": "$3.15",
            "required_text": ["3.15"],
        },
    ],
    "optional_objects": [{"name": ["price tag", "tag"]}],
}


def pred(oid, name, spec, box, attrs, desc=""):
    return {
        "object_id": oid,
        "name": name,
        "specific_type": spec,
        "bounding_box_normalized": box,
        "bounding_box_status": "ok" if box else "absent",
        "visible_attributes": attrs,
        "description": desc,
    }


def run(title, predictions):
    report = evaluate_image({"objects": predictions, "image": "t.png",
                             "perception_meta": {}}, ANN, 0.5)
    c = report["counts"]
    print(f"\n--- {title}")
    print("  matched/missed/dup/hall/opt:",
          c["matched_objects"], c["missed_objects"],
          c["duplicate_detections"], c["hallucinated_objects"],
          c["optional_detections"])
    for key in ["duplicates", "hallucinated", "optional_detected",
                "identity_errors", "subtype_errors", "ocr_errors",
                "price_errors", "association_errors", "localization_errors"]:
        if report[key]:
            print(f"  {key}: {report[key]}")
    return report


# 1. Perfect prediction.
r = run("perfect", [
    pred("O1", "hammer", "claw hammer", [0.1, 0.1, 0.3, 0.6],
         {"price": "$1.29"}),
    pred("O2", "knife", "utility knife", [0.5, 0.1, 0.7, 0.6],
         {"price": "$3.15"}),
])
assert r["counts"]["matched_objects"] == 2, r["counts"]
assert r["identity"]["accuracy"] == 1.0
assert r["subtype"]["accuracy"] == 1.0
assert r["price"]["accuracy"] == 1.0
assert r["localization"]["accuracy"] == 1.0

# 2. Duplicate: same object reported twice with overlapping boxes.
r = run("duplicate", [
    pred("O1", "hammer", "claw hammer", [0.1, 0.1, 0.3, 0.6],
         {"price": "$1.29"}),
    pred("O2", "hammer", "claw hammer", [0.11, 0.11, 0.31, 0.61],
         {"price": "$1.29"}),
    pred("O3", "knife", "utility knife", [0.5, 0.1, 0.7, 0.6],
         {"price": "$3.15"}),
])
assert r["counts"]["duplicate_detections"] == 1, r["counts"]
assert r["counts"]["hallucinated_objects"] == 0, r["counts"]

# 3. Hallucination: an object that is not in the scene at all.
r = run("hallucination", [
    pred("O1", "hammer", "claw hammer", [0.1, 0.1, 0.3, 0.6],
         {"price": "$1.29"}),
    pred("O2", "knife", "utility knife", [0.5, 0.1, 0.7, 0.6],
         {"price": "$3.15"}),
    pred("O3", "elephant", "african elephant", [0.8, 0.8, 0.95, 0.95], {}),
])
assert r["counts"]["hallucinated_objects"] == 1, r["counts"]
assert r["counts"]["duplicate_detections"] == 0

# 4. Optional detection must not count as a hallucination.
r = run("optional", [
    pred("O1", "hammer", "claw hammer", [0.1, 0.1, 0.3, 0.6],
         {"price": "$1.29"}),
    pred("O2", "knife", "utility knife", [0.5, 0.1, 0.7, 0.6],
         {"price": "$3.15"}),
    pred("O3", "price tag", "", [0.12, 0.7, 0.25, 0.8], {"visible_text": "x"}),
])
assert r["counts"]["hallucinated_objects"] == 0, r["counts"]
assert r["counts"]["optional_detections"] == 1, r["counts"]

# 5. Two distinct same-category objects must NOT be scored as duplicates.
ANN2 = {
    "objects": [
        {"gt_id": "G1", "name": ["bottle"], "specific_type": [],
         "bounding_box": [0.1, 0.1, 0.2, 0.6], "required_text": []},
        {"gt_id": "G2", "name": ["bottle"], "specific_type": [],
         "bounding_box": [0.4, 0.1, 0.5, 0.6], "required_text": []},
    ],
    "optional_objects": [],
}
report = evaluate_image({"objects": [
    pred("O1", "bottle", "", [0.1, 0.1, 0.2, 0.6], {}),
    pred("O2", "bottle", "", [0.4, 0.1, 0.5, 0.6], {}),
], "image": "t.png", "perception_meta": {}}, ANN2, 0.5)
print("\n--- two distinct bottles")
print("  matched/dup:", report["counts"]["matched_objects"],
      report["counts"]["duplicate_detections"])
assert report["counts"]["matched_objects"] == 2, report["counts"]
assert report["counts"]["duplicate_detections"] == 0, report["counts"]

# 6. Text attached to the wrong object -> association error, not OCR error.
r = run("misattributed price", [
    pred("O1", "hammer", "claw hammer", [0.1, 0.1, 0.3, 0.6],
         {"price": "$3.15"}),
    pred("O2", "knife", "utility knife", [0.5, 0.1, 0.7, 0.6],
         {"price": "$1.29"}),
])
assert r["text_association"]["errors"] == 4, r["text_association"]
assert r["price"]["correct"] == 0, r["price"]

# 7. Missing subtype must be scored as an error, not silently accepted.
r = run("missing subtype", [
    pred("O1", "hammer", "", [0.1, 0.1, 0.3, 0.6], {"price": "$1.29"}),
    pred("O2", "knife", "knife", [0.5, 0.1, 0.7, 0.6], {"price": "$3.15"}),
])
assert r["subtype"]["correct"] == 0, r["subtype"]

# 8. Missed object: its text must be reported as unread.
r = run("missed object", [
    pred("O1", "hammer", "claw hammer", [0.1, 0.1, 0.3, 0.6],
         {"price": "$1.29"}),
])
assert r["counts"]["missed_objects"] == 1, r["counts"]
assert r["ocr"]["checked"] == 2 and r["ocr"]["correct"] == 1, r["ocr"]
assert len(r["localization_errors"]) == 1

# 9. Box missing entirely -> localization error, not a miss.
r = run("no box", [
    pred("O1", "hammer", "claw hammer", None, {"price": "$1.29"}),
    pred("O2", "knife", "utility knife", [0.5, 0.1, 0.7, 0.6],
         {"price": "$3.15"}),
])
assert r["counts"]["matched_objects"] == 2, r["counts"]
assert r["localization"]["boxes_present"] == 1, r["localization"]

# 10. Poor box -> localization error while the object still matches.
r = run("poor box", [
    pred("O1", "hammer", "claw hammer", [0.1, 0.1, 0.14, 0.2],
         {"price": "$1.29"}),
    pred("O2", "knife", "utility knife", [0.5, 0.1, 0.7, 0.6],
         {"price": "$3.15"}),
])
assert r["counts"]["matched_objects"] == 2, r["counts"]
assert r["localization"]["boxes_correct"] == 1, r["localization"]

# 11. Repeated emission of an object that is NOT in the required set must
#     still count as a duplicate, not as several optional detections. This is
#     the workshop-scene failure: the same screw emitted eight times over.
ANN3 = {
    "objects": [
        {"gt_id": "G1", "name": ["hammer"], "specific_type": [],
         "bounding_box": [0.1, 0.1, 0.3, 0.6], "required_text": []},
    ],
    "optional_objects": [{"name": ["screw"]}],
}
report = evaluate_image({"objects": [
    pred("O1", "hammer", "", [0.1, 0.1, 0.3, 0.6], {}),
    pred("O2", "screw", "", [0.7, 0.2, 0.75, 0.3], {}),
    pred("O3", "screw", "", [0.7, 0.2, 0.75, 0.3], {}),
    pred("O4", "screw", "", [0.7, 0.2, 0.75, 0.3], {}),
], "image": "t.png", "perception_meta": {}}, ANN3, 0.5)
print("\n--- repeated non-required object")
print("  dup/opt/hall:", report["counts"]["duplicate_detections"],
      report["counts"]["optional_detections"],
      report["counts"]["hallucinated_objects"])
print("  duplicates:", report["duplicates"])
assert report["counts"]["duplicate_detections"] == 2, report["counts"]
assert report["counts"]["optional_detections"] == 1, report["counts"]
assert report["counts"]["hallucinated_objects"] == 0, report["counts"]

# 12. Plural/singular must not split one category into two.
ANN4 = {
    "objects": [
        {"gt_id": "G1", "name": ["clamp", "vise"], "specific_type": [],
         "bounding_box": [0.1, 0.1, 0.3, 0.6], "required_text": []},
    ],
    "optional_objects": [],
}
report = evaluate_image({"objects": [
    pred("O1", "clamps", "", [0.1, 0.1, 0.3, 0.6], {}),
], "image": "t.png", "perception_meta": {}}, ANN4, 0.5)
print("\n--- plural label")
print("  matched/hall:", report["counts"]["matched_objects"],
      report["counts"]["hallucinated_objects"])
assert report["counts"]["matched_objects"] == 1, report["counts"]
assert report["identity"]["accuracy"] == 1.0, report["identity"]

# 13. Overlap alone must not merge distinct objects: a label sitting inside a
#     bottle's box is a different object, not a duplicate of the bottle.
ANN5 = {
    "objects": [
        {"gt_id": "G1", "name": ["bottle"], "specific_type": [],
         "bounding_box": [0.1, 0.1, 0.3, 0.9], "required_text": []},
    ],
    "optional_objects": [{"name": ["label"]}],
}
report = evaluate_image({"objects": [
    pred("O1", "bottle", "", [0.1, 0.1, 0.3, 0.9], {}),
    pred("O2", "label", "", [0.12, 0.4, 0.28, 0.7], {}),
], "image": "t.png", "perception_meta": {}}, ANN5, 0.5)
print("\n--- label inside a bottle")
print("  dup/opt:", report["counts"]["duplicate_detections"],
      report["counts"]["optional_detections"])
assert report["counts"]["duplicate_detections"] == 0, report["counts"]
assert report["counts"]["optional_detections"] == 1, report["counts"]

# 14. Text read correctly on its own object but ALSO copied onto another
#     object is an association error, not a clean read.
r = run("text bleed", [
    pred("O1", "hammer", "claw hammer", [0.1, 0.1, 0.3, 0.6],
         {"price": "$1.29"}),
    pred("O2", "knife", "utility knife", [0.5, 0.1, 0.7, 0.6],
         {"price": "$3.15", "note": "tag reads 1.29"}),
])
assert r["ocr"]["correct"] == 2, r["ocr"]
assert r["text_association"]["errors"] == 1, r["association_errors"]

# 15. A strong geometric match must not be overturned by a weak lexical one.
#     "tool" is a token of the alias "multi-tool", but the prediction sits on
#     the hammer, so it must be scored as the hammer.
ANN6 = {
    "objects": [
        {"gt_id": "G1", "name": ["hammer"], "specific_type": [],
         "bounding_box": [0.5, 0.5, 0.9, 0.8], "required_text": []},
        {"gt_id": "G2", "name": ["knife", "multi-tool"], "specific_type": [],
         "bounding_box": [0.1, 0.1, 0.2, 0.2], "required_text": []},
    ],
    "optional_objects": [],
}
report = evaluate_image({"objects": [
    pred("O1", "tool", "hammer", [0.5, 0.5, 0.9, 0.8], {}),
], "image": "t.png", "perception_meta": {}}, ANN6, 0.5)
matched = {e["gt_id"]: e.get("prediction_id") for e in report["per_object"]}
print("\n--- geometry beats weak lexical match")
print("  assignment:", matched)
assert matched["G1"] == "O1", matched
assert matched["G2"] is None, matched
assert report["counts"]["missed_objects"] == 1, report["counts"]

# 16. A genuinely missed object must not be rescued by a lexical match to a
#     prediction somewhere else entirely in the image.
report = evaluate_image({"objects": [
    pred("O1", "tool", "vise clamp", [0.9, 0.9, 0.99, 0.99], {}),
], "image": "t.png", "perception_meta": {}}, ANN6, 0.5)
matched = {e["gt_id"]: e.get("prediction_id") for e in report["per_object"]}
print("\n--- non-overlapping lexical match")
print("  assignment:", matched, "missed:",
      report["counts"]["missed_objects"])
assert report["counts"]["missed_objects"] == 2, report["counts"]

print("\nALL EVALUATION CHECKS PASSED")
