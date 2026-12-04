"""Collect the metrics from the step 1 evaluation logs into summary.json.

tools/test.py ends by printing the metrics dict returned by dataset.evaluate().
This reads that dict back out of each log. It reports what the logs contain and
nothing else: a stage with no metrics dict is recorded as metrics = null.

Usage: python summarize.py <results dir> [mini|fullval]
"""
import ast
import csv
import json
import os
import re
import sys

out = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "mini"
DATASET = {
    "mini": "nuScenes v1.0-mini (mini_val, 81 frames)",
    "fullval": "nuScenes v1.0-trainval (val, 6019 frames)",
}[mode]

# Published results on the FULL nuScenes validation set (MIT README). nuScenes-mini
# has 81 validation frames from 2 scenes, so mini numbers are not comparable to these.
PUBLISHED_FULL_VAL = {
    "10_det_fusion": {"object/map": 0.6852, "object/nds": 0.7138},
    "11_seg_fusion": {"map/mean/iou@max": 0.6295},
    "12_det_lidar": {"object/map": 0.6468, "object/nds": 0.6928},
}
HEADLINE = {
    "10_det_fusion": ["object/map", "object/nds"],
    "11_seg_fusion": ["map/mean/iou@max"],
    "12_det_lidar": ["object/map", "object/nds"],
}


def last_metrics_dict(path):
    """Return the last non-empty dict of numbers printed in the log.

    The dict is not always on a line of its own: after the map evaluation it follows
    the progress bar, which ends with a carriage return and no newline.
    """
    if not os.path.exists(path):
        return None
    found = None
    with open(path, errors="replace") as f:
        text = f.read()
    for line in re.split(r"[\r\n]+", text):
        start, end = line.find("{'"), line.rfind("}")
        if start < 0 or end < start:
            continue
        try:
            # Classes absent from the split have nan errors; nan is not a literal.
            d = ast.literal_eval(re.sub(r"\bnan\b", "None", line[start:end + 1]))
        except (ValueError, SyntaxError):
            continue
        if isinstance(d, dict) and d and all(v is None or isinstance(v, (int, float)) for v in d.values()):
            found = d
    return found


status = {}
status_path = os.path.join(out, "status.tsv")
if os.path.exists(status_path):
    with open(status_path) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            status[row["stage"]] = {"exit_code": int(row["exit_code"]), "seconds": int(row["seconds"])}

summary = {"dataset": DATASET, "stages": status, "evals": {}}
for name, keys in HEADLINE.items():
    metrics = last_metrics_dict(os.path.join(out, name + ".log"))
    summary["evals"][name] = {
        "exit_code": status.get(name, {}).get("exit_code"),
        "headline": None if metrics is None else {k: metrics.get(k) for k in keys},
        "published_full_val": PUBLISHED_FULL_VAL[name],
        "metrics": metrics,
    }

with open(os.path.join(out, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2, sort_keys=True)

print("stage             exit  seconds")
for stage, s in status.items():
    print("%-17s %-5s %s" % (stage, s["exit_code"], s["seconds"]))
print()
print("dataset: " + DATASET)
note = "comparable" if mode == "fullval" else "not comparable to mini"
print("eval           headline                                   published on full val (%s)" % note)
for name, e in summary["evals"].items():
    print("%-14s %-42s %s" % (name, json.dumps(e["headline"]), json.dumps(e["published_full_val"])))
