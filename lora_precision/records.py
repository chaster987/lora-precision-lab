"""Load the published B390 observations and rebuild each decision independently."""

import csv
import hashlib
import json
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path

from .policy import choose, shortlist

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "b390"
SITES = ("attn", "wo", "mlp", "down")
BLOCKS = range(1, 29)
GRID = frozenset((i, s) for i in BLOCKS for s in SITES)
ARMS = ("bf16", "repeat", "weight", "prior", "adaptive", "int8")
BUDGET = 14
PARTS = {
    "attn": ("attn.wq", "attn.wk", "attn.wv", "attn.gate"),
    "wo": ("attn.wo",),
    "mlp": ("mlp.gate", "mlp.up"),
    "down": ("mlp.down",),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rows(name, directory=DATA):
    with (directory / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def unique(records, key):
    result = {}
    for row in records:
        k = key(row)
        check(k not in result, f"duplicate observation {k}")
        result[k] = row
    return result


def group(row):
    return int(row["block"]), row["site"]


def route(scores, budget=BUDGET):
    return choose(scores, budget, blocks=len(BLOCKS), sites=SITES)


def static_scores():
    weights = unique(rows("weights.csv"), lambda r: (int(r["block"]), r["part"]))
    check(weights.keys() == {(i, p) for i, s in GRID for p in PARTS[s]}, "factor coverage")
    magnitudes = {
        (i, s): sum(float(weights[i, p]["lora_frobenius"]) ** 2 for p in PARTS[s]) for i, s in GRID
    }
    calibration = unique(rows("calibration.csv"), lambda r: (group(r), int(r["step"])))
    check(calibration.keys() == {(k, t) for k in GRID for t in range(1, 7)}, "prior coverage")
    prior = {k: sum(float(calibration[k, t]["error_write"]) for t in range(1, 7)) for k in GRID}
    return {"weight": magnitudes, "prior": prior}


def reconstruct(cases):
    """Rebuild policies before loading the recorded routes used as the answer key."""
    measurements = defaultdict(dict)
    for row in rows("scores.csv"):
        dest = measurements[row["group"], row["arm"]]
        check(group(row) not in dest, "duplicate probe")
        dest[group(row)] = float(row["score"])
    expected = {(g, "adaptive") for g in cases} | {(g, "short") for g in cases[3:]}
    check(measurements.keys() == expected, "unexpected probe groups")
    baseline = static_scores()
    scores, masks = {}, {}
    for g in cases:
        scores[g] = dict(baseline, adaptive=measurements[g, "adaptive"])
        masks[g] = {a: route(sc) for a, sc in scores[g].items()}
        masks[g].update(bf16=frozenset(), repeat=frozenset(), int8=GRID)
    fit = [masks[g]["adaptive"] for g in cases[:3]]
    for g in cases[3:]:
        masks[g]["short"] = shortlist(fit, measurements[g, "short"], BUDGET)

    executed = load("routes.json")
    check(executed.keys() == masks.keys(), "case mismatch")
    for g, policies in masks.items():
        check(executed[g].keys() == policies.keys(), f"policy mismatch for {g}")
        for arm, mask in policies.items():
            actual = executed[g][arm]
            check(
                len(actual) == len(mask) and set(actual) == {f"{i}/{s}" for i, s in mask},
                f"decision mismatch for {g} {arm}",
            )
    return scores, masks


def check_controls():
    checks = rows("controls.csv")
    check(len(checks) == 80, "incomplete delta checks")
    for r in checks:
        check(
            float(r["l2_squared"]) > 0
            and 0 <= float(r["rel_error"]) < 1e-5
            and float(r["disabled_error"]) > 0.999,
            "LoRA delta or negative control failed",
        )
    gram = [r for r in checks if r["relative_gram_gap"]]
    check(
        len(gram) == 20
        and all(
            float(r["max_h8_gap"]) == 0 and 0 <= float(r["relative_gram_gap"]) < 1e-4 for r in gram
        ),
        "probe control failed",
    )


def check_runs(cases, masks):
    runs = unique(rows("runs.csv"), lambda r: (r["group"], r["arm"]))
    keys = {(g, arm) for g in cases for arm in masks[g]}
    check(runs.keys() == keys, "incomplete runs")
    steps = unique(rows("steps.csv"), lambda r: (r["group"], r["arm"], int(r["step"])))
    check(steps.keys() == {(g, a, t) for g, a in keys for t in range(1, 7)}, "step coverage")
    boxes = load("boxes.json")
    region = unique(rows("regions.csv"), lambda r: (r["group"], r["arm"], r["object"]))
    check(region.keys() == {(g, a, b) for g, a in keys for b in boxes[g]}, "box coverage")
    for g, order in cases.items():
        observed = sorted(ARMS, key=lambda a: int(runs[g, a]["slot"]))
        check(observed == order, f"run order for {g}")
        for arm, mask in masks[g].items():
            label = f"{g} {arm}"
            r = runs[g, arm]
            check(r["noise"] == runs[g, "bf16"]["noise"], f"noise mismatch {label}")
            check(
                int(r["seen"]) == 6 * len(GRID) and int(r["int8_calls"]) == 5 * len(mask),
                f"wrong projection counts {label}",
            )
            trace = [steps[g, arm, t] for t in range(1, 7)]
            check(
                all(
                    int(s["reads"]) == 23 and int(s["resident_blocks"]) == 5 and float(s["ms"]) > 0
                    for s in trace
                ),
                f"streaming {label}",
            )
            for field, total in (("ms", "ms"), ("io_wait_ms", "wait_ms")):
                check(
                    isclose(sum(float(s[field]) for s in trace), float(r[total]), abs_tol=1e-6),
                    f"bad total {label} {field}",
                )
            for metric in ("ssim", "mae"):
                vals = [float(region[g, arm, b][metric]) for b in boxes[g]]
                check(
                    len(vals) == 6 and isclose(sum(vals) / 6, float(r["roi_" + metric])),
                    f"bad box average {label}",
                )
            check(
                0 <= float(r["mae"]) <= 255
                and -1 <= float(r["ssim"]) <= 1.000001
                and isfinite(float(r["cos_bf16"])),
                f"bad quality {label}",
            )
            if arm in ("bf16", "adaptive"):
                png = ROOT / "assets" / f"{g}_{arm}.png"
                check(hashlib.sha256(png.read_bytes()).hexdigest() == r["sha256"], png.name)
    return runs


def read_study():
    cases = {f"{c['scene']}_{c['seed']}": c["order"] for c in load("protocol.json")["cases"]}
    check(len(cases) == 6, "expected six prompt/seed pairs")
    for slot in zip(*cases.values()):
        check(set(slot) == set(ARMS), "unbalanced run order")
    check_controls()
    scores, masks = reconstruct(list(cases))
    runs = check_runs(cases, masks)
    return list(cases), scores, masks, runs
