"""Recompute the companion tables. These experiments have different endpoints."""

import json
from collections import defaultdict
from statistics import mean, median

from .records import ROOT, check, rows, unique


def earlier():
    def source(name):
        return rows(name + ".csv", ROOT / "data" / "earlier")

    latent = {}
    for name in ("moss_controls", "moss_rollouts"):
        for r in source(name):
            if int(r["step"]) == 8:
                result = latent.setdefault(r["case"], {})
                key = r["policy"]
                value = float(r["rel_pct"])
                check(result.get(key, value) == value, f"MOSS repeat {key}")
                result[key] = value
    check(all(x["identity"] == 0 and x["split_bf16"] > 0 for x in latent.values()), "MOSS control")

    storage = {}
    for r in source("storage"):
        if int(r["count"]) == 4:
            trials = json.loads(r["trials"])
            storage[r["mode"]] = {
                "tensor_mib": float(r["MiB"]) + float(r["CPU_cache_MiB"]),
                "edit_ms": median(trials[2:]) if trials else None,
            }

    # First sum the four sites *within* an iteration. Then take the median.
    samples = unique(
        source("branches"), lambda r: (r["adapters"], r["arm"], int(r["iteration"]), r["site"])
    )
    check(len(samples) == 432, "branch records")
    totals = defaultdict(float)
    for (count, arm, rep, _), r in samples.items():
        totals[count, arm, rep] += float(r["ms"])
    branch = {
        str(n): {
            arm: median(totals[str(n), arm, i] for i in range(12))
            for arm in ("serial", "packed", "shared8")
        }
        for n in (1, 2, 4)
    }

    prefix = {}
    for config in ("12/6", "14/5", "14/7"):
        tests = [
            r for r in source("prefix") if r["depth_resident"] == config and r["mode"] == "scout"
        ]
        check(len(tests) == 12, "prefix records")
        prefix[config] = {
            "median_ms": median(float(r["ms"]) for r in tests),
            "same_plan": sum(r["same_plan"] == "True" for r in tests),
        }

    objects, scores = source("objects"), source("scores")
    localization = {}
    for method in sorted({r["method"] for r in objects}):
        obj = [r for r in objects if r["method"] == method]
        reg = [r for r in scores if r["method"] == method]
        check(len(obj) == 36 and len(reg) in (0, 48), "spatial coverage")
        m = {k: sum(float(r[k]) for r in obj) for k in ("top_box", "top_word")}
        if reg:
            m.update({k: mean(float(r[k]) for r in reg) for k in ("hit", "wrong")})
        localization[method] = m
    return {
        "moss_step8_pct": latent,
        "four_lora": storage,
        "branch_ms": branch,
        "prefix": prefix,
        "localization": localization,
    }


if __name__ == "__main__":
    print(json.dumps(earlier(), indent=2, allow_nan=False))
