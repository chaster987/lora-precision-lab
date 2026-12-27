"""Recompute per-example statistics. The data split differs for timing and ranking."""

from math import sqrt
from statistics import mean, median

from .records import ARMS, BLOCKS, GRID, SITES, check, group, read_study, route, rows, unique


def spearman(left, right):
    """Spearman rho for the 28 distinct observations in one projection family."""

    def ranks(values):
        check(len(set(values)) == len(values), "tied ranks in recorded data")
        order = sorted(range(len(values)), key=values.__getitem__)
        return {index: place for place, index in enumerate(order)}

    n = len(left)
    check(n == len(right) and n >= 2, "rank lengths")
    a, b = ranks(left), ranks(right)
    return 1 - 6 * sum((a[i] - b[i]) ** 2 for i in range(n)) / (n * (n * n - 1))


def direct_probe_check(scores, masks, groups):
    """Reconstruct decisions using the separate explicit output-space product."""
    audit = unique(
        [r for r in rows("audit.csv") if int(r["step"]) == 1],
        lambda r: (r["group"], group(r)),
    )
    gaps = {}
    for g in groups:
        direct = {k: float(audit[g, k]["error"]) for k in GRID}
        check(route(direct) == masks[g]["adaptive"], f"direct probe mismatch {g}")
        gaps[g] = max(
            abs(direct[k] - scores[g]["adaptive"][k]) / max(direct[k], 1e-20) for k in GRID
        )
        check(gaps[g] < 1e-4, f"Gram score mismatch {g}")
    return gaps


def future_errors(groups):
    # The observation at step 1 cannot be used as a prediction target.
    audit = unique(rows("audit.csv"), lambda r: (r["group"], int(r["step"]), group(r)))
    check(
        audit.keys() == {(g, t, k) for g in groups for t in range(1, 7) for k in GRID},
        "audit coverage",
    )
    future = {}
    for g in groups:
        errors = {k: sum(float(audit[g, t, k]["error_write"]) for t in range(2, 7)) for k in GRID}
        energy = sum(float(audit[g, t, k]["delta16"]) for t in range(2, 7) for k in sorted(GRID))
        check(energy > 0 and all(e >= 0 for e in errors.values()), "invalid write energies")
        future[g] = errors, energy
    return future


def write_pct(mask, observation):
    """Normalize by the energy of *all* BF16 updates, including protected ones."""
    errors, energy = observation
    return 100 * sqrt(sum(errors[k] for k in sorted(mask)) / energy)


def rankings(scores, masks, future):
    results = {}
    for arm in ("weight", "prior", "adaptive"):
        rhos, hits = [], []
        for g, (errors, _) in future.items():
            hindsight = route(errors)
            for site in SITES:
                keys = [(i, site) for i in BLOCKS]
                rhos.append(spearman([scores[g][arm][k] for k in keys], [errors[k] for k in keys]))
                hits.append(len(masks[g][arm] & hindsight & set(keys)))
        results[arm] = {"rho": mean(rhos), "hits_of_14": mean(hits)}
    return results


def matched_times(groups):
    times = unique(
        rows("matched.csv"), lambda r: (r["group"], r["arm"], int(r["step"]), int(r["block"]))
    )
    check(
        times.keys()
        == {(g, a, t, b) for g in groups for a in ARMS for t in range(1, 7) for b in BLOCKS},
        "matched coverage",
    )
    check(all(float(r["ms"]) > 0 for r in times.values()), "invalid block timing")
    return {
        (g, a): [sum(float(times[g, a, t, b]["ms"]) for b in BLOCKS) for t in range(1, 7)]
        for g in groups
        for a in ARMS
    }


def short_probe(cases, masks):
    times = unique(rows("probe_times.csv"), lambda r: (r["group"], r["arm"], int(r["block"])))
    check(
        times.keys()
        == {(g, a, i) for g in cases[3:] for a in ("bf16", "full", "short") for i in BLOCKS},
        "short probe timing coverage",
    )
    diffs = {
        g: sum(float(times[g, "full", i]["ms"]) - float(times[g, "short", i]["ms"]) for i in BLOCKS)
        for g in cases[3:]
    }
    fit = [masks[g]["adaptive"] for g in cases[:3]]
    return {
        "probed": len(frozenset.union(*fit) - frozenset.intersection(*fit)),
        "shared_of_56": {g: len(masks[g]["adaptive"] & masks[g]["short"]) for g in cases[3:]},
        "saved_ms": diffs,
        "mean_saved_ms": mean(diffs.values()),
    }


def analyze():
    cases, scores, masks, runs = read_study()
    future = future_errors(cases[:3])
    times = matched_times(cases[:3])
    summary = {}
    for a in ARMS:
        saved = [float(runs[g, "bf16"]["ms"]) - float(runs[g, a]["ms"]) for g in cases]
        first = [times[g, a][0] - times[g, "bf16"][0] for g in future]
        tail = [sum(times[g, "bf16"][1:]) - sum(times[g, a][1:]) for g in future]
        measures = {
            k: mean(float(runs[g, a][k]) for g in cases)
            for k in (
                "ms",
                "wait_ms",
                "mae",
                "ssim",
                "roi_ssim",
                "roi_mae",
                "vs_repeat_ssim",
                "cos_bf16",
                "vae_ms",
            )
        }
        summary[a] = {
            **measures,
            "saved_ms": mean(saved),
            "median_saved_ms": median(saved),
            "median_saved_pct": median(
                100 * d / float(runs[g, "bf16"]["ms"]) for g, d in zip(cases, saved)
            ),
            "faster": sum(d > 0 for d in saved),
            "block_ms": mean(sum(times[g, a]) for g in future),
            "block_saved_pct": mean(
                100 * (1 - sum(times[g, a]) / sum(times[g, "bf16"])) for g in future
            ),
            "first_extra_ms": mean(first),
            "tail_saved_ms": mean(tail),
            "write_pct": mean(write_pct(masks[g][a], vals) for g, vals in future.items()),
        }
    # Offline counterfactuals have no corresponding generated image or run time.
    sweep = {
        q: {
            a: mean(write_pct(route(scores[g][a], q), vals) for g, vals in future.items())
            for a in ("weight", "prior", "adaptive")
        }
        for q in (0, 7, 14, 21, 28)
    }
    adapt = [masks[g]["adaptive"] for g in cases]
    common, union = frozenset.intersection(*adapt), frozenset.union(*adapt)
    best = [
        g
        for g in cases
        if all(
            float(runs[g, "adaptive"]["ssim"]) > float(runs[g, a]["ssim"])
            and float(runs[g, "adaptive"]["mae"]) < float(runs[g, a]["mae"])
            for a in ("weight", "prior", "int8")
        )
    ]
    return {
        "cases": cases,
        "summary": summary,
        "prediction": rankings(scores, masks, future),
        "max_relative_gram_gap": direct_probe_check(scores, masks, cases[:3]),
        "routes": {
            "always_int8": len(common),
            "always_bf16": len(GRID - union),
            "variable": len(union - common),
        },
        "beats_all_three_on_both_metrics": best,
        "median_abs_repeat_gap_ms": median(
            abs(float(runs[g, "bf16"]["ms"]) - float(runs[g, "repeat"]["ms"])) for g in cases
        ),
        "short_probe": short_probe(cases, masks),
        "offline_write_pct": sweep,
    }
