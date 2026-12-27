"""Policies only see step-one scores. Lower scores take the low-precision path."""

from collections.abc import Mapping, Sequence
from math import isfinite

Group = tuple[int, str]  # (one-based transformer block, projection family)


def choose(
    scores: Mapping[Group, float], per_site: int, *, blocks: int, sites: Sequence[str]
) -> frozenset[Group]:
    """Minimize total estimated squared error under equal counts per site.

    Scores must cover the entire grid. Use ascending block number to break ties.
    One group may cover several projections sharing the same input activation.
    """
    if type(blocks) is not int or blocks < 1:
        raise ValueError("blocks must be a positive integer")
    if type(per_site) is not int or not 0 <= per_site <= blocks:
        raise ValueError("invalid per-site budget")
    if (
        not sites
        or isinstance(sites, str)
        or len(sites) != len(set(sites))
        or not all(isinstance(s, str) and s for s in sites)
    ):
        raise ValueError("provide distinct projection family names")
    grid = {(i, site) for site in sites for i in range(1, blocks + 1)}
    if scores.keys() != grid:
        raise ValueError("scores must cover the complete block x site grid")
    if any(not isfinite(x) or x < 0 for x in scores.values()):
        raise ValueError("scores must be finite and nonnegative")
    result = set()
    for site in sites:
        candidates = ((scores[i, site], i) for i in range(1, blocks + 1))
        result.update((i, site) for _, i in sorted(candidates)[:per_site])
    return frozenset(result)


def shortlist(
    masks: Sequence[frozenset[Group]], scores: Mapping[Group, float], per_site: int
) -> frozenset[Group]:
    """Freeze unanimous decisions from earlier runs. Probe only disputed groups."""
    if not masks:
        raise ValueError("need calibration masks")
    fixed = frozenset.intersection(*masks)
    pool = frozenset.union(*masks) - fixed
    if scores.keys() != pool or any(not isfinite(x) or x < 0 for x in scores.values()):
        raise ValueError("expected one valid score for each disputed group")
    result = set(fixed)
    for site in {s for _, s in fixed | pool}:
        if any(sum(s == site for _, s in m) != per_site for m in masks):
            raise ValueError("incompatible calibration budgets")
        need = per_site - sum(s == site for _, s in fixed)
        ranked = sorted((scores[i, s], i) for i, s in pool if s == site)
        result.update((i, site) for _, i in ranked[:need])
    return frozenset(result)
