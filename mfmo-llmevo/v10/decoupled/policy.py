"""Paired evidence and prediction for per-target auxiliary substitution."""
from math import isfinite
from ..runtime import _correlation


def paired_evidence(targets, auxiliaries):
    """Build source/objective evidence from matching, paid configurations.

    targets maps configuration tuples to per-setting measured values.
    auxiliaries maps sources to configuration/value dictionaries.
    """
    if not targets:
        return []
    count = len(next(iter(targets.values())))
    evidence = []
    for source, samples in auxiliaries.items():
        for axis in range(count):
            pairs = [(float(value), float(targets[cfg][axis]))
                     for cfg, value in samples.items()
                     if cfg in targets and targets[cfg][axis] is not None]
            pairs = [(x, y) for x, y in pairs if isfinite(x) and isfinite(y)]
            if len(pairs) < 3:
                continue
            xs, ys = zip(*pairs)
            corr = _correlation(xs, ys)
            xmean, ymean = sum(xs) / len(xs), sum(ys) / len(ys)
            variance = sum((x - xmean) ** 2 for x in xs)
            if corr is None or variance == 0:
                continue
            slope = sum((x - xmean) * (y - ymean) for x, y in pairs) / variance
            evidence.append(dict(source=source, objective=axis, correlation=corr,
                                 pairs=len(pairs), slope=slope, intercept=ymean - slope * xmean))
    return evidence


def validate_choices(choices, evidence, objective_count):
    """Each objective selects a source with observed mapping, or None."""
    if len(choices) != objective_count:
        raise ValueError("One choice is required per target")
    supported = {(item["objective"], item["source"]) for item in evidence}
    for axis, source in enumerate(choices):
        if source is not None and (axis, source) not in supported:
            raise ValueError("Selected source lacks paid paired evidence")
    return tuple(choices)


def estimate(source_value, item):
    """Map an auxiliary observation to the target scale for search only."""
    value = item["intercept"] + item["slope"] * float(source_value)
    if not isfinite(value):
        raise ValueError("Non-finite estimated target")
    return value
