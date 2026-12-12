"""Paid K5 experiments for decoupled auxiliary substitution."""
import json
import random
from math import isfinite

from v10.decoupled.policy import paired_evidence


def run(oracle, file, budget, seed, mode, quote, emit=lambda row: None):
    rng = random.Random(seed)
    domains = tuple(tuple(v) for v in file.independent_set)
    targets = tuple(file.target_settings)
    auxiliary = rng.sample(list(file.auxiliary_settings), min(2 * len(targets), len(file.auxiliary_settings)))
    observed_targets = {}
    observed_aux = {s: {} for s in auxiliary}
    complete = {}
    predicted = {}
    seen = set()
    action_count = 0

    def sample():
        return tuple(rng.choice(d) for d in domains)

    def query(cfg, setting, phase, ceiling):
        nonlocal action_count
        key = (cfg, setting)
        if key in oracle.cache:
            return oracle.cache[key]
        if action_count >= 10000:
            return None
        price = quote(cfg, setting)
        if price is None or not isfinite(price) or price < 0 or oracle.spent + price > ceiling + 1e-9:
            return None
        result = oracle._query(cfg, [setting], "one" if setting in targets else "auxiliary")
        action_count += 1
        value = oracle.cache.get(key)
        if value is not None:
            if setting in targets:
                observed_targets.setdefault(cfg, {})[setting] = value
                if all(t in observed_targets[cfg] for t in targets):
                    complete[cfg] = tuple(observed_targets[cfg][t] for t in targets)
            else:
                observed_aux[setting][cfg] = value
            emit(dict(phase=phase, config=cfg, setting=setting, value=value, cost=result["cost"], spent=oracle.spent))
        return value

    def mixed(cfg, choices, ceiling):
        values = []
        for target, source in zip(targets, choices):
            setting = source or target
            value = query(cfg, setting, "mixed", ceiling)
            if value is None:
                return None
            values.append(value)
        return tuple(values)

    init_cap = budget * .15
    for _ in range(1000):
        if action_count >= 10000:
            break
        if oracle.spent < budget * .10 or not seen:
            cfg = sample()
        else:
            candidates = [sample() for _ in range(32)]
            cfg = max(candidates, key=lambda x: min(
                (sum(a != b for a, b in zip(x, y)) for y in seen), default=len(domains)))
        if cfg in seen:
            continue
        seen.add(cfg)
        before = oracle.spent
        for setting in targets + tuple(auxiliary):
            query(cfg, setting, "calibration", init_cap)
        if oracle.spent == before or oracle.spent >= init_cap - 1e-9:
            break

    target_vectors = {cfg: tuple(vals.get(t) for t in targets) for cfg, vals in observed_targets.items()}
    evidence = paired_evidence(target_vectors, observed_aux)
    choices = []
    for axis in range(len(targets)):
        options = [e for e in evidence if e["objective"] == axis and e["correlation"] > .75]
        choices.append(max(options, key=lambda e: e["correlation"])["source"] if options and mode != "target" else None)
    emit(dict(phase="selection", choices=choices, complete=len(complete), spent=oracle.spent))
    predicted.update(complete)

    def neighbor(pool):
        center = min(pool, key=lambda cfg: sum(pool[cfg]))
        for _ in range(10):
            cfg = list(center)
            for _ in range(1 if rng.random() < .5 else 2):
                i = rng.randrange(len(domains))
                cfg[i] = rng.choice(domains[i])
            cfg = tuple(cfg)
            if cfg not in seen:
                return cfg
        return sample()

    # The first half of remaining budget is available for mixed evaluations.
    mixed_cap = init_cap + (budget - init_cap) * .5
    if mode != "target":
        for _ in range(10000):
            if not predicted or oracle.spent >= mixed_cap or action_count >= 10000:
                break
            cfg = neighbor(predicted)
            if cfg in seen:
                continue
            seen.add(cfg)
            before = oracle.spent
            values = mixed(cfg, choices, mixed_cap)
            if values is not None:
                predicted[cfg] = values
            if oracle.spent == before:
                break

    # Verify mixed elite inside the second half of the budget.
    # Three variants differ only in the number of promoted configurations.
    verification_count = 0 if mode == "target" else (5 if mode == "mixed5" else 15)
    for cfg in sorted((c for c in predicted if c not in complete), key=lambda c: sum(predicted[c]))[:verification_count]:
        for setting in targets:
            query(cfg, setting, "verification", budget)
    for _ in range(10000):
        if not complete or action_count >= 10000:
            break
        cfg = neighbor(complete)
        if cfg in seen and cfg in complete:
            continue
        seen.add(cfg)
        before = oracle.spent
        for setting in targets:
            query(cfg, setting, "target_search", budget)
        if oracle.spent == before:
            break
    emit(dict(phase="finished", complete=len(complete), choices=choices, spent=oracle.spent))
    return "completed"
