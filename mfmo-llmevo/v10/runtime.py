"""Fixed paid-query loop for generated V10 decision components."""
from math import isfinite, sqrt
from random import Random


def _dominates(a, b):
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def _ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    first = 0
    while first < len(order):
        last = first + 1
        while last < len(order) and values[order[last]] == values[order[first]]:
            last += 1
        for i in order[first:last]:
            ranks[i] = (first + last + 1) / 2
        first = last
    return ranks


def _correlation(a, b):
    x, y = _ranks(a), _ranks(b)
    middle = (len(x) + 1) / 2
    x, y = [r - middle for r in x], [r - middle for r in y]
    scale = sqrt(sum(r*r for r in x) * sum(r*r for r in y))
    return sum(i*j for i, j in zip(x, y)) / scale if scale else None


def calibration_options(observed, sources, blinded=False):
    options = []
    for source, samples in sources.items():
        pairs = [(value, observed[cfg], cost) for cfg, (value, cost) in samples.items() if cfg in observed]
        if len(pairs) < 8:
            continue
        values = [value for value, _, _ in pairs]
        for axis in range(len(pairs[0][1])):
            targets = [vector[axis] for _, vector, _ in pairs]
            a, b = _correlation(values[:5], targets[:5]), _correlation(values[5:], targets[5:])
            correlation = _correlation(values, targets)
            if not blinded and (a is None or b is None or correlation is None
                                or a*b <= 0 or a*correlation <= 0 or abs(correlation) < 0.35):
                continue
            options.append((source, axis, 0.0 if blinded else correlation, len(pairs),
                            sum(cost for _, _, cost in pairs) / len(pairs)))
    return tuple(options)


def choose_index(callback, options, *args):
    choice = callback(*args)
    if type(choice) is not int or not 0 <= choice < len(options):
        raise ValueError("Component must return a valid index")
    return choice


def run_policy(policy, file, oracle, budget, seed, *, mode="ranked", max_actions=10000,
               aux_fraction=0.08, emit=lambda event: None):
    if mode not in ("ranked", "blinded", "target_only") or not 0 < aux_fraction < 1:
        raise ValueError("Invalid V10 protocol")
    domains = tuple(tuple(x) for x in file.independent_set)
    if not domains or any(not x for x in domains):
        raise ValueError("Empty configuration domain")
    rng = Random(seed)
    observed, front, sources = {}, {}, {}
    spent_aux = 0.0
    actions = 0
    stop = None

    def target(config, origin, **provenance):
        nonlocal actions, stop
        if config in observed or actions >= max_actions or stop:
            return
        result = oracle.targets(config)
        actions += 1
        vector = result.get("target_vector")
        if vector is not None:
            vector = tuple(vector)
            if len(vector) != len(file.target_settings) or not all(isfinite(v) for v in vector):
                raise ValueError("Invalid target vector")
            observed[config] = vector
            enters = not any(_dominates(v, vector) for v in front.values())
            if enters:
                for old in [c for c, v in front.items() if _dominates(vector, v)]:
                    del front[old]
                front[config] = vector
            emit(dict(event="target", config=config, origin=origin, cost=result["cost"],
                      enters_front=enters, vector=vector, **provenance))
        if result.get("budget_exhausted"):
            stop = result["status"]

    def auxiliary(config, source, stage):
        nonlocal actions, spent_aux, stop
        if actions >= max_actions or stop:
            return None
        samples = sources.setdefault(source, {})
        if config in samples:
            return samples[config][0]
        price = oracle.quote_auxiliary(config, source)
        if price is None or price <= 0 or price > aux_fraction*budget - spent_aux:
            return None
        result = oracle.auxiliary(config, source)
        actions += 1
        cost = result["cost"]
        if cost > price + 1e-8:
            raise RuntimeError("Auxiliary quote and charge disagree")
        spent_aux += cost
        value = result.get("value")
        if value is not None:
            samples[config] = (float(value), cost)
            emit(dict(event="auxiliary", source=source, config=config, stage=stage, cost=cost,
                      value=None if mode == "blinded" else value, spent_aux=spent_aux))
        if result.get("budget_exhausted"):
            stop = result["status"]
        return value

    def uniform():
        return tuple(rng.choice(domain) for domain in domains)

    def nearby(center, radius):
        proposal = list(center)
        mutable = [i for i, domain in enumerate(domains) if len(domain) > 1]
        for i in rng.sample(mutable, min(radius, len(mutable))):
            proposal[i] = rng.choice([x for x in domains[i] if x != center[i]])
        return tuple(proposal)

    for _ in range(64):
        if len(observed) >= 8 or stop or actions >= max_actions:
            break
        target(uniform(), "calibration")

    if mode != "target_only" and len(observed) == 8:
        shared = tuple(observed)
        candidates = list(file.auxiliary_settings)
        short = rng.sample(candidates, min(8, len(candidates)))
        priced = [(oracle.quote_auxiliary(shared[0], source), source) for source in short]
        cheapest = sorted(pair for pair in priced if pair[0] is not None and pair[0] > 0)[:3]
        # Fully pair one source before widening the source set.
        for _, source in cheapest:
            for cfg in shared:
                auxiliary(cfg, source, "calibration")

    options = calibration_options(observed, sources, blinded=mode == "blinded")
    emit(dict(event="calibration_summary", paired_sources=[(s, len(v)) for s, v in sources.items()],
              eligible_source_objectives=len(options), spent_aux=spent_aux))
    stalled = 0
    round_body = 0
    while front and actions < max_actions and not stop:
        extrema = [min(front, key=lambda cfg: front[cfg][axis])
                   for axis in range(len(file.target_settings))]
        centers = tuple(dict.fromkeys(extrema + list(front)[::-1]))[:max(64, len(extrema))]
        rows = tuple((cfg, front[cfg]) for cfg in centers)
        view = dict(front=tuple(v for _, v in rows), n_parameters=len(domains),
                    n_targets=len(observed), stalled=stalled)
        choice = policy.choose_center(dict(view), rng)
        if (not isinstance(choice, (tuple, list)) or len(choice) != 2
                or type(choice[0]) is not int or not 0 <= choice[0] < len(rows)
                or type(choice[1]) is not int or not 1 <= choice[1] <= len(domains)):
            raise ValueError("choose_center must return a valid (index, radius)")
        idx, radius = choice
        center, center_vector = rows[idx]
        view.update(center_index=idx, center_objectives=center_vector, radius=radius)
        pool = tuple(dict.fromkeys(c for c in (nearby(center, radius) for _ in range(12)) if c not in observed))
        if not pool or round_body % 10 == 9:
            pool = tuple(dict.fromkeys(c for c in (uniform() for _ in range(12)) if c not in observed))
        if not pool:
            break
        previous = tuple(front)
        chosen = pool[0]
        origin = "direct_target"
        provenance = {}
        if options and spent_aux < aux_fraction*budget and round_body % 3 == 0:
            option_index = (
                0 if mode == "blinded"
                else choose_index(policy.choose_auxiliary, options, options, dict(view), rng)
            )
            source, axis, correlation, _, _ = options[option_index]
            probe = [(cfg, auxiliary(cfg, source, "screen")) for cfg in pool[:4]]
            probe = [(cfg, value) for cfg, value in probe if value is not None]
            if len(probe) >= 2:
                ranks = _ranks([v if correlation >= 0 else -v for _, v in probe])
                pick = (rng.randrange(len(probe)) if mode == "blinded"
                        else choose_index(policy.choose_promotion, probe, tuple(ranks), axis, dict(view), rng))
                chosen = probe[pick][0]
                origin = "blinded_promotion" if mode == "blinded" else "ranked_promotion"
                provenance = dict(source=source, objective=axis, shortlist=len(probe),
                                  rank=None if mode == "blinded" else ranks[pick])
        target(chosen, origin, **provenance)
        stalled = stalled + 1 if previous == tuple(front) else 0
        round_body += 1
    emit(dict(event="end", spent_aux=spent_aux, mode=mode, actions=actions))
    return stop or ("query_limit_reached" if actions >= max_actions else "candidate_space_exhausted")
