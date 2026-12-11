"""Deterministic reference components under the same V10 interface."""


def choose_center(view, rng):
    vectors = view["front"]
    k = len(vectors[0])
    low = [min(v[j] for v in vectors) for j in range(k)]
    high = [max(v[j] for v in vectors) for j in range(k)]
    scaled = [tuple((v[j] - low[j]) / (high[j] - low[j] or 1.0) for j in range(k)) for v in vectors]
    idx = min(range(len(vectors)), key=lambda i: (max(scaled[i]), sum(scaled[i])))
    radius = 1 + int(view["stalled"] >= 8) + int(view["stalled"] >= 20)
    return idx, min(radius, view["n_parameters"])


def choose_auxiliary(options, view, rng):
    del view, rng
    return max(range(len(options)), key=lambda i: abs(options[i][2]) / (options[i][4] or 1.0))


def choose_promotion(ranks, objective, view, rng):
    del objective, view, rng
    return min(range(len(ranks)), key=lambda i: ranks[i])
