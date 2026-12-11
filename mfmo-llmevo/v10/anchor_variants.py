"""Create paired search-center ablations without changing either original policy."""
import ast
import hashlib
import json
from pathlib import Path

SOURCES = {
    "0061": "mfmo-llmevo/results/v9c_b300_fold1_20261210/v9c-b300-fold1-k5-r2/search/frozen_algorithm.py",
    "0104": "mfmo-llmevo/results/b_legacy_holdout_audit_20261203/policies/k3/b-policy-init.py",
}
VARIANTS = ("balanced", "rotating")


def _anchor_options(kind):
    return f"""
def _v10_neighbor(entries, domains, seen, state, rng):
    if not entries:
        return [rng.choice(choices) for choices in domains]
    vectors = [vec for _, vec in entries]
    k = len(vectors[0])
    minima = [min(v[j] for v in vectors) for j in range(k)]
    maxima = [max(v[j] for v in vectors) for j in range(k)]
    scaled = [tuple((v[j]-minima[j])/(maxima[j]-minima[j] or 1.0)
                    for j in range(k)) for v in vectors]
    axis = state.get('_v10_axis', 0)
    state['_v10_axis'] = axis + 1
    quality = tuple(minima)
    stagnant = state.get('_v10_stagnant', 0) + 1 if state.get('_v10_quality') == quality else 0
    state['_v10_stagnant'] = stagnant
    state['_v10_quality'] = quality
    if {kind!r} == 'balanced':
        idx = min(range(len(entries)), key=lambda i: (max(scaled[i]), sum(scaled[i])))
        radius = 1 + int(stagnant >= 8) + int(stagnant >= 24)
    else:
        j = (axis // 4) % k
        idx = min(range(len(entries)), key=lambda i: (0.8 * scaled[i][j] + 0.2 * sum(scaled[i])/k,
                                                      sum(scaled[i])))
        radius = 1 + int(stagnant >= 5) + int(stagnant >= 12) + int(stagnant >= 25)
    base = entries[idx][0]
    dims = [i for i, choices in enumerate(domains) if len(choices) > 1]
    for _ in range(10):
        candidate = list(base)
        for i in rng.sample(dims, min(len(dims), radius)):
            candidate[i] = rng.choice([v for v in domains[i] if v != base[i]])
        if tuple(candidate) not in seen:
            return candidate
    for _ in range(10):
        candidate = [rng.choice(choices) for choices in domains]
        if tuple(candidate) not in seen:
            return candidate
    return [rng.choice(choices) for choices in domains]
"""


def make_variant(source, origin, variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    if origin == "0061":
        start, end = "        # Exploit around archive", "        # Random exploration"
        replacement = """        if state['archive']:
            config = _v10_neighbor(state['archive'], indep, state['seen_targets'], state, rng)
            state['pending'] = ('target', None, config)
            return {'kind': 'target', 'config': config}
"""
    elif origin == "0104":
        start, end = "    # Select parents from first front", "    # Decide whether to pre-screen"
        replacement = """    entries = [(target_cfgs[i], target_vecs[i]) for i in fronts[0]]
    child = _v10_neighbor(entries, independent_set, state['target_cfgs'], state, rng)
    child_tuple = tuple(child)

"""
    else:
        raise ValueError(origin)
    if source.count(start) != 1 or source.count(end) != 1:
        raise ValueError("Unexpected frozen source version")
    left = source.index(start)
    right = source.index(end, left)
    changed = source[:left] + replacement + source[right:] + "\n" + _anchor_options(variant)
    ast.parse(changed)
    return changed


def prepare(root, output):
    policies = output / "policies"
    policies.mkdir(parents=True, exist_ok=True)
    provenance = {}
    for origin, relative_path in SOURCES.items():
        path = root / relative_path
        source = path.read_text()
        for variant in VARIANTS:
            name = f"{origin}-{variant}"
            changed = make_variant(source, origin, variant)
            target = policies / f"{name}.py"
            if target.exists() and target.read_text() != changed:
                raise ValueError(f"Existing policy differs: {target}")
            target.write_text(changed)
            provenance[name] = {
                "source": relative_path,
                "original_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "policy_sha256": hashlib.sha256(changed.encode()).hexdigest(),
            }
    (output / "policy_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance
