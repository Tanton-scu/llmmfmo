"""One-component ablations of 0104 under its original action interface."""
import ast
import hashlib
import json

from .anchor_variants import SOURCES, make_variant

CALIBRATION = "0104-pair-two-sources"
SUITE = (
    "0104-original",
    "0104-rotate-parents",
    "0104-adapt-radius",
    "0104-relax-promotion",
    "0104-cost-source",
    "0104-previous-rotating",
)


def rotate_parents(front, vectors, distances, target_calls):
    """Prioritize a rotating objective while still drawing two crossover parents."""
    axis = (target_calls // 4) % len(vectors[front[0]])
    crowd_order = sorted(range(len(front)), key=lambda i: -distances[i])
    objective_order = sorted(crowd_order, key=lambda i: vectors[front[i]][axis])
    n = max(2, len(front) // 2)
    return [front[i] for i in objective_order[:n]]


def adapt_radius(child, independent_set, state, target_vectors, rng):
    """Widen mutation after target calls stop improving any objective extreme."""
    best = tuple(min(v[i] for v in target_vectors) for i in range(len(target_vectors[0])))
    calls = state["target_calls"]
    if state.get("ablation_best") != best:
        state["ablation_best"] = best
        state["ablation_last_improvement"] = calls
    elapsed = calls - state["ablation_last_improvement"]
    width = 1 + int(elapsed >= 8) + int(elapsed >= 24)
    if child:
        # Preserve the reference's one-dimension mutation before stagnation.
        for i in rng.sample(range(len(child)), min(width, len(child))):
            choices = independent_set[i]
            if len(choices) > 1:
                child[i] = rng.choice(choices)


def cost_source(sources, correlations, prices, target_cost):
    """Use the original eligibility thresholds, ranking eligible sources by value per cost."""
    eligible = []
    for source in sources:
        rho = correlations.get(source)
        price = prices.get(source, float("inf"))
        if rho is not None and rho > 0.3 and 0 < price < target_cost * 0.5:
            eligible.append((rho / price, source, rho))
    if not eligible:
        return None, -2.0
    _, source, rho = max(eligible)
    return source, rho


def replace_once(code, before, after):
    if code.count(before) != 1:
        raise ValueError(f"Reference source changed at {before.splitlines()[0]!r}")
    return code.replace(before, after, 1)


def _helper(name):
    # Export the exact trusted helper into the standalone generated policy.
    code = globals()[name]
    import inspect
    return "\n\n" + inspect.getsource(code)


def make_case(source, name):
    if name == "0104-original":
        return source
    if name == "0104-previous-rotating":
        return make_variant(source, "0104", "rotating")
    if name == "0104-rotate-parents":
        source = replace_once(
            source,
            """        order = list(range(len(first_front)))
        order.sort(key=lambda i: -cd[i])
        n_parents = max(2, len(first_front) // 2)
        parent_indices = [first_front[i] for i in order[:n_parents]]
        parents = parent_indices""",
            """        parents = rotate_parents(first_front, target_vecs, cd, state['target_calls'])""",
        ) + _helper("rotate_parents")
    elif name == "0104-adapt-radius":
        source = replace_once(
            source,
            """    if len(child) > 0:
        m_idx = rng.randint(0, len(child) - 1)
        choices = independent_set[m_idx]
        if len(choices) > 1:
            child[m_idx] = rng.choice(choices)""",
            """    adapt_radius(child, independent_set, state, target_vecs, rng)""",
        ) + _helper("adapt_radius")
    elif name == "0104-relax-promotion":
        source = replace_once(source, "int(0.25 * (len(sorted_vals) - 1))",
                              "int(0.40 * (len(sorted_vals) - 1))")
        source = replace_once(source, "amin + 0.25 * (amax - amin)", "amin + 0.40 * (amax - amin)")
        source = source.replace("25th percentile", "40th percentile")
    elif name == CALIBRATION:
        start = "            # Pick the cheapest auxiliary setting"
        end = "            state['last_request'] = {'kind': 'auxiliary', 'config': cfg, 'setting': s}"
        left = source.index(start)
        right = source.index(end, left)
        reference = source[left:right]
        source = source[:left] + """            if len(auxiliary_settings) >= 2:
                if 'ablation_calib_sources' not in state:
                    state['ablation_calib_sources'] = rng.sample(list(auxiliary_settings), 2)
                step = state['calib_aux_done']
                s = state['ablation_calib_sources'][step // 4]
                cfg = state['calib_configs'][step % 4]
            else:
""" + "".join("    " + line if line.strip() else line for line in reference.splitlines(keepends=True)) + source[right:]
    elif name == "0104-cost-source":
        source = replace_once(
            source,
            """        for s in auxiliary_settings:
            c = state.get('aux_corr', {}).get(s)
            if c is not None and c > best_corr:
                best_corr = c
                best_s = s""",
            """        best_s, best_corr = cost_source(auxiliary_settings, state.get('aux_corr', {}),
                                        state.get('aux_min_cost', {}), state.get('last_target_cost') or 1.0)""",
        ) + _helper("cost_source")
    else:
        raise ValueError(name)
    ast.parse(source)
    return source


def prepare_suite(root, output, calibration_only=False):
    source_path = root / SOURCES["0104"]
    source = source_path.read_text()
    folder = output / "policies"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name in ((CALIBRATION,) if calibration_only else SUITE):
        policy = make_case(source, name)
        path = folder / f"{name}.py"
        if path.exists() and path.read_text() != policy:
            raise ValueError(f"Existing policy differs: {path}")
        path.write_text(policy)
        manifest[name] = {
            "source": SOURCES["0104"],
            "original_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "policy_sha256": hashlib.sha256(policy.encode()).hexdigest(),
        }
    (output / "policy_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
