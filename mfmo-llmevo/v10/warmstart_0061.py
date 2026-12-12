"""Build 0061 warm-start experiments with a paid, common query protocol."""
import ast
import hashlib
import json
from pathlib import Path

SOURCE = "mfmo-llmevo/results/v9c_b300_fold1_20261210/v9c-b300-fold1-k5-r2/search/frozen_algorithm.py"
MODES = ("original", "random", "ranked")

WRAPPER = '''
def propose_action(task, state, observation, rng):
    warm = state.setdefault("_warm", {"phase": "targets", "last": None, "targets": [],
                                     "sources": None, "pairs": {}, "screen": [],
                                     "queue": [], "promote": []})
    if warm["phase"] == "done":
        return _original_action(task, state, observation, rng)
    last = warm["last"]
    if last and observation and observation.get("status") in ("evaluated", "target_complete", "cached"):
        value = observation.get("value")
        if value is not None:
            kind, setting, cfg = last
            if kind == "target":
                warm["targets"].append((tuple(cfg), tuple(value)))
            elif warm["phase"] == "pairs":
                warm["pairs"].setdefault(setting, []).append((tuple(cfg), value))
            elif warm["phase"] == "screen":
                warm["screen"].append((tuple(cfg), setting, value))
    warm["last"] = None

    if warm["phase"] == "targets":
        if len(warm["targets"]) < 8:
            cfg = sample_config(task["independent_set"], rng)
            warm["last"] = ("target", None, cfg)
            return {"kind": "target", "config": cfg}
        sources = list(task.get("auxiliary_settings", ()))
        warm["sources"] = rng.sample(sources, min(3, len(sources)))
        warm["queue"] = [(s, cfg) for s in warm["sources"] for cfg, _ in warm["targets"]]
        warm["phase"] = "pairs"

    if warm["phase"] == "pairs":
        if warm["queue"]:
            s, cfg = warm["queue"].pop(0)
            warm["last"] = ("auxiliary", s, cfg)
            return {"kind": "auxiliary", "setting": s, "config": cfg}
        candidates = []
        target_map = dict(warm["targets"])
        for s, pairs in warm["pairs"].items():
            for axis in range(len(warm["targets"][0][1])):
                rho = spearman_correlation([v for _, v in pairs],
                                           [target_map[cfg][axis] for cfg, _ in pairs])
                if rho is not None and abs(rho) >= 0.4:
                    candidates.append((abs(rho), s, rho))
        if candidates:
            _, source, rho = max(candidates)
            warm["source"] = source
            warm["sign"] = 1 if rho > 0 else -1
            warm["queue"] = [sample_config(task["independent_set"], rng) for _ in range(24)]
        warm["phase"] = "screen"

    if warm["phase"] == "screen":
        if warm["queue"]:
            cfg = warm["queue"].pop(0)
            s = warm["source"]
            warm["last"] = ("auxiliary", s, cfg)
            return {"kind": "auxiliary", "setting": s, "config": cfg}
        screen = list(warm["screen"])
        if MODE == "random":
            rng.shuffle(screen)
        else:
            screen.sort(key=lambda item: warm.get("sign", 1) * item[2])
        warm["promote"] = [cfg for cfg, _, _ in screen[:4]]
        warm["phase"] = "promote"

    if warm["phase"] == "promote":
        if warm["promote"]:
            cfg = warm["promote"].pop(0)
            warm["last"] = ("target", None, cfg)
            return {"kind": "target", "config": cfg}
        # Seed the exact original target archive update with paid target observations.
        _original_action(task, state, None, rng)
        state["target_obs"] = []
        state["archive"] = []
        state["seen_targets"] = set()
        for cfg, vec in warm["targets"]:
            state["target_obs"].append((cfg, vec, 0.0))
            state["seen_targets"].add(cfg)
            state["archive"] = [(c, v) for c, v in state["archive"] if not dominates(vec, v)]
            state["archive"].append((cfg, vec))
        state["n_targets"] = len(warm["targets"])
        state["fallback"] = True
        state["aux_abandoned"] = True
        state["pending"] = None
        warm["phase"] = "done"
        return _original_action(task, state, None, rng)
'''


def prepare(root, output):
    source = (root / SOURCE).read_text()
    renamed = source.replace("def propose_action(", "def _original_action(", 1)
    out = output / "policies"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for mode in MODES:
        code = source if mode == "original" else renamed + "\nMODE = " + repr(mode) + "\n" + WRAPPER
        ast.parse(code)
        path = out / f"0061-warm-{mode}.py"
        if path.exists() and path.read_text() != code:
            raise ValueError("Existing policy differs")
        path.write_text(code)
        manifest[path.stem] = {"original_sha256": hashlib.sha256(source.encode()).hexdigest(),
                               "sha256": hashlib.sha256(code.encode()).hexdigest()}
    (output / "policy_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
