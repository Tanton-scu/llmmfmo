"""Adapter to the existing observed-only RF runner."""
import ast
import json
import os
from math import isfinite
from pathlib import Path

from rf_runtime.gateway import HPO as RFHPO
from surrogate_tools.rf_models import key_of, normalize_features, pd
from v9c_b300.final_scoring import begin_deferred_scoring, finish_deferred_scoring

from .runtime import run_policy

HOOKS = {
    "choose_center": ("view", "rng"),
    "choose_auxiliary": ("options", "view", "rng"),
    "choose_promotion": ("ranks", "objective", "view", "rng"),
}
FORBIDDEN = {"evaluate", "evaluate_targets", "evaluate_auxiliary", "propose_action", "run_tuners"}


def check_contract(code):
    from util.CandidateSafety import validate_candidate_safety
    tree = validate_candidate_safety(code)
    signatures = [(n.name, tuple(a.arg for a in n.args.args)) for n in tree.body if isinstance(n, ast.FunctionDef)]
    for name, args in HOOKS.items():
        if [sig for key, sig in signatures if key == name] != [args]:
            raise ValueError(f"Expected {name}{args}")
    if any(isinstance(n, ast.Name) and n.id in FORBIDDEN for n in ast.walk(tree)):
        raise ValueError("Evaluation is owned by the V10 framework")
    return tree


class PricedOracle:
    def __init__(self, oracle):
        self.oracle = oracle

    def targets(self, cfg):
        return self.oracle.targets(cfg)

    def auxiliary(self, cfg, source):
        return self.oracle.auxiliary(cfg, source)

    def quote_auxiliary(self, cfg, source):
        if source not in self.oracle.data.auxiliary_settings:
            raise ValueError("Target settings cannot be priced as auxiliary")
        model = self.oracle.bank._load(Path(self.oracle.data.name).name, source)
        cols = model.metadata["config_columns"]
        x = normalize_features(pd.DataFrame([cfg], columns=cols), cols, model.metadata["numeric_columns"])
        key = key_of(next(x.itertuples(index=False, name=None)))
        if key in model.lookup:
            price = float(model.lookup[key][1])
        else:
            import numpy as np
            enc = model.preprocessor.transform(x) if model.preprocessor is not None else np.ones((1, 1), dtype=np.float32)
            price = float(model.cost.predict(enc)[0])
        return price if isfinite(price) and price > 0 else None


class HPO(RFHPO):
    mode = "ranked"

    def evaluate(self, code):
        if not self.strict_observed_only or not self.restricted_execution:
            raise ValueError("V10 requires restricted observed-only execution")
        check_contract(code)
        return super().evaluate(code)

    def evaluateGreedy(self, module):
        for name in FORBIDDEN:
            module.__dict__.pop(name, None)
        self.last_problem_view = self._public_problem_view()
        end = begin_deferred_scoring(self.rf_oracle)
        event_path = Path(self.last_log_path).with_suffix(".v10.jsonl")
        try:
            with event_path.open("w", buffering=1) as fd:
                self.last_termination_reason = run_policy(
                    module, self.last_problem_view, PricedOracle(self.rf_oracle), self.budget, self.seed,
                    mode=os.environ.get("V10_MODE", self.mode), max_actions=self.maxlives,
                    emit=lambda event: fd.write(json.dumps(event, default=str) + "\n"),
                )
        finally:
            finish_deferred_scoring(self.rf_oracle, end)
