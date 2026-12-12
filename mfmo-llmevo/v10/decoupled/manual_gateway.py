"""Run hand-designed decoupled policies on the standard paid RF oracle."""
import json
import os
from math import isfinite
from pathlib import Path

from rf_runtime.gateway import HPO as RFHPO
from surrogate_tools.rf_models import key_of, normalize_features, pd
from v9c_b300.final_scoring import begin_deferred_scoring, finish_deferred_scoring
from .manual_runtime import run


def quote(oracle, cfg, setting):
    known = oracle.data.dict_search.get(tuple(cfg))
    if known is not None and setting in oracle.data.target_settings:
        return float(known["costs"][oracle.data.target_settings.index(setting)])
    model = oracle.bank._load(Path(oracle.data.name).name, setting)
    cols = model.metadata["config_columns"]
    x = normalize_features(pd.DataFrame([cfg], columns=cols), cols, model.metadata["numeric_columns"])
    key = key_of(next(x.itertuples(index=False, name=None)))
    if key in model.lookup:
        cost = float(model.lookup[key][1])
    else:
        import numpy as np
        encoded = model.preprocessor.transform(x) if model.preprocessor is not None else np.ones((1, 1), dtype=np.float32)
        cost = float(model.cost.predict(encoded)[0])
    return cost if isfinite(cost) and cost > 0 else None


class HPO(RFHPO):
    def evaluateGreedy(self, module):
        self.last_problem_view = self._public_problem_view()
        original = begin_deferred_scoring(self.rf_oracle)
        event_path = Path(self.last_log_path).with_suffix(".manual.jsonl")
        try:
            with event_path.open("w", buffering=1) as fd:
                self.last_termination_reason = run(
                    self.rf_oracle, self.last_problem_view, self.budget, self.seed,
                    os.environ["V10_MANUAL_MODE"],
                    lambda cfg, setting: quote(self.rf_oracle, cfg, setting),
                    emit=lambda row: fd.write(json.dumps(row, default=str) + "\n"))
        finally:
            finish_deferred_scoring(self.rf_oracle, original)
