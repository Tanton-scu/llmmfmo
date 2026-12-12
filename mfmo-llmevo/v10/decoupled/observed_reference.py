"""Offline measured-table reference; never expose results to the optimizer."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .calibration_study import CONFIG, ROOT
sys.path.insert(0, str(ROOT / "prievo_plus_framework"))
from fixed_algorithm_runner.config import ExperimentConfig
from util.ReadMultiTargetDataset import _read_setting

BASE = ROOT / "mfmo-llmevo/results"
OUTPUT = BASE / "v10_calibration_observed_reference_20261212"


def make_reference(dataset):
    raw = json.loads(CONFIG.read_text())
    raw["algorithms"] = [dict(name="calibration", kind="generated", path="placeholder.py", allow_auxiliary=True)]
    config = ExperimentConfig.from_dict(raw, project_root=Path(raw["project_root"]))
    directory = config.resolve_path(dataset.dataset_dir)
    name = dataset.name
    sources = set()
    for count in (5, 10, 15, 20, 25, 30):
        folder = BASE / ("v10_calibration_k5_20261212" if count == 5 else
                         f"v10_calibration_k5_{count}sources_20261212")
        for p in (folder / name).glob("*/result.json"):
            sources.update(json.loads(p.read_text())["sources"])
    targets = [_read_setting(directory / f"{s}.csv", dataset.objective, with_config=True)
               for s in dataset.targets]
    result = []
    for source in sorted(sources):
        aux = _read_setting(directory / f"{source}.csv", dataset.objective, with_config=True)
        cfg_columns = [c for c in aux.columns if c.startswith("cfg-")]
        for axis, target in enumerate(targets):
            if cfg_columns != [c for c in target.columns if c.startswith("cfg-")]:
                raise ValueError(f"configuration schema mismatch: {name}/{source}")
            common = target.index.intersection(aux.index)
            left, right = target.loc[common], aux.loc[common]
            matches = (left[cfg_columns].astype(str).to_numpy() ==
                       right[cfg_columns].astype(str).to_numpy()).all(axis=1)
            a = target[cfg_columns + [dataset.objective]].copy()
            b = aux[cfg_columns + [dataset.objective]].copy()
            for column in cfg_columns:
                a[column] = a[column].astype(str)
                b[column] = b[column].astype(str)
            a = a.drop_duplicates(cfg_columns)
            b = b.drop_duplicates(cfg_columns)
            paired = pd.merge(a, b, on=cfg_columns, suffixes=('_target', '_aux'))
            x = paired[dataset.objective + '_target'].to_numpy(float)
            y = paired[dataset.objective + '_aux'].to_numpy(float)
            corr = float(spearmanr(x, y).statistic) if len(x) >= 3 else float("nan")
            result.append(dict(source=source, objective=axis, target=dataset.targets[axis],
                               id_overlap=len(common), config_mismatch=int((~matches).sum()),
                               n_pairs=len(x), spearman=corr if np.isfinite(corr) else None))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"{name}.json"
    path.write_text(json.dumps(dict(dataset=name, pairs=result), indent=2, ensure_ascii=False) + "\n")
    return name, len(sources), len(result), min((r["n_pairs"] for r in result), default=0)


def main():
    raw = json.loads(CONFIG.read_text())
    raw["algorithms"] = [dict(name="calibration", kind="generated", path="placeholder.py", allow_auxiliary=True)]
    config = ExperimentConfig.from_dict(raw, project_root=Path(raw["project_root"]))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(make_reference, d) for d in config.datasets]):
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
