"""Compare anchor variants with original and STAGE on common completed RF seeds."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "prievo_plus_framework"))
from util.PooledHypervolume import front_from_log, pooled_hv
from .components_0104 import CALIBRATION, SUITE

METHODS = {
    "k5": ("V9C r2", "0061-balanced", "0061-rotating"),
    "k3": ("V7B-policy-F1-R1", "0104-balanced", "0104-rotating"),
}


def compare(root, index, suite="anchors", calibration=None):
    if calibration is not None and suite != "0104-k5":
        raise ValueError("The extra calibration results require the 0104 K5 suite")
    variants = SUITE + (CALIBRATION,) if calibration is not None else SUITE
    methods_by_task = ({"k5": variants} if suite == "0104-k5" else
                       {"k5": ("V9C r2", "0061-manual-target", "0061-manual-mixed5", "0061-manual-mixed15")}
                       if suite == "0061-decoupled" else METHODS)
    stage_only = suite == "0104-k5"
    logs = defaultdict(dict)
    with index.open() as fh:
        for row in csv.DictReader(fh):
            k, method, system, seed = (row[x] for x in ("K", "method", "system", "seed"))
            if k in methods_by_task and (method == "STAGE" or not stage_only and method == methods_by_task[k][0]):
                logs[k, system][method, int(seed)] = (Path(row["path"]), row["format"])
    for k, methods in methods_by_task.items():
        for variant in (methods if stage_only else methods[1:]):
            source_dir = calibration if variant == CALIBRATION else root
            for path in (source_dir / variant / "receipts").glob("*/*.json"):
                row = json.loads(path.read_text())
                if row.get("status") == "completed":
                    logs[k, row["dataset"].split("-holdout-")[0]][variant, int(row["seed"])] = (Path(row["log_path"]), "csv")
    return {task: {
        "with_stage": matched(task, variants + ("STAGE",), logs),
        "original_and_variants": matched(task, variants, logs),
    } for task, variants in methods_by_task.items()}


def matched(task, methods, logs):
    lines = []
    directions = ["min"] * int(task[1:])
    for (k, system), rows in sorted(logs.items()):
        if k != task:
            continue
        common = set.intersection(*[{z for m, z in rows if m == method} for method in methods])
        if not common:
            continue
        order = [(m, z) for m in methods for z in sorted(common)]
        fronts = []
        for m, z in order:
            path, mode = rows[m, z]
            if mode == "jsonl":
                with path.open() as f:
                    fronts.append([json.loads(line)["raw_vector"] for line in f if line.strip()])
            else:
                fronts.append(front_from_log(path, directions))
        hv, _ = pooled_hv(fronts, directions)
        result = defaultdict(list)
        for (method, _), value in zip(order, hv):
            result[method].append(float(value))
        lines.append(dict(system=system, seeds=sorted(common),
                          hv={method: mean(v) for method, v in result.items()}))
    return dict(methods=methods, systems=lines, common_runs=sum(len(x["seeds"]) for x in lines),
                mean_hv={m: mean(x["hv"][m] for x in lines) for m in methods} if lines else {})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--suite", choices=["anchors", "0104-k5", "0061-decoupled"], default="anchors")
    p.add_argument("--calibration-output", type=Path)
    a = p.parse_args()
    result = compare(a.output, a.index, a.suite, a.calibration_output)
    path = a.output / ("paired_comparison_with_calibration.json" if a.calibration_output else "paired_comparison.json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)
    for k, panels in result.items():
        for panel, data in panels.items():
            print(k, panel, len(data["systems"]), data["common_runs"],
                  {m: round(v, 4) for m, v in data["mean_hv"].items()})


if __name__ == "__main__":
    main()
