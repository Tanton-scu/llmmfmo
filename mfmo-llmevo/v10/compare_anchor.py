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

METHODS = {
    "k5": ("V9C r2", "0061-balanced", "0061-rotating"),
    "k3": ("V7B-policy-F1-R1", "0104-balanced", "0104-rotating"),
}


def compare(root, index):
    logs = defaultdict(dict)
    with index.open() as fh:
        for row in csv.DictReader(fh):
            k, method, system, seed = (row[x] for x in ("K", "method", "system", "seed"))
            if k in METHODS and method in ("STAGE", METHODS[k][0]):
                logs[k, system][method, int(seed)] = (Path(row["path"]), row["format"])
    for k, (_, *variants) in METHODS.items():
        for variant in variants:
            for path in (root / variant / "receipts").glob("*/*.json"):
                row = json.loads(path.read_text())
                if row.get("status") == "completed":
                    logs[k, row["dataset"].split("-holdout-")[0]][variant, int(row["seed"])] = (Path(row["log_path"]), "csv")
    report = {}
    for k, variants in METHODS.items():
        methods = variants + ("STAGE",)
        lines = []
        for case, rows in sorted(logs.items()):
            task, system = case
            if task != k:
                continue
            common = set.intersection(*[{z for m, z in rows if m == method} for method in methods])
            if not common:
                continue
            directions = ["min"] * int(k[1:])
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
        report[k] = dict(methods=methods, systems=lines, common_runs=sum(len(x["seeds"]) for x in lines),
                         mean_hv={m: mean(x["hv"][m] for x in lines) for m in methods} if lines else {})
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    a = p.parse_args()
    result = compare(a.output, a.index)
    path = a.output / "paired_comparison.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)
    for k, data in result.items():
        print(k, len(data["systems"]), data["common_runs"],
              {m: round(v, 4) for m, v in data["mean_hv"].items()})


if __name__ == "__main__":
    main()
