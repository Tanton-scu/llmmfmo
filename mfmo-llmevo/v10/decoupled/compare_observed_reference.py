"""Compare calibration estimates with independent measured-table summaries."""
import csv
import json
from pathlib import Path
from statistics import mean, median
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "mfmo-llmevo/results"
REF = BASE / "v10_calibration_observed_reference_20261212"


def main():
    by = defaultdict(list)
    for count in (5, 10, 15, 20, 25, 30):
        folder = BASE / ("v10_calibration_k5_20261212" if count == 5 else
                         f"v10_calibration_k5_{count}sources_20261212")
        for path in folder.glob("*/*/result.json"):
            run = json.loads(path.read_text())
            rp = REF / f"{run['dataset']}.json"
            if not rp.exists():
                continue
            ref = {(r["source"], r["objective"]): r for r in json.loads(rp.read_text())["pairs"]
                   if r["spearman"] is not None and r["n_pairs"] >= 3}
            for snapshot in run["snapshots"]:
                est = {(e["source"], e["objective"]): e for e in snapshot["evidence"]}
                common = ref.keys() & est.keys()
                errors = [abs(est[k]["correlation"] - ref[k]["spearman"]) for k in common]
                signs = [(est[k]["correlation"] * ref[k]["spearman"]) > 0 for k in common]
                top_agreements, top_regret = [], []
                for axis in range(5):
                    valid = [k for k in common if k[1] == axis]
                    if not valid:
                        continue
                    chosen = max(valid, key=lambda k: abs(est[k]["correlation"]))
                    best = max(valid, key=lambda k: abs(ref[k]["spearman"]))
                    top_agreements.append(chosen == best)
                    top_regret.append(abs(ref[best]["spearman"]) - abs(ref[chosen]["spearman"]))
                by[count, snapshot["percentage"]].append(dict(
                    dataset=run["dataset"], targets=snapshot["complete_targets"],
                    error=mean(errors) if errors else None,
                    signs=mean(signs) if signs else None,
                    top=mean(top_agreements) if top_agreements else None,
                    regret=mean(top_regret) if top_regret else None))
    rows = []
    for (count, percentage), cases in sorted(by.items()):
        def avg(k):
            vals = [x[k] for x in cases if x[k] is not None]
            return mean(vals) if vals else ""
        rows.append(dict(sources=count, percentage=percentage, runs=len(cases),
                         systems=len({x["dataset"] for x in cases}),
                         median_complete_targets=median(x["targets"] for x in cases),
                         mean_abs_correlation_error=avg("error"), mean_sign_agreement=avg("signs"),
                         top_source_agreement=avg("top"), top_source_regret=avg("regret")))
    if not rows:
        raise RuntimeError("No matched runs and reference")
    output = REF / "comparison.csv"
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(output, len(rows))


if __name__ == "__main__":
    main()
