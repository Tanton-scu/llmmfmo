"""Summarize nested calibration snapshots against each run's 20% snapshot."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def key(entry):
    return entry["source"], entry["objective"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    groups = defaultdict(list)
    files = sorted(args.directory.glob("*/*/result.json"))
    for path in files:
        run = json.loads(path.read_text())
        ref = {key(e): e for e in run["snapshots"][-1]["evidence"]}
        for snapshot in run["snapshots"]:
            evidence = {key(e): e for e in snapshot["evidence"]}
            common = ref.keys() & evidence.keys()
            differences = [abs(evidence[k]["correlation"] - ref[k]["correlation"]) for k in common]
            signs = [(evidence[k]["correlation"] * ref[k]["correlation"]) > 0 for k in common]
            objectives = {entry['objective'] for entry in ref.values()}
            selected = []
            best_correlations = []
            for axis in objectives:
                observed = [e for e in evidence.values() if e['objective'] == axis]
                reference = [e for e in ref.values() if e['objective'] == axis]
                if observed and reference:
                    current = max(observed, key=lambda e: abs(e['correlation']))
                    best = max(reference, key=lambda e: abs(e['correlation']))
                    selected.append(current['source'] == best['source'])
                    best_correlations.append(abs(current['correlation']))
            groups[snapshot["percentage"]].append(dict(
                dataset=run["dataset"], seed=run["seed"],
                targets=snapshot["complete_targets"],
                auxiliary=snapshot["auxiliary_queries"],
                available=len(evidence),
                delta=mean(differences) if differences else None,
                sign=mean(signs) if signs else None,
                top_agreement=mean(selected) if selected else None,
                best_correlation=mean(best_correlations) if best_correlations else None))
    rows = []
    for pct, cases in sorted(groups.items()):
        delta = [x["delta"] for x in cases if x["delta"] is not None]
        signs = [x["sign"] for x in cases if x["sign"] is not None]
        top = [x['top_agreement'] for x in cases if x['top_agreement'] is not None]
        best = [x['best_correlation'] for x in cases if x['best_correlation'] is not None]
        rows.append(dict(percentage=pct, runs=len(cases),
                         systems=len({x["dataset"] for x in cases}),
                         median_complete_targets=median(x["targets"] for x in cases),
                         median_auxiliary_queries=median(x["auxiliary"] for x in cases),
                         median_available_pairs=median(x["available"] for x in cases),
                         mean_abs_correlation_difference=mean(delta) if delta else "",
                         mean_sign_agreement=mean(signs) if signs else "",
                         mean_top_source_agreement=mean(top) if top else "",
                         mean_best_abs_correlation=mean(best) if best else "",
                         runs_with_evidence=len(delta)))
    output = args.directory / "summary.csv"
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["percentage"])
        writer.writeheader()
        writer.writerows(rows)
    print(output, "runs", len(files))


if __name__ == "__main__":
    main()
