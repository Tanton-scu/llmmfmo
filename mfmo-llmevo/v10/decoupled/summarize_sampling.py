"""Compare sampling policies against measured-setting correlations."""
import csv
import json
from pathlib import Path
from statistics import mean, median
from collections import defaultdict

BASE = Path("mfmo-llmevo/results")
REF = BASE / "v10_calibration_observed_reference_20261212"
MODES = ("random", "balanced", "maximin")


def main():
    runs = {}
    for mode in MODES:
        folder = BASE / f"v10_sampling_{mode}_k5_20261212"
        records = {}
        for path in folder.glob("*/*/result.json"):
            data = json.loads(path.read_text())
            records[(data["dataset"], data["seed"])] = data
        runs[mode] = records
    common = set.intersection(*(set(records) for records in runs.values()))
    summaries = []
    details = []
    for mode in MODES:
        for case in sorted(common):
            data = runs[mode][case]
            if any(runs[m][case]["sources"] != data["sources"] for m in MODES):
                raise ValueError(f"Sources differ for {case}")
            refs = json.loads((REF / (data["dataset"] + ".json")).read_text())["pairs"]
            ref = {(x["source"], x["objective"]): x for x in refs
                   if x["spearman"] is not None and x["n_pairs"] >= 3}
            evidence = {(x["source"], x["objective"]): x for x in data["snapshots"][-1]["evidence"]}
            overlap = ref.keys() & evidence.keys()
            errors = [abs(evidence[k]["correlation"] - ref[k]["spearman"]) for k in overlap]
            signs = [evidence[k]["correlation"] * ref[k]["spearman"] > 0 for k in overlap]
            best_matches = []
            regret = []
            for objective in range(5):
                keys = [k for k in overlap if k[1] == objective]
                if not keys:
                    continue
                chosen = max(keys, key=lambda k: abs(evidence[k]["correlation"]))
                best = max(keys, key=lambda k: abs(ref[k]["spearman"]))
                best_matches.append(chosen == best)
                regret.append(abs(ref[best]["spearman"]) - abs(ref[chosen]["spearman"]))
            details.append(dict(mode=mode, dataset=case[0], seed=case[1],
                                complete_targets=data["snapshots"][-1]["complete_targets"],
                                aux_queries=data["snapshots"][-1]["auxiliary_queries"],
                                spent_fraction=data["actual_spent"] / data["budget"],
                                pairs=len(overlap),
                                mean_error=mean(errors) if errors else None,
                                sign_agreement=mean(signs) if signs else None,
                                top_match=mean(best_matches) if best_matches else None,
                                regret=mean(regret) if regret else None))
        rows = [r for r in details if r["mode"] == mode]
        if rows:
            summary = dict(mode=mode, runs=len(rows), systems=len({r["dataset"] for r in rows}),
                           median_targets=median(r["complete_targets"] for r in rows),
                           median_aux=median(r["aux_queries"] for r in rows))
            for field in ("mean_error", "sign_agreement", "top_match", "regret"):
                values = [r[field] for r in rows if r[field] is not None]
                summary[field] = mean(values) if values else None
            summaries.append(summary)
    out = BASE / "v10_sampling_comparison_k5_20261212"
    out.mkdir(exist_ok=True)
    for name, rows in (("summary.csv", summaries), ("per_run.csv", details)):
        if rows:
            with (out / name).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
