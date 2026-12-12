"""Combine per-source calibration summaries for the sensitivity grid."""
import csv
from pathlib import Path
from subprocess import run
import sys

base = Path("mfmo-llmevo/results")
directories = {5: base / "v10_calibration_k5_20261212"}
directories.update({n: base / f"v10_calibration_k5_{n}sources_20261212"
                    for n in (10, 15, 20, 25, 30)})
rows = []
for source_count, directory in directories.items():
    run([sys.executable, "-m", "v10.decoupled.summarize_calibration", str(directory)], check=True)
    with (directory / "summary.csv").open() as handle:
        for row in csv.DictReader(handle):
            rows.append({"requested_sources": source_count, **row})
output = base / "v10_calibration_sensitivity_20261212.csv"
with output.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(output)
