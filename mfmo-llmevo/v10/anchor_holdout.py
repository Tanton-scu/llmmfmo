"""Run four frozen-policy ablations with the original RF protocols."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
import fcntl
import importlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

from .anchor_variants import prepare
from .components_0104 import prepare_suite
from .warmstart_0061 import prepare as prepare_warmstart

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "mfmo-llmevo/results"
PROTOCOLS = {
    "0061": (BASE / "v9c_b300_fold1_20261210/configs/k5_holdout_b300.json", "v9c_b300.gateway"),
    "0104": (BASE / "b_legacy_holdout_audit_20261203/configs/k3.json", "v7_semo_aux_policy_init.gateway"),
}
sys.path[:0] = [str(ROOT / p) for p in (
    "mfmo-llmevo/v4_rf", "prievo_plus_framework", "multiobjective_baselines/rf_experiments/src",
)]


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def available_gib():
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable:")) / 1024**2


def evaluate(job):
    config, dataset, seed, receipt, gateway = job
    if gateway == "v10.decoupled.manual_gateway":
        os.environ["V10_MANUAL_MODE"] = config.algorithms[0].name.removeprefix("0061-manual-")
    import fixed_algorithm_runner.runner as runner
    runner.HPO = importlib.import_module(gateway).HPO
    folder = receipt.parent.parent.parent
    local = replace(config, datasets=(dataset,), seeds=(seed,),
                    output_dir=str(folder / "case_roots" / dataset.name / str(seed)))
    evaluator = runner.ExperimentRunner(local)
    return evaluator.evaluate_one(local.algorithms[0], dataset, evaluator._select_targets(dataset), seed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--min-available-gib", type=float, default=150)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--suite", choices=["anchors", "0104-k5", "0104-k5-calibration", "0061-warmstart", "0061-decoupled"], default="anchors")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    from fixed_algorithm_runner.config import AlgorithmConfig, ExperimentConfig
    from v9c_b300.evaluation import protect
    os.environ["V8_VARIANT"] = "c"
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.suite == "0061-decoupled":
            policies = out / "policies"
            policies.mkdir(exist_ok=True)
            manifest = {}
            for mode in ("target", "mixed5", "mixed15"):
                name = f"0061-manual-{mode}"
                (policies / f"{name}.py").write_text("def run_tuners(file, budget, seed, maxlives):\n    return None\n")
                manifest[name] = {"mode": mode, "gateway": "v10.decoupled.manual_gateway"}
            save(out / "policy_manifest.json", manifest)
        else:
            manifest = (prepare_warmstart(ROOT, out) if args.suite == "0061-warmstart" else prepare(ROOT, out) if args.suite == "anchors"
                        else prepare_suite(ROOT, out, calibration_only=args.suite == "0104-k5-calibration"))
        jobs = []
        for name in manifest:
            protocol, gateway = PROTOCOLS[name.split("-")[0]]
            if args.suite == "0061-decoupled":
                gateway = "v10.decoupled.manual_gateway"
            if args.suite != "anchors":
                protocol = PROTOCOLS["0061"][0]
            group = out / name
            algo = AlgorithmConfig(name=name, kind="generated", path=str(out / "policies" / f"{name}.py"),
                                   allow_auxiliary=True)
            raw = json.loads(protocol.read_text())
            raw["algorithms"] = [dict(name=algo.name, kind=algo.kind, path=algo.path, allow_auxiliary=True)]
            config = ExperimentConfig.from_dict(raw, project_root=Path(raw["project_root"]))
            if not config.strict_observed_only or config.equivalent_evals != 300:
                raise ValueError(f"Unexpected holdout protocol: {protocol}")
            jobs.extend((config, d, z, group / "receipts" / d.name / f"{z}.json", gateway)
                        for d in config.datasets for z in config.seeds)
        def write_status(running=(), *, controller_active=True):
            states = {}
            running_paths = set(running)
            for _, _, _, path, _ in jobs:
                counts = states.setdefault(path.parents[2].name, dict(completed=0, running=0, failed=0, queued=0))
                if path.is_file():
                    state = "completed" if json.loads(path.read_text()).get("status") == "completed" else "failed"
                else:
                    state = "running" if path in running_paths else "queued"
                counts[state] += 1
            save(out / "status.json", dict(pid=os.getpid() if controller_active else None,
                                           updated=time.time(), groups=states))
        write_status(controller_active=not args.plan_only)
        if args.plan_only:
            return
        todo = [j for j in jobs if not j[3].is_file()]
        # Interleave four policy variants so each has an early snapshot.
        # Cycle through systems and variants before allocating more repetitions.
        todo.sort(key=lambda job: (job[2], job[1].name.split("-holdout-")[0], job[3].parents[2].name))
        active = {}
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=protect, initargs=(os.getpid(),)) as pool:
            while todo or active:
                paused = (out / "PAUSE_DISPATCH").exists()
                while todo and len(active) < args.workers and not paused and available_gib() >= args.min_available_gib:
                    job = todo.pop(0)
                    path = job[3]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    active[pool.submit(evaluate, job)] = path
                write_status(active.values())
                if not active:
                    if paused:
                        break
                    time.sleep(10)
                    continue
                for future in wait(active, timeout=5, return_when=FIRST_COMPLETED)[0]:
                    path = active.pop(future)
                    try:
                        row = future.result()
                    except Exception as exc:
                        row = dict(status="failed", error=f"{type(exc).__name__}: {exc}")
                    save(path, row)
        write_status(controller_active=False)


if __name__ == "__main__":
    main()
