"""RF K5 paired calibration study with nested 1%-20% cost snapshots."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / p) for p in ("prievo_plus_framework", "multiobjective_baselines/rf_experiments/src")]
from fixed_algorithm_runner.config import ExperimentConfig
from util.ReadMultiTargetDataset import get_multi_target_data
from oracle import RFOracle
from v9c_b300.final_scoring import begin_deferred_scoring
from .policy import paired_evidence

CONFIG = ROOT / "mfmo-llmevo/results/v9c_b300_fold1_20261210/configs/k5_holdout_b300.json"


def run_case(job):
    ds, seed, output = job[:3]
    source_count = job[3] if len(job) > 3 else 5
    sampling = job[4] if len(job) > 4 else 'random'
    budget_fraction = job[5] if len(job) > 5 else .2
    raw = json.loads(CONFIG.read_text())
    raw['algorithms'] = [dict(name='calibration', kind='generated', path='placeholder.py', allow_auxiliary=True)]
    config = ExperimentConfig.from_dict(raw, project_root=Path(raw["project_root"]))
    case = Path(output) / ds.name / str(seed)
    case.mkdir(parents=True, exist_ok=True)
    result = case / "result.json"
    if result.exists():
        return str(result)
    data = get_multi_target_data(config.resolve_path(ds.dataset_dir), ds.targets, ds.objective,
                                 directions=ds.directions or None, load_auxiliary=True,
                                 excluded_settings=ds.excluded_settings)
    total_budget = 300 * data.mean_complete_cost
    oracle = RFOracle(data, total_budget * budget_fraction, case / "queries.csv", max_queries=10000)
    begin_deferred_scoring(oracle)
    rng = random.Random(seed)
    sources = rng.sample(list(data.auxiliary_settings), min(source_count, len(data.auxiliary_settings)))
    events = []
    seen = set()
    balanced_pools = [[] for _ in data.independent_set]
    attempts = 0
    while not oracle.terminal and len(seen) < 1000 and attempts < 10000:
        attempts += 1
        if sampling == 'balanced':
            values = []
            for pool, domain in zip(balanced_pools, data.independent_set):
                if not pool:
                    pool.extend(domain)
                    rng.shuffle(pool)
                values.append(pool.pop())
            cfg = tuple(values)
        elif sampling == 'maximin':
            pool = [tuple(rng.choice(domain) for domain in data.independent_set)
                    for _ in range(32)]
            unused = [candidate for candidate in pool if candidate not in seen]
            if not unused:
                continue
            cfg = max(unused, key=lambda candidate: min(
                (sum(a != b for a, b in zip(candidate, previous)) for previous in seen),
                default=len(data.independent_set)))
        else:
            cfg = tuple(rng.choice(values) for values in data.independent_set)
        if cfg in seen:
            continue
        seen.add(cfg)
        target = oracle.targets(cfg)
        if target.get("target_vector") is None:
            break
        events.append((oracle.spent, "target", cfg, None, target["target_vector"]))
        for source in sources:
            if oracle.terminal:
                break
            value = oracle.auxiliary(cfg, source)
            if value.get("value") is not None:
                events.append((oracle.spent, "auxiliary", cfg, source, value["value"]))
    snapshots = []
    for percentage in range(1, round(budget_fraction * 100) + 1):
        targets, auxiliary = {}, {s: {} for s in sources}
        for spent, kind, cfg, source, value in events:
            if spent > total_budget * percentage / 100 + 1e-9:
                break
            if kind == "target":
                targets[cfg] = value
            else:
                auxiliary[source][cfg] = value
        evidence = paired_evidence(targets, auxiliary)
        snapshots.append(dict(percentage=percentage, complete_targets=len(targets),
                              auxiliary_queries=sum(len(v) for v in auxiliary.values()),
                              evidence=evidence))
    payload = dict(dataset=ds.name, seed=seed, sources=sources, budget=total_budget,
                   sampling=sampling, budget_fraction=budget_fraction,
                   actual_spent=oracle.spent, snapshots=snapshots)
    tmp = result.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(result)
    return str(result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    p.add_argument("--sources", type=int, default=5)
    p.add_argument('--sampling', choices=['random', 'balanced', 'maximin'], default='random')
    p.add_argument('--budget-fraction', type=float, default=.2)
    args = p.parse_args()
    raw = json.loads(CONFIG.read_text())
    raw['algorithms'] = [dict(name='calibration', kind='generated', path='placeholder.py', allow_auxiliary=True)]
    config = ExperimentConfig.from_dict(raw, project_root=Path(raw["project_root"]))
    if args.sources < 1:
        p.error("--sources must be positive")
    if not 0 < args.budget_fraction <= 1:
        p.error('budget fraction must be in (0, 1]')
    jobs = [(d, s, str(args.output.resolve()), args.sources, args.sampling, args.budget_fraction)
            for d in config.datasets[:args.limit] for s in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for future in as_completed([pool.submit(run_case, job) for job in jobs]):
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
