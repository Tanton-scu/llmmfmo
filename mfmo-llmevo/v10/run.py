"""Run a V10 component search or evaluate an existing component file."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import re
import subprocess
import sys

from .anchor_holdout import evaluate, save
from .prompt import INITIAL, SYSTEM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "llm_multiobjective_baselines/adapter"))


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime", required=True, type=Path, help="Existing strict B300 RF protocol JSON")
    p.add_argument("--output", required=True, type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--llm-config", type=Path)
    source.add_argument("--policy", type=Path)
    p.add_argument("--workers", default=3, type=int)
    p.add_argument("--candidate-limit", default=100, type=int)
    p.add_argument("--seed", default=101, type=int)
    p.add_argument("--mode", choices=["ranked", "blinded", "target_only"], default="ranked")
    p.add_argument("--pilot-timeout", default=18000, type=float)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def raw_code(response):
    match = re.search(r"```(?:python)?\s*(.*?)```", response, re.I | re.S)
    return (match.group(1) if match else response).strip() + "\n"


def make_client(config):
    from llm_algorithm_evolution.llm import ExistingAPIClient
    cfg = json.loads(config.read_text())
    extra = dict((cfg.get("llm_extra_body") or [{}])[0])
    extra["_request_timeout_seconds"] = 18000
    return ExistingAPIClient(cfg["llm_api_endpoint"][0], cfg["llm_api_key"][0], cfg["llm_model"][0],
                             extra_body=extra,
                             provider=cfg.get("llm_provider", "generic"), cache_mode="off")


def pilot(policy_path, timeout):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(x for x in sys.path if x))
    try:
        result = subprocess.run([sys.executable, "-m", "v10.pilot", str(policy_path)],
                                capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return "Synthetic component pilot timed out"
    return None if result.returncode == 0 else (result.stderr or result.stdout)[-1600:]


def candidate_prompt(generation, elite, seed):
    if generation < 10 or not elite:
        return INITIAL[(generation // 2) % len(INITIAL)]
    rng = random.Random(seed + generation)
    parents = [elite[0]] if generation % 2 or len(elite) < 2 else rng.sample(elite[:5], 2)
    context = [{"code": Path(r["policy"]).read_text(), "fitness": r["fitness"],
                "per_task_hv": list(r["per_system"].values())} for r in parents]
    operator = ("Combine the parent decisions." if len(parents) == 2 else
                "Revise a decision so that it improves the parent policy.")
    focus = ("Focus on a different auxiliary source or shortlist selection rule."
             if generation % 4 < 2 else "Focus on choosing centers or adapting the perturbation radius.")
    return f"{operator} {focus}\n" + json.dumps(context)


def score(records, config):
    from util.PooledHypervolume import score_groups
    eligible = {r["id"]: r["rows"] for r in records
                if r.get("state") == "evaluated" and r["rows"] and
                all(x.get("status") == "completed" for x in r["rows"])}
    if not eligible:
        return []
    directions = {d.name: d.directions or ("min",)*len(d.targets) for d in config.datasets}
    scores, _ = score_groups(eligible, directions, aggregation="mean")
    ranked = []
    for r in records:
        if r["id"] in scores:
            r["fitness"] = scores[r["id"]]["fitness"]
            r["per_system"] = scores[r["id"]]["per_dataset_mean_hv"]
            ranked.append(r)
    return sorted(ranked, key=lambda r: (-r["fitness"], r["id"]))[:10]


def evaluate_candidate(pool, config, record, output):
    from fixed_algorithm_runner.config import AlgorithmConfig
    algorithm = AlgorithmConfig(name=record["id"], kind="generated", path=record["policy"], allow_auxiliary=True)
    config = replace(config, algorithms=(algorithm,))
    results = {}
    pending = {}
    for dataset in config.datasets:
        for seed in config.seeds:
            receipt = output / record["id"] / "receipts" / dataset.name / f"{seed}.json"
            receipt.parent.mkdir(parents=True, exist_ok=True)
            if receipt.exists():
                results[dataset.name, seed] = json.loads(receipt.read_text())
            else:
                job = (config, dataset, seed, receipt, "v10.gateway")
                pending[pool.submit(evaluate, job)] = (dataset.name, seed, receipt)
    for future in as_completed(pending):
        dataset, seed, receipt = pending[future]
        try:
            row = future.result()
        except Exception as exc:
            row = dict(status="failed", dataset=dataset, seed=seed, error=f"{type(exc).__name__}: {exc}")
        save(receipt, row)
        results[dataset, seed] = row
    return [results[key] for key in sorted(results)]


def main():
    a = arguments()
    if a.workers < 1 or not 1 <= a.candidate_limit <= 1000:
        raise ValueError("Expected positive workers and a candidate limit of 1..1000")
    from fixed_algorithm_runner.config import ExperimentConfig
    from v9c_b300.evaluation import protect
    from v9c_b300.llm_slots import model_slot
    raw = json.loads(a.runtime.read_text())
    if a.llm_config:
        raw["candidate_timeout_seconds"] = 18000
    reference = a.policy.resolve() if a.policy else Path(__file__).with_name("default_components.py")
    raw["algorithms"] = [dict(name="v10-components", kind="generated", path=str(reference), allow_auxiliary=True)]
    cfg = ExperimentConfig.from_dict(raw, project_root=Path(raw["project_root"]))
    if not cfg.strict_observed_only or cfg.equivalent_evals != 300 or cfg.budget is not None:
        raise ValueError("V10 uses the strict RF B300 protocol")
    if a.llm_config and (len(cfg.datasets) != 3 or len(cfg.seeds) != 1):
        raise ValueError("V10 evolution requires three training systems and one seed")
    os.environ["V10_MODE"] = a.mode
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=True)
    os.environ["LLM_TOKEN_USAGE_LOG"] = str(a.output / "token_usage.jsonl")
    os.environ["LLM_RUN_NAME"] = a.output.name
    os.environ.setdefault("V8_LLM_SLOT_DIR", str(ROOT / "mfmo-llmevo/results/v8_fold1_20261204/llm_slots"))
    # A shared lock marks active V10 evolution for lower-priority campaigns.
    priority_handle = None
    if a.llm_config:
        priority_path = ROOT / "mfmo-llmevo/results/v10_evolution_priority.lock"
        priority_path.parent.mkdir(parents=True, exist_ok=True)
        priority_handle = priority_path.open("a")
        fcntl.flock(priority_handle, fcntl.LOCK_SH)
    identity = dict(
        mode=a.mode, seed=a.seed, pilot_timeout=a.pilot_timeout,
        hashes={name: hashlib.sha256(path.read_bytes()).hexdigest()
                for name, path in (("runtime", a.runtime), ("source", a.llm_config or reference),
                                   *((name, Path(__file__).with_name(name))
                                     for name in ("runtime.py", "prompt.py", "gateway.py", "run.py", "pilot.py")))},
    )
    journal = a.output / "checkpoint.json"
    with (a.output / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if journal.exists() != a.resume:
            raise ValueError("Use --resume exactly when a checkpoint exists")
        state = json.loads(journal.read_text()) if a.resume else dict(identity=identity, records=[])
        if state["identity"] != identity:
            raise ValueError("Resume configuration or framework differs")
        records = state["records"]
        client = make_client(a.llm_config) if a.llm_config else None
        limit = a.candidate_limit if client else 1
        if sum(r["state"] in ("running", "evaluated") for r in records) > limit:
            raise ValueError("Cannot reduce the limit below the number of admitted candidates")
        save(journal, state)
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=protect, initargs=(os.getpid(),)) as pool:
            while not (a.output / "PAUSE_DISPATCH").exists():
                record = next((r for r in records if r["state"] == "running"), None)
                if not record:
                    if sum(r["state"] == "evaluated" for r in records) >= limit:
                        break
                    if len(records) >= limit * 5:
                        raise RuntimeError("Too many rejected pilots; checkpoint preserved")
                    elite = score(records, cfg)
                    iteration = len(records)
                    identifier = f"candidate-{iteration+1:04d}"
                    folder = a.output / identifier
                    folder.mkdir(exist_ok=True)
                    policy = folder / "components.py"
                    prompt = candidate_prompt(iteration, elite, a.seed)
                    for attempt in range(3):
                        if client:
                            with model_slot():
                                response = client.generate(SYSTEM, prompt)
                            (folder / f"response-{attempt}.txt").write_text(response)
                            policy.write_text(raw_code(response))
                        else:
                            policy.write_text(reference.read_text())
                        error = pilot(policy, a.pilot_timeout)
                        if not error or not client:
                            break
                        prompt = "Repair this component contract failure.\n" + error + "\n" + policy.read_text()
                    checksum = hashlib.sha256(policy.read_bytes()).hexdigest()
                    if not error and any(r.get("checksum") == checksum and r["state"] == "evaluated" for r in records):
                        error = "Duplicate validated components"
                    record = dict(id=identifier, policy=str(policy), checksum=checksum, rows=[],
                                  state="rejected" if error else "running", error=error)
                    records.append(record)
                    save(journal, state)
                    if error:
                        if not client:
                            raise ValueError(error)
                        continue
                record["rows"] = evaluate_candidate(pool, cfg, record, a.output)
                record["state"] = "evaluated"
                elite = score(records, cfg)
                save(journal, state)
                if elite:
                    winner = elite[0]
                    (a.output / "frozen_components.py").write_text(Path(winner["policy"]).read_text())
                    save(a.output / "freeze.json", dict(candidate=winner["id"], fitness=winner["fitness"],
                                                       per_system=winner["per_system"],
                                                       selection="highest mean paid training-front HV"))
        if not (a.output / "PAUSE_DISPATCH").exists() and not score(records, cfg):
            raise RuntimeError("No candidate completed all cases")


if __name__ == "__main__":
    main()
