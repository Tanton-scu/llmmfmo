"""Adapt the official MPaGE/PFG engine to the shared RF configuration-optimizer runtime.

The upstream MPaGE operators and Pareto-grid parent selection remain in use. Only
the task/evaluator/LLM bridge is local. Candidate code is executed by the existing
isolated ExperimentRunner, never by MPaGE's evaluator process.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "mfmo-llmevo/results/mpage_rf_semo_pop6_20261123"
OFFICIAL = ROOT / "reference_repos/MPaGE"
sys.path[:0] = [str(ROOT / "mfmo-llmevo/v4_rf"), str(ROOT / "prievo_plus_framework"),
               str(ROOT / "prievo_plus"), str(OFFICIAL)]

from llm_algorithm_evolution.llm import ExistingAPIClient
from fixed_algorithm_runner.config import ExperimentConfig
from fixed_algorithm_runner.runner import ExperimentRunner
import fixed_algorithm_runner.runner as runner_module
from target_only_runtime import TargetOnlyHPO
from semo_driver import assemble_optimizer, FIXED_DRIVER
runner_module.HPO = TargetOnlyHPO
from util.PooledHypervolume import score_groups
from llm4ad.base import Evaluation, LLM, TextFunctionProgramConverter
from llm4ad.method.LLMPFG import MPaGE
from llm4ad.method.LLMPFG import population as pfg_population


def install_local_pfg_compatibility():
    """Keep PFG selection, guarding empty grid cells and decoding cluster JSON."""
    import numpy as np

    def safe_parent_selection(pop, selection_num, GK=4, sigma=0.01, epsilon=0.8):
        if not pop:
            return []
        values = [list(map(float, item.score)) for item in pop]
        if any(len(value) != 2 for value in values):
            return random.choices(pop, k=min(max(1, selection_num), len(pop)))
        low = [min(value[j] for value in values) for j in range(2)]
        high = [max(value[j] for value in values) for j in range(2)]
        normalized = []
        for item, value in zip(pop, values):
            clone = copy.deepcopy(item)
            clone.score = [
                (value[j] - low[j]) / (high[j] - low[j])
                if high[j] > low[j] else 0.5
                for j in range(2)
            ]
            normalized.append(clone)
        grid = pfg_population.Generation_PFG(
            normalized, GK, np.asarray([0.0, 0.0]), np.asarray([1.0, 1.0]), sigma
        )
        if random.random() > epsilon:
            ranked = sorted(pop, key=lambda item: item.score[0])
            weights = [1.0 / (rank + len(ranked)) for rank in range(len(ranked))]
            return random.choices(ranked, k=max(1, selection_num), weights=weights)
        # The upstream loop can stall forever after selecting an empty cell.
        eligible = [
            (objective, cell)
            for objective in range(2)
            for cell in range(GK - 1)
            if grid[objective][cell] or grid[objective][cell + 1]
        ]
        if not eligible:
            return random.sample(pop, min(max(1, selection_num), len(pop)))
        objective, cell = random.choice(eligible)
        parents = list(grid[objective][cell]) + list(grid[objective][cell + 1])
        need = min(3, len(pop))
        if len(parents) < need:
            present = {str(item) for item in parents}
            remaining = [item for item in pop if str(item) not in present]
            random.shuffle(remaining)
            parents.extend(remaining[:need - len(parents)])
        return random.sample(parents, 5) if len(parents) > 5 else parents

    def safe_selection_cluster(self, group, indivs):
        if len(indivs) < 2:
            return list(indivs)
        if isinstance(group, str):
            try:
                start, end = group.find("{"), group.rfind("}")
                group = json.loads(group[start:end + 1]).get("Group", []) if start >= 0 else []
            except (ValueError, TypeError, json.JSONDecodeError):
                group = []
        try:
            group = [[int(index) for index in cluster] for cluster in group if cluster]
            indices = [index for cluster in group for index in cluster]
            valid = (len(group) > 1 and sorted(indices) == list(range(len(indivs)))
                     and len(set(indices)) == len(indivs))
        except (TypeError, ValueError):
            valid = False
        if not valid:
            return random.sample(list(indivs), 2)
        first_cluster = random.choice(group)
        first = random.choice(first_cluster)
        other_clusters = [cluster for cluster in group if first not in cluster and cluster]
        if other_clusters:
            second = random.choice(random.choice(other_clusters))
        else:
            second = random.choice([index for index in range(len(indivs)) if index != first])
        return [indivs[first], indivs[second]]

    # These process-local patches leave the checked-out upstream repository untouched.
    pfg_population.parent_selection = safe_parent_selection
    pfg_population.Population.selection_cluster = safe_selection_cluster


class MPaGEAPI(LLM):
    def __init__(self, client, role):
        super().__init__(do_auto_trim=False)
        self.client = client
        self.role = role

    def draw_sample(self, prompt, *args, **kwargs):
        from v9b_five.llm_slots import model_slot
        with model_slot():
            return self.client.generate(
                "You generate executable Python optimization heuristics for software configuration tuning. "
                "Follow the task and requested output format exactly.",
                str(prompt),
            )


TEMPLATE = '''import random
import math
import statistics
import numpy as np

def select_neighbor(archive, independent_set, seed):
    """Select a promising solution from the archive and generate one legal neighbor.

    archive: list of (configuration, objective_vector) pairs already evaluated.
    independent_set: legal values for each parameter, in configuration order.
    seed: random seed for this proposal. Return one configuration list.
    """
    pass
'''

TASK = r'''You are solving multi-objective software configuration optimization.
A configuration is a list containing one legal value from each tuple of independent_set,
in the same order. All objective values are minimized. The number of parameters and
objectives varies across tasks.

Given an archive of solutions and their observed objective vectors, design a heuristic
function named select_neighbor(archive, independent_set, seed) that selects one solution
from the archive and applies a novel or hybrid local search operator to generate a neighbor.
The archive is a list of (configuration, objective_vector) pairs. Each configuration is a
list of parameter values; each objective vector contains the observed minimization values.
The returned solution must contain one legal value per parameter in the supplied order.
Use reproducible randomness derived from seed.

The fixed SEMO framework initializes random solutions, evaluates each proposed neighbor,
and updates the archive using Pareto dominance. The function only returns a proposed
configuration; the framework performs objective evaluation and budget management.
The same heuristic is evaluated on multiple training tasks, then frozen for held-out tasks.
Use only the provided task input and observed archive, without hard-coded system or
setting names. Please perform an intelligent random selection from among solutions
showing promising potential for further improvement, and design a creative local search
strategy that yields high-quality solutions across multiple objectives.
Follow the framework's requested algorithm description and Python function format.'''


class QuietCounter:
    """MPaGE's sample counter without its default logger (which dumps client fields)."""
    _num_samples = 0

    def __init__(self, initial_num_samples=0, **kwargs):
        type(self)._num_samples = initial_num_samples

    def record_parameters(self, *args, **kwargs):
        return None

    def register_function(self, *args, **kwargs):
        type(self)._num_samples += 1

    def finish(self):
        return None


class RFMPaGEEvaluation(Evaluation):
    def __init__(self, runner, run_dir):
        super().__init__(template_program=TEMPLATE, task_description=TASK,
                         exec_code=False, safe_evaluate=False, timeout_seconds=None)
        self.runner = runner
        self.run_dir = Path(run_dir)
        self.records = []
        self.pending_id = None
        self.func_refs = {}
        self.generation_errors = []

    def evaluate_program(self, program_str, callable_func):
        candidate_id = self.pending_id or f"candidate-{len(self.records)+1:04d}"
        started = time.perf_counter()
        try:
            optimizer_code = assemble_optimizer(program_str)
            rows = self.runner.evaluate_generated_candidate(
                candidate_id, optimizer_code, output_group="mpage_candidates", allow_auxiliary=False
            )
            valid = (len(rows) == len(self.runner.config.datasets) * len(self.runner.config.seeds)
                     and all(row.get("status") == "completed" for row in rows))
            first_failure = next((row for row in rows if row.get("status") != "completed"), None)
            record = {"candidate_id": candidate_id, "code": optimizer_code,
                      "rows": rows, "valid": valid,
                      "wall_seconds": time.perf_counter() - started,
                      "error": first_failure.get("error") if first_failure else None,
                      "body_sha256": hashlib.sha256(
                          (TextFunctionProgramConverter.text_to_function(program_str).body or "").encode()
                      ).hexdigest()}
        except BaseException as exc:
            record = {"candidate_id": candidate_id, "code": program_str, "rows": [],
                      "valid": False, "wall_seconds": time.perf_counter()-started,
                      "error": f"{type(exc).__name__}: {exc}",
                      "body_sha256": hashlib.sha256(program_str.encode()).hexdigest()}
        self.records.append(record)
        self._rescore()
        self._checkpoint()
        return record.get("score", (0.0, 1e30))

    def _rescore(self):
        valid = [r for r in self.records if r["valid"] and r["rows"]]
        if not valid:
            return
        directions = {
            dataset.name: tuple(dataset.directions or ("min",) * len(dataset.targets))
            for dataset in self.runner.config.datasets
        }
        groups = {r["candidate_id"]: r["rows"] for r in valid}
        scores, contexts = score_groups(groups, directions, aggregation="mean")
        context_id = hashlib.sha256(json.dumps(contexts, sort_keys=True).encode()).hexdigest()[:16]
        for record in valid:
            quality = float(scores[record["candidate_id"]]["fitness"])
            runtime = math.fsum(float(row.get("runtime_seconds") or 0.0) for row in record["rows"])
            runtime /= max(1, len(record["rows"]))
            record.update(pooled_hv=quality, mean_runtime_seconds=runtime,
                          score=(-quality, runtime), shared_pool_id=context_id)
            ref = self.func_refs.get(record["candidate_id"])
            if ref is not None:
                ref.score = record["score"]
        for record in self.records:
            if not record["valid"]:
                record["score"] = (0.0, 1e30)

    def _checkpoint(self):
        path = self.run_dir / "candidate_history.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in self.records:
                safe = {k: v for k, v in record.items() if k != "code" and k != "rows"}
                safe["row_count"] = len(record.get("rows", []))
                handle.write(json.dumps(safe, ensure_ascii=False, default=str) + "\n")
        code_dir = self.run_dir / "generated_code"
        code_dir.mkdir(parents=True, exist_ok=True)
        for i, record in enumerate(self.records, 1):
            (code_dir / f"{i:04d}.py").write_text(record["code"], encoding="utf-8")

    def best_pareto(self):
        valid = [r for r in self.records if r.get("valid") and r.get("pooled_hv") is not None]
        front = []
        for candidate in valid:
            a = candidate["score"]
            dominated = any(
                all(x <= y for x, y in zip(other["score"], a))
                and any(x < y for x, y in zip(other["score"], a))
                for other in valid if other is not candidate
            )
            if not dominated:
                front.append(candidate)
        return front


class MPaGEWithCohortScoring(MPaGE):
    """Keep the upstream operators/PFG, but rescore the live population on one pool."""
    def __init__(self, evaluation, *args, **kwargs):
        self.cohort_evaluation = evaluation
        super().__init__(evaluation=evaluation, *args, **kwargs)

    def _sample_evaluate_register(self, prompt):
        sample_start = time.time()
        try:
            thought, func = self._sampler.get_thought_and_function(prompt)
        except Exception as error:
            self._tot_sample_nums += 1
            self._log_generation_error(f"{type(error).__name__}: {error}")
            return
        sample_time = time.time() - sample_start
        if thought is None or func is None:
            self._tot_sample_nums += 1
            self._log_generation_error("LLM returned no complete thought/function")
            return
        program = TextFunctionProgramConverter.function_to_program(func, self._template_program)
        if program is None:
            self._tot_sample_nums += 1
            self._log_generation_error("Generated function could not be converted to a program")
            return
        candidate_id = f"candidate-{len(self.cohort_evaluation.records)+1:04d}"
        self.cohort_evaluation.pending_id = candidate_id
        score, eval_time = self._evaluation_executor.submit(
            self._evaluator.evaluate_program_record_time, program
        ).result()
        if score is None:
            score = (0.0, 1e30)
        func.score = score
        func.evaluate_time = eval_time
        func.algorithm = thought
        func.sample_time = sample_time
        self.cohort_evaluation.func_refs[candidate_id] = func
        self.cohort_evaluation._rescore()
        if self._profiler is not None:
            self._profiler.register_function(func)
            self._tot_sample_nums += 1
        self._population.register_function(func)

    def _log_generation_error(self, message):
        self.cohort_evaluation.generation_errors.append(
            {"attempt": self._tot_sample_nums, "error": message}
        )
        (self.cohort_evaluation.run_dir / "generation_errors.json").write_text(
            json.dumps(self.cohort_evaluation.generation_errors, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def load_clients(config_path):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    i = 0
    extra = dict((config.get("llm_extra_body") or [{}])[i])
    extra["_request_timeout_seconds"] = 18000
    client = ExistingAPIClient(
        config["llm_api_endpoint"][i], config["llm_api_key"][i], config["llm_model"][i],
        extra_body=extra,
        provider=config.get("llm_provider", "generic"),
        cache_mode=config.get("llm_cache_mode", "off"),
    )
    return MPaGEAPI(client, "generation"), MPaGEAPI(client, "PFG-clustering")


def run_job(job_name, training_k, repeat, max_samples=210, fold=None, output_root=None, llm_config=None, runtime_config=None, holdout_config=None, resume=False):
    install_local_pfg_compatibility()
    campaign_runs = Path(output_root).resolve() if output_root else RUNS
    run_dir = campaign_runs / job_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if runtime_config is not None:
        if holdout_config is None:raise ValueError("Explicit runtime requires explicit holdout")
        source_config=Path(runtime_config).resolve();holdout_source=Path(holdout_config).resolve()
        seed=11000+int(fold or 1)*100+int(training_k[1:])*10+int(repeat)
        protocol="official_mpage_pfg_rf_semo_target_only_pop6_explicit_task_v1"
    elif fold is None:
        seed = (11120 if training_k == "k2" else 11130) + int(repeat)
        source_config = ROOT / f"mfmo-llmevo/results/rf_evolution_fold1_20261118/v3-rf-fold1-{training_k}-r{repeat}/configs/runtime.json"
        if not source_config.exists():
            source_config = ROOT / f"mfmo-llmevo/results/rf_evolution_fold1_20261118/v3-rf-fold1-{training_k}-r1/configs/runtime.json"
        holdout_source = ROOT / f"mfmo-llmevo/results/rf_evolution_fold1_20261118/v3-rf-fold1-{training_k}-r1/configs/holdout.json"
        protocol = "official_mpage_pfg_rf_semo_target_only_pop6_v1"
    else:
        # The four fixed meta-training folds are the same predeclared folds used
        # by the paired LLMMFMO experiment; repeat changes RNG, not the data split.
        config_dir = ROOT / f"llm_multiobjective_baselines/configs/observed_v3_210/v3-{fold}-{training_k}-r1-10x"
        source_config = config_dir / "runtime.json"
        holdout_source = config_dir / "holdout.json"
        if not source_config.exists() or not holdout_source.exists():
            raise FileNotFoundError(f"Missing predeclared fold-{fold} {training_k} runtime/holdout config")
        seed = 11000 + int(fold) * 100 + (20 if training_k == "k2" else 30) + int(repeat)
        protocol = "official_mpage_pfg_rf_semo_target_only_pop6_4fold_v1"
    import fcntl
    run_lock = (run_dir / "job.lock").open("a")
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (run_dir / "manifest.json").exists() and not resume:
        raise RuntimeError("Run already exists; use explicit resume")
    if resume and not (run_dir / "evolution_checkpoint.pkl").exists():
        raise RuntimeError("No verified MPaGE checkpoint; cannot safely resume")
    if resume:
        previous = json.loads((run_dir / "manifest.json").read_text())
        expected = (training_k, fold, repeat, str(source_config), hashlib.sha256(source_config.read_bytes()).hexdigest())
        recorded = (previous.get("training_k"), previous.get("training_fold"), previous.get("repeat"), previous.get("training_config"), previous.get("training_config_sha256"))
        if expected != recorded:
            raise RuntimeError("MPaGE runtime identity changed; refusing resume")
    if "auxiliary" in TASK.lower():
        raise RuntimeError("Task prompt violates target-only protocol")
    if not resume:
        (run_dir / "task_prompt.txt").write_text(TASK + "\n")
        for source in [Path(__file__), Path(__file__).with_name("target_only_runtime.py"), Path(__file__).with_name("semo_driver.py")]:
            (run_dir / source.name).write_bytes(source.read_bytes())
        (run_dir / "fixed_semo_driver.py").write_text(FIXED_DRIVER)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    runtime = ExperimentConfig.from_json(source_config)
    runtime = ExperimentConfig(
        **{**runtime.__dict__, "algorithms": (), "output_dir": str(run_dir / "training_evaluations"),
           "candidate_timeout_seconds": 18000, "strict_observed_only": True}
    )
    runner = ExperimentRunner(runtime)
    (run_dir / "runtime.json").write_text(json.dumps({**json.loads(source_config.read_text()),
        "algorithms": [], "output_dir": str(run_dir / "training_evaluations"),
        "candidate_timeout_seconds": 18000, "strict_observed_only": True}, indent=2))
    evaluation = RFMPaGEEvaluation(runner, run_dir)
    token_path = run_dir / "token_usage.jsonl"
    os.environ["LLM_TOKEN_USAGE_LOG"] = str(token_path)
    os.environ["LLM_RUN_NAME"] = job_name
    llm_config_path = Path(llm_config).resolve() if llm_config else ROOT / "prievo_plus_framework/llm_config_170_qwen_1456.json"
    generation_llm, cluster_llm = load_clients(llm_config_path)
    profiler = QuietCounter(initial_num_samples=0)
    method = MPaGEWithCohortScoring(
        evaluation=evaluation, llm=generation_llm, llm_cluster=cluster_llm,
        profiler=profiler, max_generations=100, max_sample_nums=max_samples,
        pop_size=6, selection_num=4, use_e1_operator=True, use_e2_operator=True,
        use_m1_operator=True, use_m2_operator=True, num_samplers=1, num_evaluators=1,
        multi_thread_or_process_eval="thread", safe_evaluate=False, exec_code=False,
        debug_mode=False,
    )
    manifest = {"protocol": protocol, "training_k": training_k,
                "llm_config": str(llm_config_path),
                "llm_config_sha256": hashlib.sha256(llm_config_path.read_bytes()).hexdigest(),
                "repeat": repeat, "evolution_seed": seed, "max_sample_nums": max_samples, "pop_size": 6,
                "max_generations": 100, "selection_num": 4,
                "semantic_clustering": True, "allow_auxiliary": False, "interface": "select_neighbor(archive, independent_set, seed)", "inner_search": "fixed_SEMO", "initial_random_solutions": 100,
                "operators": ["I1", "E1", "E2", "M1", "M2"],
                "training_config": str(source_config), "training_config_sha256": hashlib.sha256(source_config.read_bytes()).hexdigest(), "environment": "rf_v1",
                "training_fold": fold,
                "budget_equivalents_per_training_system": 300,
                "training_systems": [d.name for d in runtime.datasets],
                "holdout_scope": "same K as training; twelve systems, five seeds",
                "started_at": time.time()}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    method.checkpoint_run_identity = {"runtime_sha256": hashlib.sha256(source_config.read_bytes()).hexdigest(), "llm_sha256": hashlib.sha256(llm_config_path.read_bytes()).hexdigest(), "training_k": training_k, "fold": fold, "repeat": repeat}
    if resume:
        method.restore_checkpoint()
    else:
        method.save_checkpoint()
    method.run()
    if method._tot_sample_nums < max_samples:
        raise RuntimeError("MPaGE ended before the requested candidate limit; retain checkpoint and inspect")
    pareto = evaluation.best_pareto()
    if not pareto:
        raise RuntimeError("MPaGE produced no fully evaluated candidate; no freeze created")
    selected = max(pareto, key=lambda r: (r["pooled_hv"], -r["mean_runtime_seconds"]))
    frozen = run_dir / f"selected_frozen_at_{method._tot_sample_nums:04d}.py"
    frozen.write_text(selected["code"], encoding="utf-8")
    archive = [{k: r.get(k) for k in ["candidate_id", "pooled_hv", "mean_runtime_seconds", "score", "shared_pool_id"]}
               for r in pareto]
    (run_dir / "pareto_archive.json").write_text(json.dumps({"members": archive,
        "selected": selected["candidate_id"], "selection_rule": "highest pooled observed-front HV; runtime tie-break",
        "pooled_hv_scope": "nine training systems, shared observed-front scale, no oracle normalization"},
        indent=2), encoding="utf-8")
    holdout = json.loads(holdout_source.read_text(encoding="utf-8"))
    # User protocol: evaluate only the task K used for this evolutionary run.
    holdout["datasets"] = [d for d in holdout["datasets"] if len(d.get("targets", [])) == int(training_k[1:])]
    if not holdout["datasets"]:
        raise ValueError("Same-K holdout contains no matching datasets")
    holdout["algorithms"] = [{"name": job_name, "kind": "generated", "path": str(frozen), "allow_auxiliary": False}]
    holdout["output_dir"] = str(run_dir / f"holdout_at_{method._tot_sample_nums:04d}")
    holdout["candidate_timeout_seconds"] = 18000
    holdout["strict_observed_only"] = True
    holdout_config_path = run_dir / "holdout.json"
    holdout_config_path.write_text(json.dumps(holdout, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    holdout_config = ExperimentConfig.from_dict(holdout, project_root=runtime.project_root)
    holdout_rows = ExperimentRunner(holdout_config).run()
    completed_holdout = sum(row.get("status") == "completed" for row in holdout_rows)
    manifest.update(finished_at=time.time(), evaluated_attempts=method._tot_sample_nums,
                    valid_candidates=sum(bool(r["valid"]) for r in evaluation.records),
                    pareto_size=len(pareto), selected_candidate=selected["candidate_id"],
                    selected_training_pooled_hv=selected["pooled_hv"], frozen_path=str(frozen),
                    holdout_completed=completed_holdout, holdout_units=len(holdout_rows),
                    status="completed" if completed_holdout == len(holdout_rows) else "holdout_incomplete")
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (run_dir / f"manifest_at_{method._tot_sample_nums:04d}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return frozen


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--training-k", choices=["k2", "k3", "k5"], required=True)
    parser.add_argument("--repeat", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--fold", type=int, choices=[1, 2, 3, 4])
    parser.add_argument("--output-root")
    parser.add_argument("--llm-config")
    parser.add_argument("--runtime-config")
    parser.add_argument("--holdout-config")
    args = parser.parse_args()
    run_job(args.name, args.training_k, args.repeat, fold=args.fold, output_root=args.output_root, llm_config=args.llm_config, runtime_config=args.runtime_config, holdout_config=args.holdout_config)
