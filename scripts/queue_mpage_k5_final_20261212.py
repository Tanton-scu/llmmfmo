"""Run 12 K5 MPaGE evolutions with four shared LLM slots."""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "mfmo-llmevo/results/mpage_k5_final_18000_20261212"
CONFIGS = ROOT / "mfmo-llmevo/results/llm_100_candidate_protocol_20261127"
LLM = ROOT / "mfmo-llmevo/results/qwen38_awq_e3a7009_5090_20261124/llm_config.json"
PYTHON = "/home/txw/miniconda3/envs/Conda3_10/bin/python"


def available_gib():
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable:")) / 1024**2


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    with (BASE / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = [(fold, repeat) for repeat in (1, 2, 3) for fold in (1, 2, 3, 4)]
        active, done = {}, {}
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   V8_LLM_SLOT_DIR=str(ROOT / "mfmo-llmevo/results/v8_fold1_20261204/llm_slots"),
                   LLM_LOW_PRIORITY="1",
                   LLM_PRIORITY_LOCK=str(ROOT / "mfmo-llmevo/results/v10_evolution_priority.lock"))
        while jobs or active:
            while jobs and len(active) < 12 and available_gib() >= 100 and not (BASE / "PAUSE_DISPATCH").exists():
                fold, repeat = jobs.pop(0)
                name = f"mpage-k5-fold{fold}-r{repeat}"
                directory = BASE / name
                directory.mkdir(exist_ok=True)
                checkpoint = directory / "evolution_checkpoint.pkl"
                manifest = directory / "manifest.json"
                command = [PYTHON, str(ROOT / "mfmo-llmevo/tools/run_mpage9_fixed_20261209.py"),
                           "--name", name, "--training-k", "k5", "--fold", str(fold),
                           "--repeat", str(repeat), "--runtime", str(CONFIGS / f"k5_fold{fold}/runtime.json"),
                           "--holdout", str(CONFIGS / f"k5_fold{fold}/holdout.json"),
                           "--output-root", str(BASE), "--llm-config", str(LLM), "--candidate-limit", "100"]
                if checkpoint.exists():
                    command.append("--resume")
                elif manifest.exists():
                    done[name] = "blocked: manifest exists without checkpoint"
                    continue
                log = (directory / "controller.log").open("a")
                proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
                active[name] = (proc, log)
            for name, (proc, log) in list(active.items()):
                code = proc.poll()
                if code is not None:
                    log.close()
                    done[name] = "completed" if code == 0 else f"failed: exit {code}, checkpoint preserved"
                    del active[name]
            status = dict(updated=time.time(), pid=os.getpid(), active={n: p.pid for n, (p, _) in active.items()},
                          queued=[f"mpage-k5-fold{f}-r{r}" for f, r in jobs], done=done,
                          available_gib=available_gib(), llm_slots=4,
                          priority="V10 evolution takes priority at MPaGE candidate boundaries")
            tmp = BASE / "status.tmp"
            tmp.write_text(json.dumps(status, indent=2) + "\n")
            tmp.replace(BASE / "status.json")
            if jobs or active:
                time.sleep(10)


if __name__ == "__main__":
    main()
