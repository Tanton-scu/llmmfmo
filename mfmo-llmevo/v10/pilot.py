"""Isolated, zero-RF-cost component contract test."""
import sys
from pathlib import Path
from types import SimpleNamespace

from .gateway import check_contract
from .runtime import run_policy
from .smoke import ToyOracle


def check(path):
    from util.CandidateSafety import restricted_builtins
    code = Path(path).read_text()
    tree = check_contract(code)
    namespace = {"__builtins__": restricted_builtins()}
    exec(compile(tree, "<v10-components>", "exec"), namespace)
    policy = SimpleNamespace(**{name: namespace[name] for name in
                                 ("choose_center", "choose_auxiliary", "choose_promotion")})
    file = SimpleNamespace(independent_set=(tuple(range(20)),) * 4,
                           target_settings=("a", "b"), auxiliary_settings=("cheap", "reverse"))
    for mode in ("target_only", "ranked"):
        events = []
        run_policy(policy, file, ToyOracle(50), 50, 22, mode=mode, emit=events.append)
        if mode == "ranked" and not any(e.get("origin") == "ranked_promotion" for e in events):
            raise ValueError("Synthetic ranked promotion did not run")
    print("V10 component pilot passed")


if __name__ == "__main__":
    check(sys.argv[1])
