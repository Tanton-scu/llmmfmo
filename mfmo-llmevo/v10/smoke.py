"""No-server validation of budget caps, calibration and promotion modes."""
from types import SimpleNamespace
from . import default_components
from .runtime import calibration_options, run_policy


class ToyOracle:
    def __init__(self, budget):
        self.budget = budget
        self.spent = 0
        self.target_configs = set()
        self.paid_auxiliary = []

    def targets(self, cfg):
        if self.spent + 1 > self.budget:
            return dict(status="unaffordable", budget_exhausted=True)
        self.spent += 1
        self.target_configs.add(cfg)
        return dict(status="target_complete", cost=1, target_vector=(sum(cfg), cfg[0] - cfg[1]))

    def quote_auxiliary(self, cfg, source):
        return 0.05 if source == "cheap" else 0.2

    def auxiliary(self, cfg, source):
        value = sum(cfg) if source == "cheap" else -sum(cfg)
        cost = self.quote_auxiliary(cfg, source)
        if self.spent + cost > self.budget:
            return dict(status="unaffordable", budget_exhausted=False, cost=0)
        self.spent += cost
        self.paid_auxiliary.append((cfg, source))
        return dict(status="evaluated", value=value, cost=cost)


def main():
    file = SimpleNamespace(independent_set=(tuple(range(20)),) * 4,
                           target_settings=("a", "b"), auxiliary_settings=("cheap", "reverse"))
    prefixes = {}
    for mode in ("target_only", "blinded", "ranked"):
        oracle = ToyOracle(50)
        events = []
        run_policy(default_components, file, oracle, 50, 22, mode=mode, emit=events.append)
        assert oracle.spent <= 50
        assert events[-1]["spent_aux"] <= 4
        prefixes[mode] = [x["config"] for x in events if x["event"] == "target"][:8]
        if mode == "target_only":
            assert not oracle.paid_auxiliary
        else:
            expected = f"{mode}_promotion"
            assert any(e.get("origin") == expected for e in events), events
            aux = [x for x in events if x["event"] == "auxiliary" and x["stage"] == "calibration"]
            assert len(aux) == 16
            assert all(x["config"] in prefixes[mode] for x in aux)
            if mode == "blinded":
                assert all(x["value"] is None for x in aux)
    assert len({tuple(v) for v in prefixes.values()}) == 1
    c = {(i,): (i,) for i in range(8)}
    assert calibration_options(c, {"reverse": {(i,): (-i, 1) for i in range(8)}})[0][2] == -1
    print("V10 runtime smoke passed")


if __name__ == "__main__":
    main()
