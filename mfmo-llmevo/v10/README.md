# LLMMFMO V10

V10 generates decision components for multi-fidelity multi-objective configuration optimization. The trusted loop handles paid target and auxiliary queries, cost caps, cached observations, the nondominated archive and outcome logging.

## Decision components

| Function | Decision |
|---|---|
| `choose_center(view, rng)` | Select an observed Pareto point and the number of distinct parameters to mutate. |
| `choose_auxiliary(options, view, rng)` | Choose an eligible source and objective from the framework's paired evidence. |
| `choose_promotion(ranks, objective, view, rng)` | Select one candidate from an auxiliary-scored shortlist for complete target evaluation. |

The framework evaluates eight common configurations on all targets. It prices one shared configuration on up to eight randomly drawn auxiliary settings, then tries the three cheapest in sequence. It uses no target performance from unqueried configurations. Source–objective options require eight paired configurations, consistent Spearman direction on the first five and the last three, and absolute pooled correlation of at least 0.35. These are prototype screening defaults. Auxiliary cost is capped at 8% of the total assigned budget. Each ranked cycle probes up to four nearby candidates and promotes at most one. The target search continues when the evidence or probe budget runs out.

The `target_only` mode omits auxiliary queries. The `blinded` mode starts with the same paid calibration design and promotes randomly from the screened shortlist without using its scores. Modes share the total cap; per-run realized auxiliary spending can differ because their query sequences diverge.

## Run in the research workspace

The pure loop and mock-oracle smoke test have no third-party dependencies. RF execution uses the existing workspace evaluator, benchmark data and legacy adapter paths. The public source tree does not distribute these inputs.

```sh
PYTHONPATH=mfmo-llmevo python -m v10.smoke
PYTHONPATH=mfmo-llmevo python -m v10.run --runtime PATH_TO_B300_JSON --output NEW_RUN_DIR --policy mfmo-llmevo/v10/default_components.py
PYTHONPATH=mfmo-llmevo python -m v10.run --runtime PATH_TO_THREE_SYSTEM_B300_JSON --output NEW_SEARCH_DIR --llm-config LOCAL_LLM_JSON
```

The search runs an isolated synthetic pilot with at most two repairs, tracks up to 100 admitted candidates, and freezes the largest arithmetic mean training HV on shared observed Pareto scales. Resume with the same inputs and `--resume`. Completed per-system receipts are reused. An interrupted case without a receipt may need reevaluation; earlier partial logs are retained.

The anchor experiment generates balanced and rotating-center variants of two historical frozen policies. It keeps their original auxiliary logic and RF protocols. In the V7B arm the new center selector replaces target-side crossover. In the V9C arm the modification is scoped to the target-only fallback.

```sh
PYTHONPATH=mfmo-llmevo python -m v10.anchor_holdout --output NEW_ANCHOR_DIR --workers 16
PYTHONPATH=mfmo-llmevo python -m v10.compare_anchor --output NEW_ANCHOR_DIR --index WEEKLY_TRAJECTORY_INDEX
```

The comparison pools the original, both modified variants and STAGE-BO by system on their common seed set. A second panel compares only the original and variants so systems with missing STAGE-BO results can still be evaluated. Panels have separate scales and report incomplete coverage explicitly.

## 0104 one-component K5 transfer experiment

The original K3-trained 0104 and the earlier combined rotating variant serve as cross-K references. Four arms replace only parent-pool ordering, mutation radius, the auxiliary promotion cutoff, or source priority. Parent rotation keeps two-parent crossover. The K5 RF/B300 targets and test seeds are identical across arms.

```sh
PYTHONPATH=mfmo-llmevo python -m v10.anchor_holdout --suite 0104-k5 --output NEW_K5_RUN_DIR --workers 16
PYTHONPATH=mfmo-llmevo python -m v10.compare_anchor --suite 0104-k5 --output NEW_K5_RUN_DIR --index WEEKLY_TRAJECTORY_INDEX
```

`components_0104.py` is a module boundary for the transfer experiment. It deliberately keeps the historical candidate's action loop intact. A verified component can be ported into the V10 component interface for a new, independent evaluation.

The separate `0104-k5-calibration` arm leaves the eight auxiliary calibration queries intact but allocates them to two settings on four shared configurations each. Its receipts can be included in the paired table by giving the K5 comparison `--calibration-output CALIBRATION_RUN_DIR`.
