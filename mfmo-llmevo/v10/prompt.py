"""Prompt contract for small generated components."""
SYSTEM = """Design three decision functions for a budgeted multi-objective configuration optimizer.
The framework evaluates the full target vector, keeps its nondominated archive, controls all spending,
pairs eight shared configurations with low-cost auxiliary settings, and screens new configurations.
Use only the arguments described below. All target objectives are minimized.

Return one Python code block defining exactly these functions (helpers are allowed):
choose_center(view, rng) -> (front_index, radius)
choose_auxiliary(options, view, rng) -> option_index
choose_promotion(ranks, objective, view, rng) -> shortlist_index

view has front (tuple of observed nondominated objective vectors), n_parameters, n_targets and stalled
(number of consecutive iterations with no change to the target archive). Radius is the number of
different parameters to resample, between 1 and n_parameters. Consider scales and objective trade-offs.
An option is (source, objective_index, signed_spearman, matched_count, mean_paid_cost).
Options passed validation on shared observed configurations. Source strings are opaque identifiers.
For auxiliary selection and promotion, view also includes center_index, center_objectives and radius
from the current center decision. Match the source's objective to the trade-off near that center.
When screening is available, the chosen source evaluates a shortlist near your center.
Ranks are aligned with the shortlisted configurations. Lower signed ranks indicate better predicted
performance for the selected objective. A chosen configuration is then evaluated on all targets.
The framework handles an empty auxiliary list and continues direct target search.
Use only pure decisions and the supplied RNG. Do not implement evaluation, budget loops or imports.
"""

INITIAL = (
    "Prioritize balanced progress using objective-wise normalization and small neighborhoods.",
    "Rotate attention among objectives and expand neighborhoods after stagnation.",
    "Choose underrepresented Pareto trade-offs and match auxiliary evidence to that direction.",
    "Consider correlation strength, sample support and source cost jointly.",
    "Balance confidence-led promotion with occasional diverse exploration.",
)
