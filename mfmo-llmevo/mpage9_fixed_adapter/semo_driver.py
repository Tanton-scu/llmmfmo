"""Fixed SEMO skeleton adapted from the author's bi_tsp_semo evaluator.

The generated select_neighbor only proposes configurations. Initialization,
paid evaluation, dominance, archive management and stopping belong to the driver.
The original TSP driver uses 100 random initial solutions and 2000 iterations;
this task retains 100 initial solutions and replaces iterations by B300 and the
shared request limit. Target-vector queries use the common RF environment.
"""
from pathlib import Path
import ast


FIXED_DRIVER = '''

def run_tuners(file, budget, seed, maxlives):
    import random
    rng = random.Random(seed)
    archive = []

    def is_dominating(left, right):
        return all(a <= b for a, b in zip(left, right)) and any(a < b for a, b in zip(left, right))

    # The author's TSP SEMO initializes 100 random solutions.
    for i in range(100):
        config = [rng.choice(values) for values in file.independent_set]
        result = evaluate_targets(config)
        vector = result['target_vector']
        if vector is not None:
            archive.append((list(config), tuple(vector)))
        if result['budget_exhausted']:
            return archive

    for i in range(maxlives):
        config = select_neighbor(archive, file.independent_set, rng.randrange(2147483647))
        try:
            config = list(config)
        except TypeError:
            continue
        if len(config) != len(file.independent_set):
            continue
        if not all(value in values for value, values in zip(config, file.independent_set)):
            continue
        result = evaluate_targets(config)
        vector = result['target_vector']
        if vector is not None:
            vector = tuple(vector)
            if not any(is_dominating(value, vector) for _, value in archive):
                archive = [(item, value) for item, value in archive if not is_dominating(vector, value)]
                archive.append((list(config), vector))
        if result['budget_exhausted']:
            return archive
    return archive
'''


def assemble_optimizer(heuristic):
    tree = ast.parse(heuristic)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(functions) != 1 or functions[0].name != 'select_neighbor':
        raise ValueError('Return exactly the requested select_neighbor function')
    if [arg.arg for arg in functions[0].args.args] != ['archive', 'independent_set', 'seed']:
        raise ValueError('Expected select_neighbor(archive, independent_set, seed)')
    for node in ast.walk(tree):
        name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ''
        if name in {'evaluate_targets', 'evaluate', 'run_tuners'} or 'auxiliary' in name.lower():
            raise ValueError('The neighbor function proposes a configuration; the fixed driver owns evaluation')
    # The official function extractor can discard template-level imports.
    # Keep the documented template modules in the generated function's globals.
    prelude = 'import random\nimport math\nimport statistics\nimport numpy as np\n'
    lines = heuristic.rstrip().splitlines(keepends=True)
    future_end = max((node.end_lineno for node in tree.body
                      if isinstance(node, ast.ImportFrom) and node.module == '__future__'), default=0)
    return ''.join(lines[:future_end]) + ('\n' if future_end else '') + prelude + ''.join(lines[future_end:]) + '\n' + FIXED_DRIVER
