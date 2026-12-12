"""MPaGE target-only view over the unchanged shared paid RF environment."""
import ast
from types import SimpleNamespace

from rf_runtime.gateway import HPO, NormalQueryStop, base
from util import CandidateSafety


class TargetOnlyHPO(HPO):
    def _public_problem_view(self):
        view = super()._public_problem_view()
        return SimpleNamespace(**{
            name: value for name, value in vars(view).items()
            if name != 'auxiliary_settings'
        })

    def evaluate(self, code):
        if self.file.auxiliary_settings:
            raise ValueError('Target-only task has unexpected query sources')
        tree = ast.parse(code)
        for node in ast.walk(tree):
            identifier = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ''
            if 'auxiliary' in identifier.lower():
                raise ValueError('Unsupported interface: use evaluate_targets and the documented task fields')
        # Local to this isolated candidate process. Keep the shared runtime and
        # all other experiments' import policies unchanged.
        original_modules = CandidateSafety.ALLOWED_MODULES
        CandidateSafety.ALLOWED_MODULES = original_modules | {'numpy', 'scipy', 'sklearn', 'hashlib'}
        try:
            return super().evaluate(code)
        finally:
            CandidateSafety.ALLOWED_MODULES = original_modules

    def evaluateGreedy(self, module):
        def targets(config):
            result = self.rf_oracle.targets(config)
            if result['status'] == 'query_limit_reached':
                raise NormalQueryStop('query_limit_reached')
            if result.get('budget_exhausted'):
                raise NormalQueryStop('budget_exhausted')
            return result

        module.__dict__.pop('evaluate_auxiliary', None)
        module.__dict__.pop('evaluate', None)
        module.evaluate_targets = targets
        try:
            result = base.HPO.evaluateGreedy(self, module)
            self.last_termination_reason = 'algorithm_returned'
            return result
        except NormalQueryStop as stop:
            self.last_termination_reason = stop.reason
            return None
