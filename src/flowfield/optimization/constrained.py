"""Constrained scalar BO without candidate repair or objective penalties.

SCBO uses joint constrained posterior sampling in one adaptive trust region.
qNEI uses BoTorch's numerically stable qLogNoisyExpectedImprovement, optimizing
a batch by sequential conditioning. Algorithms follow the BoTorch tutorials:
https://botorch.org/docs/v0.16.1/tutorials/scalable_constrained_bo
https://botorch.org/docs/v0.16.1/tutorials/closed_loop_botorch_only
"""

from contextlib import contextmanager
from dataclasses import dataclass
import math
from numbers import Real

from .samplers import Sampler


CONSTRAINED_METHODS = ('scbo', 'qnei', 'furbo')
FEASIBILITY_TOLERANCE = 1e-12


def constrained_settings(method, initial_points=10, candidates=2048,
                         batch_size=4, mc_samples=128):
    if method == 'furbo':
        from .furbo import furbo_settings
        return furbo_settings(initial_points, candidates, batch_size, mc_samples)
    if method not in CONSTRAINED_METHODS:
        raise ValueError('Unknown constrained Bayesian optimizer')
    if type(initial_points) is not int or initial_points < 2:
        raise ValueError('cbo_initial_points must be an integer >= 2, including baseline')
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('cbo_batch_size must be a positive integer')
    if type(candidates) is not int or candidates < max(16, batch_size):
        raise ValueError('cbo_candidates must be an integer >= max(16, cbo_batch_size)')
    if type(mc_samples) is not int or mc_samples < 16 or mc_samples & (mc_samples-1):
        raise ValueError('cbo_mc_samples must be a power of two >= 16')
    return dict(initial_points=initial_points, candidates=candidates,
        batch_size=batch_size, mc_samples=mc_samples, device='cpu', dtype='float64', torch_threads=1,
        initialization='baseline plus scrambled Sobol; extra Sobol attempts until two objective/constraint observations',
        input_scaling='unit box', outcome_transform='Standardize independently per GP',
        objective_source='unpenalized physical result.objective, minimized',
        objective_transform='negate physical objective for BoTorch maximization',
        constraint_source='declared named constraints, each modeled independently',
        feasibility_tolerance=FEASIBILITY_TOLERANCE, candidate_repair=None,
        failed_observations='exclude objective; retain only supplied finite declared constraints; never impute missing outputs',
        duplicate_policy='exclude all attempted designs, including failures, and duplicates within a batch',
        model='independent SingleTaskGP objective and constraint models',
        kernel='ARD Matern-5/2' if method == 'scbo' else 'dimension-scaled RBF priors',
        lengthscale_bounds=[.005, 4.] if method == 'scbo' else None,
        noise_bounds=[1e-8, 1e-3] if method == 'scbo' else None,
        perturbation_probability='min(20 / dimension, 1)' if method == 'scbo' else None,
        noise='learned Gaussian observation noise', fit_maxiter=100,
        acquisition='ConstrainedMaxPosteriorSampling' if method == 'scbo' else 'qLogNoisyExpectedImprovement',
        acquisition_search=('joint posterior samples over sparse trust-region Sobol candidates, without replacement'
                            if method == 'scbo' else 'multistart gradient optimization, sequentially conditioning the q-batch'),
        acquisition_restarts=10, acquisition_maxiter=200, acquisition_batch_limit=5,
        acquisition_chunk_size=32, constraint_eta=.001,
        duplicate_fallback='sequentially conditioned qLogNEI over a novel Sobol pool' if method == 'qnei' else None,
        max_cholesky_size=512, max_root_decomposition_size=200,
        length_initial=.8 if method == 'scbo' else None,
        length_min=2.**-7 if method == 'scbo' else None,
        length_max=1.6 if method == 'scbo' else None,
        success_tolerance=10 if method == 'scbo' else None,
        failure_tolerance='ceil(max(4 / batch_size, dimension / batch_size))' if method == 'scbo' else None,
        improvement_threshold=1e-3 if method == 'scbo' else None,
        restart='fresh Sobol initialization and local GP data; retain all attempted designs and journal' if method == 'scbo' else None)


def dependencies():
    """Keep package import, discovery, and planning free of optional imports."""
    try:
        import numpy as np
        import torch
        import gpytorch
        from botorch.acquisition.logei import qLogNoisyExpectedImprovement
        from botorch.acquisition.objective import GenericMCObjective
        from botorch.fit import fit_gpytorch_mll
        from botorch.generation.sampling import ConstrainedMaxPosteriorSampling
        from botorch.models import SingleTaskGP, ModelListGP
        from botorch.models.transforms.outcome import Standardize
        from botorch.optim import optimize_acqf, optimize_acqf_discrete
        from botorch.sampling.normal import SobolQMCNormalSampler
        from gpytorch.constraints import Interval
        from gpytorch.kernels import MaternKernel, ScaleKernel
        from gpytorch.likelihoods import GaussianLikelihood
        from gpytorch.mlls import ExactMarginalLogLikelihood
    except ImportError as exc:
        raise RuntimeError('Install constrained BO with: python -m pip install -e ".[cbo]"') from exc
    return locals()


def _finite(value):
    return not isinstance(value, bool) and isinstance(value, Real) and math.isfinite(value)


def _violation(constraints):
    return sum(max(float(value)-FEASIBILITY_TOLERANCE, 0.) for value in constraints)


def best_index(values, constraints):
    """Prefer the best feasible objective, otherwise least total violation."""
    if not values or len(values) != len(constraints):
        raise ValueError('Provide nonempty matching objective and constraint observations')
    return min(range(len(values)), key=lambda i: (
        _violation(constraints[i]) > 0, _violation(constraints[i]), values[i]))


@dataclass
class SCBOState:
    dimension: int
    batch_size: int
    length: float = .8
    length_min: float = 2.**-7
    length_max: float = 1.6
    successes: int = 0
    failures: int = 0
    success_tolerance: int = 10
    best_value: float | None = None
    best_constraints: tuple | None = None
    restart_required: bool = False

    @property
    def failure_tolerance(self):
        return math.ceil(max(4./self.batch_size, self.dimension/self.batch_size))

    def observe(self, values, constraints, *, adapt=True):
        """Adapt once per model batch; an entirely invalid batch is a failure."""
        success = False
        if values:
            index = best_index(values, constraints)
            value, residuals = float(values[index]), tuple(constraints[index])
            violation = _violation(residuals)
            previous = math.inf if self.best_constraints is None else _violation(self.best_constraints)
            if self.best_value is None:
                success = True
            elif violation == 0:
                success = previous > 0 or value < self.best_value-1e-3*abs(self.best_value)
            else:
                success = violation < previous
            if (self.best_value is None or violation < previous
                    or violation == previous and value < self.best_value):
                self.best_value, self.best_constraints = value, residuals
        if not adapt:
            return
        if success:
            self.successes += 1
            self.failures = 0
        else:
            self.failures += 1
            self.successes = 0
        if self.successes >= self.success_tolerance:
            self.length = min(self.length_max, 2*self.length)
            self.successes = 0
        elif self.failures >= self.failure_tolerance:
            self.length *= .5
            self.failures = 0
        self.restart_required = self.length < self.length_min


class ConstrainedBayesianSampler(Sampler):
    """Common real-valued constrained observations and deterministic batches."""
    method = None

    def __init__(self, problem, *, seed, initial, population=4, sigma=.1,
                 cbo_initial_points=10, cbo_candidates=2048,
                 cbo_batch_size=4, cbo_mc_samples=128):
        self.settings = constrained_settings(self.method, cbo_initial_points, cbo_candidates,
                                             cbo_batch_size, cbo_mc_samples)
        if getattr(problem, 'variable_type', 'real') != 'real':
            raise ValueError('Constrained BO supports real variables only')
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError('Constrained BO seed must be an integer in [0, 2**32)')
        names = getattr(problem, 'constraint_names', None)
        if (not isinstance(names, (list, tuple)) or not names
                or any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != len(names)):
            raise ValueError('Constrained BO requires declared nonempty problem.constraint_names')
        self.constraint_names = tuple(names)
        self.objective_name = getattr(problem, 'constrained_objective', 'objective')
        self.lib = dependencies()
        self.np, self.torch = self.lib['np'], self.lib['torch']
        np = self.np
        self.problem, self.initial = problem, list(problem.validate_design(initial))
        self.lower = np.asarray(problem.lower_bounds, dtype=float)
        self.span = np.asarray(problem.upper_bounds, dtype=float)-self.lower
        if not np.all(np.isfinite(self.span)) or np.any(self.span <= 0):
            raise ValueError('Constrained BO requires finite nonzero bounds')
        if problem.dimension > self.torch.quasirandom.SobolEngine.MAXDIM:
            raise ValueError('Constrained BO dimension exceeds the Sobol generator limit')
        self.rng = np.random.RandomState(seed)
        self.seen = []
        self.total_valid = 0
        self.restarts = self.generation = 0
        self.generation = 1
        self.pending = None
        self.initialized = False
        self.model = self.objective_model = self.acquisition = None
        self.constraint_models = []
        self.acquisition_fallbacks = 0
        self._reset_local()

    def _make_state(self):
        return SCBOState(self.problem.dimension, self.settings['batch_size']) if self.method == 'scbo' else None

    def _reset_local(self):
        self.x, self.y, self.constraints = [], [], []
        self.constraint_x = {name: [] for name in self.constraint_names}
        self.constraint_y = {name: [] for name in self.constraint_names}
        self.local_attempts = 0
        self.state = self._make_state()
        self.model = self.objective_model = self.acquisition = None
        self.constraint_models = []

    def _parse(self, result):
        if not isinstance(result, dict):
            raise ValueError('Constrained BO feedback must be evaluation dictionaries')
        invalid = (result.get('status') in ('failed', 'penalized')
                   or not result.get('metadata', {}).get('valid_cfd', True))
        constraints = result.get('constraints', {})
        if (not isinstance(constraints, dict)
                or set(constraints)-set(self.constraint_names)
                or any(not _finite(value) for value in constraints.values())):
            raise ValueError('Constrained BO requires finite declared named constraints')
        if not invalid:
            if set(constraints) != set(self.constraint_names):
                raise ValueError('Successful constrained observations must contain every declared constraint')
            if not _finite(result.get('objective')):
                raise ValueError('Constrained BO requires a finite physical scalar objective')
            if not result.get('feasible', True) and _violation(constraints.values()) == 0:
                raise ValueError('Infeasibility must be represented by the declared constraints')
        return not invalid, None if invalid else float(result['objective']), {k: float(v) for k, v in constraints.items()}

    def _record(self, x, observation):
        valid, value, constraints = observation
        point = ((self.np.asarray(x)-self.lower)/self.span).tolist()
        self.seen.append(point)
        self.local_attempts += 1
        for name, residual in constraints.items():
            self.constraint_x[name].append(list(point))
            self.constraint_y[name].append(residual)
        if valid:
            self.x.append(point)
            self.y.append(value)
            self.constraints.append([constraints[name] for name in self.constraint_names])
            self.total_valid += 1

    def initialize(self, x, result):
        if self.initialized or list(x) != self.initial:
            raise ValueError('Initialize constrained BO once with its declared baseline')
        parsed = self._parse(result)
        self._record(self.initial, parsed)
        if self.state is not None and parsed[0]:
            self.state.observe(self.y, self.constraints, adapt=False)
        self.initialized = True

    def _novel(self, candidates, extra=()):
        mask = self.np.ones(len(candidates), dtype=bool)
        for previous in [*self.seen, *extra]:
            mask &= self.np.max(self.np.abs(candidates-previous), axis=1) > 1e-9
        return mask

    def _sobol(self, count):
        engine = self.torch.quasirandom.SobolEngine(self.problem.dimension, scramble=True,
                                                   seed=int(self.rng.randint(2**31)))
        return engine.draw(count, dtype=self.torch.double).cpu().numpy()

    def _initial_batch(self, count):
        selected = []
        for _ in range(100):
            pool = self._sobol(max(8, count*2))
            for point in pool[self._novel(pool, selected)]:
                selected.append(point.tolist())
                if len(selected) == count:
                    return self.np.asarray(selected)
        return self.np.asarray(selected).reshape(-1, self.problem.dimension)

    def _ready(self):
        return (len(self.x) >= 2 and all(len(self.constraint_x[name]) >= 2 for name in self.constraint_names)
                and self.local_attempts >= self.settings['initial_points'])

    @contextmanager
    def _torch_context(self):
        torch, gpytorch = self.torch, self.lib['gpytorch']
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(self.settings['torch_threads'])
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(int(self.rng.randint(2**31)))
                with gpytorch.settings.max_cholesky_size(self.settings['max_cholesky_size']), \
                     gpytorch.settings.max_root_decomposition_size(self.settings['max_root_decomposition_size']):
                    yield
        finally:
            torch.set_num_threads(threads)

    def _gp(self, x, y):
        lib, torch = self.lib, self.torch
        extra = {}
        if self.method in ('scbo', 'furbo'):
            extra = dict(covar_module=lib['ScaleKernel'](lib['MaternKernel'](
                nu=2.5, ard_num_dims=self.problem.dimension,
                lengthscale_constraint=lib['Interval'](*self.settings['lengthscale_bounds']))),
                likelihood=lib['GaussianLikelihood'](noise_constraint=lib['Interval'](*self.settings['noise_bounds'])))
        model = lib['SingleTaskGP'](torch.tensor(x, dtype=torch.double),
            torch.tensor(y, dtype=torch.double).reshape(-1, 1),
            outcome_transform=lib['Standardize'](m=1), **extra)
        mll = lib['ExactMarginalLogLikelihood'](model.likelihood, model)
        lib['fit_gpytorch_mll'](mll, optimizer_kwargs={'options': {'maxiter': self.settings['fit_maxiter']}})
        model.eval()
        return model

    def _fit(self):
        self.objective_model = self._gp(self.x, [-value for value in self.y])
        self.constraint_models = [self._gp(self.constraint_x[name],
            [value-FEASIBILITY_TOLERANCE for value in self.constraint_y[name]])
            for name in self.constraint_names]
        self.model = self.lib['ModelListGP'](self.objective_model, *self.constraint_models)
        self.model.eval()

    def _model_batch(self):
        raise NotImplementedError

    def _state_diagnostics(self):
        if self.state is None:
            return {}
        state = self.state
        return dict(scbo_state=dict(restarts=self.restarts, length=state.length,
            successes=state.successes, failures=state.failures, failure_tolerance=state.failure_tolerance,
            restart_required=state.restart_required, best_value=state.best_value,
            best_constraints=list(state.best_constraints) if state.best_constraints is not None else None))

    @property
    def diagnostics(self):
        result = dict(cbo_method=self.method, cbo_objective_name=self.objective_name,
            cbo_constraint_names=list(self.constraint_names), cbo_attempts=len(self.seen),
            cbo_valid_observations=self.total_valid, cbo_excluded_objectives=len(self.seen)-self.total_valid,
            cbo_local_observations=len(self.x),
            cbo_constraint_observations={name: len(self.constraint_x[name]) for name in self.constraint_names},
            cbo_acquisition_fallbacks=self.acquisition_fallbacks)
        result.update(self._state_diagnostics())
        return result

    def ask(self):
        if not self.initialized or self.pending is not None:
            raise RuntimeError('Initialize constrained BO and tell the complete pending batch before ask')
        if self.state is not None and self.state.restart_required:
            self.restarts += 1
            self._reset_local()
        self._pending_adapt = self._ready()
        if self._pending_adapt:
            with self._torch_context():
                self._fit()
                points = self._model_batch()
        else:
            remaining = max(1, self.settings['initial_points']-self.local_attempts)
            count = min(self.settings['batch_size'], remaining) if self.local_attempts < self.settings['initial_points'] else self.settings['batch_size']
            points = self._initial_batch(count)
        if not len(points):
            self.stop_reason = 'no_new_design_found'
            return []
        designs = self.np.clip(self.lower+self.span*points, self.lower, self.lower+self.span).tolist()
        self.pending = [list(x) for x in designs]
        self.batch_proposal_metadata = [dict(constrained_bo=dict(method=self.method,
            phase='acquisition' if self._pending_adapt else 'initialization',
            batch_size=len(designs), batch_index=index, **self.diagnostics)) for index in range(len(designs))]
        return designs

    def tell(self, designs, results):
        if self.pending is None or designs != self.pending or len(results) != len(designs):
            raise ValueError('Constrained BO feedback must match the complete pending batch')
        parsed = [self._parse(result) for result in results]
        for x, observation in zip(designs, parsed):
            self._record(x, observation)
        if self.state is not None:
            valid = [item for item in parsed if item[0]]
            self.state.observe([item[1] for item in valid],
                [[item[2][name] for name in self.constraint_names] for item in valid],
                adapt=self._pending_adapt)
        self.pending = None
        self.generation += 1


class SCBOSampler(ConstrainedBayesianSampler):
    method = 'scbo'

    def _model_batch(self):
        np, torch = self.np, self.torch
        center = np.asarray(self.x[best_index(self.y, self.constraints)])
        low = np.maximum(0., center-self.state.length/2)
        high = np.minimum(1., center+self.state.length/2)
        perturbations = low+(high-low)*self._sobol(self.settings['candidates'])
        mask = self.rng.random_sample(perturbations.shape) < min(20./self.problem.dimension, 1.)
        empty = np.flatnonzero(~mask.any(axis=1))
        mask[empty, self.rng.randint(self.problem.dimension, size=len(empty))] = True
        points = np.where(mask, perturbations, center)
        points = points[self._novel(points)]
        if not len(points):
            return points
        _, indices = np.unique(points, axis=0, return_index=True)
        points = points[np.sort(indices)]
        self.acquisition = self.lib['ConstrainedMaxPosteriorSampling'](
            model=self.objective_model,
            constraint_model=self.lib['ModelListGP'](*self.constraint_models), replacement=False)
        with torch.no_grad():
            selected = self.acquisition(torch.tensor(points, dtype=torch.double),
                num_samples=min(self.settings['batch_size'], len(points)))
        return selected.detach().cpu().numpy()


class QNoisyConstrainedEISampler(ConstrainedBayesianSampler):
    method = 'qnei'

    def _model_batch(self):
        lib, torch, np = self.lib, self.torch, self.np
        sampler = lib['SobolQMCNormalSampler'](sample_shape=torch.Size([self.settings['mc_samples']]),
                                              seed=int(self.rng.randint(2**31)))
        self.acquisition = lib['qLogNoisyExpectedImprovement'](
            model=self.model, X_baseline=torch.tensor(self.x, dtype=torch.double),
            objective=lib['GenericMCObjective'](lambda samples, X=None: samples[..., 0]),
            constraints=[lambda samples, index=index: samples[..., index]
                         for index in range(1, len(self.constraint_names)+1)],
            sampler=sampler, prune_baseline=False, eta=self.settings['constraint_eta'])
        bounds = torch.tensor([[0.]*self.problem.dimension, [1.]*self.problem.dimension], dtype=torch.double)
        selected, _ = lib['optimize_acqf'](acq_function=self.acquisition, bounds=bounds,
            q=self.settings['batch_size'], num_restarts=min(self.settings['acquisition_restarts'], self.settings['candidates']),
            raw_samples=self.settings['candidates'], sequential=True,
            options={'batch_limit': self.settings['acquisition_batch_limit'],
                     'maxiter': self.settings['acquisition_maxiter']})
        points = selected.detach().cpu().numpy()
        if not np.all(np.isfinite(points)):
            raise RuntimeError('BoTorch returned nonfinite constrained acquisition candidates')
        novel = bool(self._novel(points).all())
        for index, point in enumerate(points):
            novel = novel and bool(self._novel(points[index+1:], [point]).all())
        if not novel:
            self.acquisition_fallbacks += 1
            pool = self._sobol(self.settings['candidates'])
            pool = pool[self._novel(pool)]
            if not len(pool):
                return pool
            selected, _ = lib['optimize_acqf_discrete'](self.acquisition,
                q=min(self.settings['batch_size'], len(pool)), choices=torch.tensor(pool, dtype=torch.double),
                unique=True, max_batch_size=self.settings['acquisition_chunk_size'])
            points = selected.detach().cpu().numpy()
        return np.clip(points, 0., 1.)
