"""Validate and describe an experiment matrix without executing evaluations."""

from ..problem import CFDProblem
from ..registry import create_problem, list_problems, problem_info
from ..optimization.mobo import MOBO_METHODS, mobo_settings
from ..optimization.constrained import CONSTRAINED_METHODS, constrained_settings, validate_scbo_options
from ..optimization.constrained_evolution import CONSTRAINED_EVOLUTION_METHODS, constrained_evolution_settings
from ..optimization.initialization import initialization_settings, with_initialization_settings


_OPTIMIZER_OPTIONS = {
    'population', 'sigma', 'failure_penalty', 'max_seconds',
    'bo_initial_points', 'bo_candidates', 'turbo_initial_points', 'turbo_candidates',
    'mobo_mc_samples', 'mobo_reference_point',
    'cbo_initial_points', 'cbo_candidates', 'cbo_batch_size', 'cbo_mc_samples',
    'scbo_length_initial', 'scbo_length_min', 'scbo_length_max', 'scbo_failure_tolerance',
    'initialization', 'initialization_points', 'initialization_radius', 'initialization_offset',
}


def plan_benchmark(*, problems, optimizers, seeds, budget, problem_options=None,
                   optimizer_options=None, with_ioh=True, regime=None):
    """Return a JSON-ready plan; no files, preflight, adapters or CFD calls.

    All combinations must be compatible. Problem-owned setup requirements such
    as frozen objective calibration must hold; unavailable problems are never
    silently omitted. Runtime/package availability is checked during execution.
    """
    from ..optimization.registry import list_optimizers, resolve_optimizer, resolve_regime
    from ..optimization.runner import _validate_options
    from ..optimization.bo import bo_settings
    from ..optimization.turbo import turbo_settings

    selections = {}
    for name, values in (('problems', problems), ('optimizers', optimizers), ('seeds', seeds)):
        if isinstance(values, (str, bytes)):
            raise ValueError(f'{name} must be a nonempty sequence without duplicates')
        values = list(values)
        if not values or len(set(values)) != len(values):
            raise ValueError(f'{name} must be a nonempty sequence without duplicates')
        selections[name] = values
    problems, optimizers, seeds = (selections[name] for name in ('problems', 'optimizers', 'seeds'))
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError('Seeds must be integers in [0, 2**32)')
    if type(budget) is not int or budget < 1:
        raise ValueError('budget must be a positive integer')
    if set(problems) - set(list_problems()) or set(optimizers) - set(list_optimizers()):
        raise ValueError('Select registered problem and optimizer IDs')
    regimes = {method: resolve_regime(method, regime) for method in optimizers}
    problem_options = problem_options or {}
    optimizer_options = optimizer_options or {}
    if set(problem_options) - set(problems):
        raise ValueError('problem_options contains unselected problem IDs')
    if set(optimizer_options) - set(optimizers):
        raise ValueError('optimizer_options contains unselected optimizer IDs')
    for optimizer, options in optimizer_options.items():
        if set(options) - _OPTIMIZER_OPTIONS:
            raise ValueError('Optimizer options may only set ' + ', '.join(sorted(_OPTIMIZER_OPTIONS)))
        _validate_options(budget, seeds[0], options.get('population', 4), options.get('sigma', .1),
                          options.get('failure_penalty'), options.get('max_seconds'))
        bo_settings(options.get('bo_initial_points', 5), options.get('bo_candidates', 2048))
        turbo_settings(1, options.get('turbo_initial_points', 5), options.get('turbo_candidates', 512))
        scbo_options = validate_scbo_options(optimizer,
            scbo_length_initial=options.get('scbo_length_initial'), scbo_length_min=options.get('scbo_length_min'),
            scbo_length_max=options.get('scbo_length_max'), scbo_failure_tolerance=options.get('scbo_failure_tolerance'))
        if optimizer in MOBO_METHODS:
            mobo_settings(optimizer,options.get('bo_initial_points',5),options.get('bo_candidates',2048),
                          options.get('mobo_mc_samples',128),options.get('mobo_reference_point'))
        if optimizer in CONSTRAINED_METHODS:
            constrained_settings(optimizer, options.get('cbo_initial_points',10), options.get('cbo_candidates',2048),
                                 options.get('cbo_batch_size',4), options.get('cbo_mc_samples',128), **scbo_options)
    instances = []
    for identifier in problems:
        problem = create_problem(identifier, **problem_options.get(identifier, {}))
        if hasattr(problem, 'validate_optimization'):
            problem.validate_optimization()
        local_optimizer_settings = {}
        for optimizer in optimizers:
            resolve_optimizer(problem, optimizer)
            selected = optimizer_options.get(optimizer, {})
            scbo_options = validate_scbo_options(optimizer,
                scbo_length_initial=selected.get('scbo_length_initial'), scbo_length_min=selected.get('scbo_length_min'),
                scbo_length_max=selected.get('scbo_length_max'), scbo_failure_tolerance=selected.get('scbo_failure_tolerance'))
            initialization = initialization_settings(problem, optimizer,
                initialization=selected.get('initialization', 'native'),
                initialization_points=selected.get('initialization_points', 10),
                initialization_radius=selected.get('initialization_radius', .003),
                initialization_offset=selected.get('initialization_offset', .001),
                population=selected.get('population', 4), cbo_initial_points=selected.get('cbo_initial_points', 10),
                initial=problem.initial_design() if selected.get('initialization', 'native') != 'native' else None)
            if optimizer in CONSTRAINED_EVOLUTION_METHODS:
                settings = constrained_evolution_settings(optimizer, problem, selected.get('population',4), selected.get('sigma',.1))
            elif optimizer in CONSTRAINED_METHODS:
                settings = constrained_settings(optimizer, selected.get('cbo_initial_points',10),
                    selected.get('cbo_candidates',2048), selected.get('cbo_batch_size',4), selected.get('cbo_mc_samples',128),
                    **scbo_options)
            else:
                settings = {}
            if initialization is not None or scbo_options:
                local_optimizer_settings[optimizer] = with_initialization_settings(settings, optimizer, initialization)
        instance = dict(problem=identifier, instance=problem.ioh_name,
                        dimension=problem.dimension,
                        variable_type=getattr(problem, 'variable_type', 'real'),
                        evaluation_kind=problem_info(identifier).evaluation_kind,
                        lower_bounds=problem.lower_bounds, upper_bounds=problem.upper_bounds,
                        initial_design=problem.initial_design())
        if local_optimizer_settings:
            instance['optimizer_settings'] = local_optimizer_settings
        config = getattr(problem, 'config', None)
        if config is not None:
            instance.update(config=config.to_dict(), config_sha256=config.fingerprint)
        if identifier == 'P003':
            from ..problems.level4_high_dimensional_topology.p003.scalability import grid_summary
            instance.update(grid_summary(config))
        if getattr(problem, 'requires_constraint_handling', False):
            instance.update(constraint_handling_required=True, constraint_names=list(problem.constraint_names),
                            candidate_repair=None, constrained_objective=getattr(problem, 'constrained_objective', None))
        native_constrained = [method for method in optimizers
                              if method in (*CONSTRAINED_METHODS, *CONSTRAINED_EVOLUTION_METHODS)]
        objective_field = getattr(problem, 'constrained_objective_field', None)
        if native_constrained and objective_field is not None:
            instance.update(constraint_names=list(problem.constraint_names),
                            constraint_handling_required=bool(getattr(problem, 'requires_constraint_handling', False)),
                            constrained_objective=getattr(problem, 'constrained_objective', None),
                            constrained_objective_field=objective_field,
                            native_constrained_optimizers=native_constrained)
        if isinstance(problem, CFDProblem):
            instance['runtime'] = dict(backend=problem.runtime.backend, image=problem.runtime.image,
                                       timeout_s=problem.runtime.timeout_s)
        instances.append(instance)
    count = len(problems) * len(optimizers) * len(seeds)
    return dict(schema_version=3, problems=problems, optimizers=optimizers, seeds=seeds,
                regime=regime or (next(iter(regimes.values())) if len(set(regimes.values())) == 1 else 'mixed'),
                optimizer_regimes=regimes,
                budget=budget, ioh_enabled=with_ioh, instances=instances,
                optimizer_options=optimizer_options, run_count=count, maximum_attempts=count * budget,
                objective_direction='minimize', constraint_convention='g(x) <= 0',
                budget_policy='Baseline and failed attempts count; saved-result analysis does not evaluate',
                runtime_checked=False)
