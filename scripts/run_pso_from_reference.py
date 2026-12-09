#!/usr/bin/env python3
"""Run sequential PSO or DE seeds with saved scalar settings and fresh paths."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from flowfield.optimization import create_sampler, optimize
from flowfield.optimization.runner import _FailurePolicy, _validate_options
from flowfield.registry import create_problem
from flowfield.runtime import Runtime


def reference_manifest(template, seed, problem):
    source = Path(template.format(seed=seed)).expanduser().resolve()
    candidates = (source,) if source.is_file() else (
        source / 'experiment.json', source / problem / 'experiment.json')
    for candidate in candidates:
        if candidate.is_file():
            saved = json.loads(candidate.read_text())
            if not isinstance(saved, dict):
                raise ValueError(f'{candidate}: expected an experiment JSON object')
            return candidate, saved
    raise ValueError(f'No experiment.json found at {source}')


def prepare(args):
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Provide distinct seeds')
    timeout = args.timeout if args.timeout is not None else (14400 if args.problem == 'P011' else 1800)
    runtime = Runtime(backend=args.backend, timeout_s=timeout)
    prepared = []
    destinations = set()
    for seed in args.seeds:
        reference, saved = reference_manifest(args.reference_template, seed, args.problem)
        if saved.get('problem') != args.problem:
            raise ValueError(f'{reference}: reference problem must be {args.problem}')
        multi = saved.get('optimization_mode') == 'multi_objective' or saved.get('strict_multi_objective')
        multi = multi or saved.get('optimizer') in ('nsga2', 'qlognehvi', 'qlognparego')
        if saved.get('regime', 'multi' if multi else 'single') != 'single' or multi:
            raise ValueError(f'{reference}: {args.optimizer.upper()} requires a single-objective reference')
        if not isinstance(saved.get('config'), dict):
            raise ValueError(f'{reference}: missing saved problem configuration')
        if type(saved.get('ioh_enabled')) is not bool:
            raise ValueError(f'{reference}: missing boolean ioh_enabled')
        output = Path(args.output_template.format(seed=seed)).expanduser().resolve()
        if output.exists():
            raise FileExistsError(f'Output must be new: {output}')
        if any(output == other or output in other.parents or other in output.parents for other in destinations):
            raise ValueError(f'Output paths must be distinct and non-nested: {output}')
        ancestor = next(parent for parent in output.parents if parent.exists())
        if not ancestor.is_dir():
            raise ValueError(f'Output parent is not a directory: {ancestor}')
        destinations.add(output)
        options = dict(budget=saved['budget'], seed=seed, population=args.population,
                       initial=saved['initial_design'], failure_penalty=saved.get('failure_penalty'),
                       with_ioh=saved['ioh_enabled'], max_seconds=saved.get('max_seconds_soft'), regime='single')
        _validate_options(options['budget'], seed, args.population, .1,
                          options['failure_penalty'], options['max_seconds'])
        problem = create_problem(args.problem, config=saved['config'], runtime=runtime,
                                 output_root=output / 'cases')
        for key in ('dimension', 'lower_bounds', 'upper_bounds'):
            if saved.get(key) != getattr(problem, key):
                raise ValueError(f'{reference}: saved {key} differs from the current problem')
        problem.validate_design(options['initial'])
        current_name = _FailurePolicy(problem, options['failure_penalty']).ioh_name
        plan = dict(problem=args.problem, optimizer=args.optimizer, seed=seed, reference=str(reference), output=str(output),
                    budget=options['budget'], population=args.population, backend=args.backend,
                    timeout_s=timeout, ioh_enabled=options['with_ioh'],
                    failure_penalty=options['failure_penalty'], max_seconds_soft=options['max_seconds'],
                    reference_problem_name=saved.get('problem_name'), current_problem_name=current_name,
                    identity_matches=saved.get('problem_name') == current_name)
        if not plan['identity_matches']:
            plan['identity_note'] = 'Saved settings are reused with current code; the physical/objective identity differs.'
        prepared.append((problem, output, options, plan))
    return prepared


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--optimizer', choices=('pso', 'de'), default='pso', help='Optimizer to run (default: pso)')
    parser.add_argument('--problem', choices=('P002', 'P003', 'P011'), required=True)
    parser.add_argument('--reference-template', required=True, help='Experiment file, run or suite path; {seed} is expanded')
    parser.add_argument('--output-template', required=True, help='Fresh experiment leaf path; {seed} is expanded')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46])
    parser.add_argument('--population', type=int, default=4)
    parser.add_argument('--backend', choices=('native', 'docker', 'auto'), default='native')
    parser.add_argument('--timeout', type=float, help='Per-command seconds; default P011 14400, otherwise 1800')
    parser.add_argument('--dry-run', action='store_true', help='Validate all references and paths without CFD or files')
    args = parser.parse_args(argv)
    try:
        prepared = prepare(args)
        print(json.dumps(dict(dry_run=args.dry_run, execution='sequential seeds',
                              runs=[entry[3] for entry in prepared]), indent=2), flush=True)
        if args.dry_run:
            return 0
        # Check every setup before spending any seed's evaluation budget.
        for problem, output, options, plan in prepared:
            problem.preflight()
            create_sampler(args.optimizer, problem, seed=options['seed'], initial=options['initial'], population=args.population)
        if any(options['with_ioh'] for _, _, options, _ in prepared):
            from flowfield.benchmarking.ioh import _ioh
            _ioh()
        commands = {command for problem, _, _, _ in prepared for command in problem.case_definition.commands}
        prepared[0][0].runtime.resolve(commands)
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError, ImportError) as exc:
        print(f'run_pso_from_reference: {exc}', file=sys.stderr, flush=True)
        return 1
    failed = False
    for problem, output, options, plan in prepared:
        seed = options['seed']
        def progress(name, index, budget, state):
            print(f'{name} seed={seed}: {index}/{budget} {state}', flush=True)
        try:
            summary = optimize(problem, optimizer=args.optimizer, output=output, progress=progress, **options)
            failed = failed or summary['status'] != 'completed'
            print(json.dumps(dict(seed=seed, output=str(output), summary=summary)), flush=True)
        except Exception as exc:
            failed = True
            summary_file = output / 'summary.json'
            print(json.dumps(dict(seed=seed, output=str(output), status='failed',
                                  error=f'{type(exc).__name__}: {exc}',
                                  summary_file=str(summary_file) if summary_file.is_file() else None)), flush=True)
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
