"""Shared counted initialization through execution, planning, and journal replay.

P003 geometry is real; every objective evaluation is synthetic, never CFD.
"""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from flowfield import P003Problem, TopologyConfig
from flowfield.optimization import main, optimize
from flowfield.optimization.initialization import initial_designs, initialization_settings
from flowfield.optimization.state import ResumeError
from flowfield.runtime import SimulationError


METHODS = ('scbo', 'qnei', 'furbo', 'alcmaes', 'sres')
AVAILABLE = all(importlib.util.find_spec(name) for name in ('numpy', 'torch', 'botorch', 'cma'))
OPTIONS = dict(initialization='p003-local', initialization_points=4,
               initialization_radius=.003, initialization_offset=.001,
               cbo_initial_points=4, cbo_candidates=16, cbo_batch_size=2, cbo_mc_samples=16,
               population=4, sigma=.003, with_ioh=False, seed=42)


class SyntheticP003(P003Problem):
    def __init__(self, *, full_dimension=False, failures=()):
        config = None if full_dimension else TopologyConfig(
            design_nx=2, design_ny=2, design_mapping='bilinear_cell_filter_v1')
        super().__init__(config=config)
        self.calls, self.failures = [], failures

    def preflight(self):
        pass

    def evaluate_raw(self, x):
        self.calls.append(list(x))
        if len(self.calls) in self.failures:
            raise SimulationError('Synthetic failed solve')
        target = self.initial_design()[0]
        value = sum((v-target*(.95+.1*(i % 3)))**2 for i, v in enumerate(x))/len(x)/1e-6
        return dict(status='ok', objective=value,
                    constraints={'channel_volume': self.decode(x)['volume_fraction']-.5},
                    metadata={'valid_cfd': True, 'synthetic_only': True})


@unittest.skipUnless(AVAILABLE, 'optional optimizer dependencies unavailable')
class LocalInitializationRunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_problem(self, problem, name, method, **options):
        return optimize(problem, optimizer=method, output=self.root/name,
                        **(dict(OPTIONS, budget=9) | options))

    def rows(self, name):
        return [json.loads(line) for line in (self.root/name/'evaluations.jsonl').read_text().splitlines()]

    def test_all_methods_evaluate_identical_full_dimensional_ten_point_prefix(self):
        expected = None
        for method in METHODS:
            with self.subTest(method=method):
                problem = SyntheticP003(full_dimension=True)
                settings = initialization_settings(problem, method, initialization='p003-local')
                designs = initial_designs(problem, problem.initial_design(), seed=42, settings=settings)
                summary = self.run_problem(problem, method, method, budget=10,
                                           initialization_points=10, cbo_initial_points=10)
                rows = self.rows(method)
                self.assertEqual(problem.calls, designs)
                if expected is not None:
                    self.assertEqual(problem.calls, expected)
                expected = problem.calls
                self.assertEqual(summary['attempts'], 10)
                self.assertEqual(summary['initialization_evaluations'], 10)
                self.assertTrue(summary['initialization_complete'])
                self.assertEqual(summary['complete_generations'], 0)
                self.assertEqual([r['phase'] for r in rows], ['baseline']+['initialization']*9)
                self.assertTrue(any(r['feasible'] for r in rows[1:]))
                self.assertTrue(any(not r['feasible'] for r in rows[1:]))
                manifest = json.loads((self.root/method/'experiment.json').read_text())
                self.assertEqual(manifest['optimizer_settings']['shared_initialization'], settings)
                self.assertEqual(manifest['candidate_repair_policy'], 'none')

    def test_strict_budget_and_generations_during_and_after_initialization(self):
        for method in METHODS:
            for budget in (1, 3, 4, 5, 8):
                with self.subTest(method=method, budget=budget):
                    problem = SyntheticP003()
                    name = f'{method}-{budget}'
                    summary = self.run_problem(problem, name, method, budget=budget)
                    self.assertEqual(len(problem.calls), budget)
                    self.assertEqual(summary['initialization_evaluations'], min(budget, 4))
                    self.assertEqual(summary['initialization_complete'], budget >= 4)
                    batch_size = 2 if method in ('scbo', 'qnei', 'furbo') else 4
                    complete, partial = divmod(max(0, budget-4), batch_size)
                    self.assertEqual(summary['complete_generations'], complete)
                    self.assertEqual(summary['partial_generation_evaluations'], partial)
                    self.assertEqual(summary['stop_reason'], 'evaluation_budget')
                    feasible = [r['objective'] for r in self.rows(name) if r['valid'] and r['feasible']]
                    self.assertEqual(summary['best_objective'], min(feasible) if feasible else None)

    def test_interruption_and_extension_reproduce_initial_and_native_proposals(self):
        for method in METHODS:
            reference = SyntheticP003()
            self.run_problem(reference, method+'-reference', method)
            for stop in (3, 6):
                with self.subTest(method=method, stop=stop):
                    name = f'{method}-extend-{stop}'
                    before, after = SyntheticP003(), SyntheticP003()
                    self.run_problem(before, name, method, budget=stop)
                    prefix = (self.root/name/'evaluations.jsonl').read_bytes()
                    self.run_problem(after, name, method, resume=True, extend_budget=9)
                    self.assertEqual(before.calls+after.calls, reference.calls)
                    self.assertTrue((self.root/name/'evaluations.jsonl').read_bytes().startswith(prefix))
                    name = f'{method}-interrupt-{stop}'
                    before, after = SyntheticP003(), SyntheticP003()
                    def progress(problem, index, budget, status):
                        if index == stop and status == 'ok':
                            raise KeyboardInterrupt()
                    with self.assertRaises(KeyboardInterrupt):
                        self.run_problem(before, name, method, progress=progress)
                    self.run_problem(after, name, method, resume=True)
                    self.assertEqual(before.calls+after.calls, reference.calls)

    def test_failed_initial_attempts_are_counted_and_never_reevaluated(self):
        for method in METHODS:
            with self.subTest(method=method):
                problem = SyntheticP003(failures=(2,))
                summary = self.run_problem(problem, method, method, budget=8, failure_penalty=1e6)
                rows = self.rows(method)
                self.assertEqual(len(problem.calls), 8)
                self.assertEqual(summary['failed_evaluations'], 1)
                self.assertEqual(rows[1]['phase'], 'initialization')
                self.assertFalse(rows[1]['valid'])
                self.assertEqual(rows[1]['result']['constraints'], {})
                self.assertEqual(sum(r['x'] == rows[1]['x'] for r in rows), 1)

    def test_changed_initialization_is_rejected_before_further_evaluation(self):
        for method in METHODS:
            problem = SyntheticP003()
            self.run_problem(problem, method, method, budget=3)
            for options in (dict(initialization_radius=.002), dict(initialization_offset=.0005),
                            dict(initialization_points=5, cbo_initial_points=5)):
                after = SyntheticP003()
                with self.subTest(method=method, options=options), self.assertRaises(ResumeError):
                    self.run_problem(after, method, method, budget=3, resume=True, **options)
                self.assertEqual(after.calls, [])

    def test_cli_resume_restores_local_controls(self):
        output = self.root/'cli'
        before, after = SyntheticP003(), SyntheticP003()
        with patch('flowfield.optimization.cli._make_problem', return_value=before), \
                patch('flowfield.optimization.cli.Runtime.resolve', return_value={}), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(['--problem', 'P003', '--optimizer', 'sres', '--budget', '3',
                '--initialization', 'p003-local', '--initialization-points', '4',
                '--initialization-radius', '.002', '--initialization-offset', '.0005',
                '--sigma', '.003', '--output', str(output)]), 0)
        with patch('flowfield.optimization.cli._make_problem', return_value=after), \
                patch('flowfield.optimization.cli.Runtime.resolve', return_value={}), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(['--resume', '--extend-budget', '9', '--output', str(output)]), 0)
        reference = SyntheticP003()
        self.run_problem(reference, 'cli-reference', 'sres', initialization_radius=.002,
                         initialization_offset=.0005)
        self.assertEqual(before.calls+after.calls, reference.calls)


if __name__ == '__main__':
    unittest.main()
