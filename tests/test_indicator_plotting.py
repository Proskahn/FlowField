"""Seed averages of per-run indicators, with real IOHinspector journal analysis."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from flowfield.benchmarking.inspector import _plot, analyze_runs, main


@unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'optional matplotlib unavailable')
class IndicatorPlotTests(unittest.TestCase):
    def report(self, values, regime='multi'):
        return dict(regime=regime, plot_kind='mean-convergence',
                    identity=dict(problem='P003', dimension=500),
                    settings=dict(normalization='none'),
                    runs=[dict(algorithm='NSGA-II', seed=42+i, values=row,
                               evaluations=list(range(1, len(row)+1)))
                          for i, row in enumerate(values)])

    def test_average_keeps_zero_hypervolume_seeds_and_stops_at_shortest_history(self):
        ax = _plot(self.report([[3., 5., 9.], [0., 0.]]), None)
        self.assertEqual(list(ax.lines[0].get_xdata()), [1, 2])
        self.assertEqual(list(ax.lines[0].get_ydata()), [1.5, 2.5])
        self.assertIn('2 seeds', ax.lines[0].get_label())
        self.assertIn('hypervolume', ax.get_ylabel())
        self.assertIn('↑', ax.get_ylabel())
        vertices = ax.collections[0].get_paths()[0].vertices
        band = [y for x, y in vertices if x == 1]
        self.assertAlmostEqual(min(band), 1.5-3/math.sqrt(2))
        self.assertAlmostEqual(max(band), 1.5+3/math.sqrt(2))
        self.assertEqual(max(vertices[:, 0]), 2)

    def test_single_objective_missing_incumbent_does_not_drop_seed(self):
        ax = _plot(self.report([[None, 4., 2.], [8., 6., 3.]], regime='single'), None)
        self.assertTrue(math.isnan(ax.lines[0].get_ydata()[0]))
        self.assertEqual(list(ax.lines[0].get_ydata())[1:], [5., 2.5])
        self.assertIn('↓', ax.get_ylabel())

    def test_default_individual_mode_preserves_each_seed(self):
        report = self.report([[3., 5.], [0., 0.]])
        report.pop('plot_kind')
        ax = _plot(report, None)
        self.assertEqual(len(ax.lines), 2)
        self.assertEqual(list(ax.lines[0].get_ydata()), [3., 5.])
        self.assertEqual(list(ax.lines[1].get_ydata()), [0., 0.])


@unittest.skipUnless(importlib.util.find_spec('iohinspector') and importlib.util.find_spec('matplotlib'),
                     'optional IOHinspector/plot dependencies unavailable')
class MeanIndicatorAnalysisTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def make_run(self, algorithm, seed, vectors):
        folder = self.root/algorithm/str(seed)
        folder.mkdir(parents=True)
        experiment = dict(algorithm=algorithm, seed=seed, problem='P003',
                          problem_name='fixed-config', dimension=500, budget=len(vectors),
                          regime='multi', failure_penalty=None, config={'mesh': 'medium'})
        (folder/'experiment.json').write_text(json.dumps(experiment))
        rows = [dict(evaluation=i, x=[.2], phase='candidate', generation=0,
                     valid=True, feasible=True, objective=float(i), wall_time_s=.5,
                     result=dict(status='ok', objective=float(i),
                                 objectives=dict(zip(('negative_power', 'current_std'), vector)),
                                 constraints={'volume': -.1}))
                for i, vector in enumerate(vectors, 1)]
        (folder/'evaluations.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        return folder

    def test_mean_is_average_of_hypervolumes_not_hypervolume_of_pooled_fronts(self):
        first = self.make_run('NSGA-II', 42, [(1, 3), (1, 1)])
        second = self.make_run('NSGA-II', 43, [(3, 1), (3, 1)])
        before = {p: p.read_bytes() for folder in (first, second) for p in folder.iterdir()}
        with patch('flowfield.registry.create_problem', side_effect=AssertionError('No CFD')):
            report = analyze_runs([first, second], output=self.root/'mean', plot_kind='mean-convergence',
                                  reference_point={'negative_power': 4., 'current_std': 4.})
        self.assertEqual(report['runs'][0]['values'], [3., 9.])
        self.assertEqual(report['runs'][1]['values'], [3., 3.])
        ax = _plot(report, None)
        self.assertEqual(list(ax.lines[0].get_ydata()), [3., 6.])
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        self.assertTrue((self.root/'mean/convergence.png').read_bytes().startswith(b'\x89PNG'))

    def test_cli_four_optimizers_uses_shared_normalization_and_external_legend(self):
        inputs = []
        for algorithm in ('NSGA-II', 'qLogNEHVI', 'qLogNParEGO', 'RandomSearch'):
            for seed, vectors in ((42, [(1, 3), (1, 1)]), (43, [(3, 1), (3, 1)])):
                self.make_run(algorithm, seed, vectors)
            inputs.append(str(self.root/algorithm))
        output = self.root/'analysis'
        with redirect_stdout(io.StringIO()):
            result = main(['--input', *inputs, '--regime', 'multi',
                           '--plot-kind', 'mean-convergence', '--output', str(output)])
        self.assertEqual(result, 0)
        report = json.loads((output/'analysis.json').read_text())
        self.assertEqual(report['plot_kind'], 'mean-convergence')
        self.assertEqual(report['settings']['offset'], {'current_std': 1, 'negative_power': 1})
        self.assertEqual(report['settings']['scale'], {'current_std': 2, 'negative_power': 2})
        ax = _plot(report, None)
        self.assertEqual(len(ax.lines), 4)
        self.assertIn('normalized objectives', ax.get_ylabel())
        ax.figure.canvas.draw()
        renderer = ax.figure.canvas.get_renderer()
        legend = ax.get_legend().get_window_extent(renderer)
        axes = ax.get_window_extent(renderer)
        self.assertLess(legend.y1, axes.y0)
        self.assertGreaterEqual(legend.y0, ax.figure.bbox.y0)

    def test_mean_requires_repeated_seeds_before_creating_output(self):
        folder = self.make_run('NSGA-II', 42, [(1, 3), (1, 1)])
        output = self.root/'invalid'
        with self.assertRaisesRegex(ValueError, 'at least two seeds'):
            analyze_runs(folder, output=output, plot_kind='mean-convergence')
        self.assertFalse(output.exists())
        with self.assertRaisesRegex(ValueError, 'plot_kind'):
            analyze_runs(folder, output=output, plot_kind='unknown')
        self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
