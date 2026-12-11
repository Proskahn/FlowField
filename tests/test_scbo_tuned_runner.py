"""Tuned SCBO controls through counted initialization, execution and replay.

Only synthetic objectives and P003 geometry are evaluated; no CFD is run.
"""

import json
from pathlib import Path
import tempfile
import unittest

from flowfield.optimization import optimize
from flowfield.optimization.state import ResumeError
from test_local_initialization_runner import AVAILABLE, OPTIONS, SyntheticP003


TUNING = dict(scbo_length_initial=.02, scbo_length_min=.0001,
              scbo_length_max=.08, scbo_failure_tolerance=3)


class ConstantObjectiveP003(SyntheticP003):
    def evaluate_raw(self, x):
        result = super().evaluate_raw(x)
        result['objective'] = -.2
        return result


@unittest.skipUnless(AVAILABLE, 'optional optimizer dependencies unavailable')
class TunedSCBORunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_scbo(self, problem, name, **options):
        return optimize(problem, optimizer='scbo', output=self.root/name,
                        **(dict(OPTIONS, budget=15) | TUNING | options))

    def rows(self, name):
        return [json.loads(line) for line in (self.root/name/'evaluations.jsonl').read_text().splitlines()]

    def test_tuned_sres_and_scbo_keep_identical_full_dimensional_initialization(self):
        sres, scbo = SyntheticP003(full_dimension=True), SyntheticP003(full_dimension=True)
        common = dict(OPTIONS, initialization_points=10, cbo_initial_points=10, budget=10)
        optimize(sres, optimizer='sres', output=self.root/'sres', **common)
        optimize(scbo, optimizer='scbo', output=self.root/'scbo', **common, **TUNING)
        self.assertEqual(len(scbo.calls), 10)
        self.assertEqual(sres.calls, scbo.calls)
        for name in ('sres', 'scbo'):
            manifest = json.loads((self.root/name/'experiment.json').read_text())
            self.assertEqual(manifest['candidate_repair_policy'], 'none')
        settings = json.loads((self.root/'scbo/experiment.json').read_text())['optimizer_settings']
        for key, value in TUNING.items():
            self.assertEqual(settings[key.removeprefix('scbo_')], value)

    def test_contraction_and_partial_batch_survive_extension_and_interruption(self):
        reference = ConstantObjectiveP003()
        expected = self.run_scbo(reference, 'reference')
        self.assertEqual(expected['attempts'], 15)
        self.assertEqual(expected['complete_generations'], 5)
        self.assertEqual(expected['partial_generation_evaluations'], 1)
        self.assertEqual(expected['scbo_state']['length'], .01)
        self.assertEqual(expected['scbo_state']['failures'], 2)
        self.assertEqual(expected['scbo_state']['failure_tolerance'], 3)
        self.assertEqual(expected['scbo_state']['restarts'], 0)
        rows = self.rows('reference')
        self.assertEqual(rows[9]['proposal']['constrained_bo']['scbo_state']['length'], .02)
        self.assertEqual(rows[10]['proposal']['constrained_bo']['scbo_state']['length'], .01)

        before, after = ConstantObjectiveP003(), ConstantObjectiveP003()
        self.run_scbo(before, 'extend', budget=9)
        prefix = (self.root/'extend/evaluations.jsonl').read_bytes()
        actual = self.run_scbo(after, 'extend', resume=True, extend_budget=15)
        self.assertEqual(before.calls+after.calls, reference.calls)
        self.assertEqual(len(after.calls), 6)
        self.assertEqual(actual['scbo_state'], expected['scbo_state'])
        self.assertTrue((self.root/'extend/evaluations.jsonl').read_bytes().startswith(prefix))

        before, after = ConstantObjectiveP003(), ConstantObjectiveP003()
        def progress(problem, index, budget, status):
            if index == 10 and status == 'ok':
                raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.run_scbo(before, 'interrupt', progress=progress)
        actual = self.run_scbo(after, 'interrupt', resume=True)
        self.assertEqual(before.calls+after.calls, reference.calls)
        self.assertEqual(len(after.calls), 5)
        self.assertEqual(actual['scbo_state'], expected['scbo_state'])

    def test_all_tuning_changes_are_rejected_before_resumed_evaluation(self):
        self.run_scbo(ConstantObjectiveP003(), 'saved', budget=3)
        for changed in (dict(scbo_length_initial=.01), dict(scbo_length_min=.00005),
                        dict(scbo_length_max=.04), dict(scbo_failure_tolerance=4)):
            problem = ConstantObjectiveP003()
            with self.subTest(changed=changed), self.assertRaisesRegex(ResumeError, 'optimizer_settings'):
                self.run_scbo(problem, 'saved', resume=True, extend_budget=15, **changed)
            self.assertEqual(problem.calls, [])

    def test_controls_for_other_optimizers_fail_before_creating_output(self):
        problem = ConstantObjectiveP003()
        with self.assertRaises(ValueError):
            optimize(problem, optimizer='sres', output=self.root/'bad', **OPTIONS, **TUNING)
        self.assertEqual(problem.calls, [])
        self.assertFalse((self.root/'bad').exists())


if __name__ == '__main__':
    unittest.main()
