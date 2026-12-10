"""Optional repair contracts for external problems; P003 does not opt in."""
import importlib.util
import unittest
from unittest.mock import patch

from flowfield import P003Problem
from flowfield.optimization.repair import CandidateRepair, evaluation_repair_settings
from test_random_search import VolumeProblem


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'optional NumPy unavailable')
class CandidateRepairTests(unittest.TestCase):
    def test_p003_candidates_are_unchanged_and_no_repair_is_advertised(self):
        import numpy as np
        problem=P003Problem()
        original=np.full((2,problem.dimension),.8)
        repair=CandidateRepair(problem)
        self.assertIsNone(repair.info)
        self.assertIs(repair.apply(original),original)
        self.assertGreater(problem.decode(original[0])['volume_fraction'],.5)
        for method in ('random','bo','turbo','cmaes','nsga2','pso','de'):
            self.assertEqual(evaluation_repair_settings(problem,method),{})

    def test_external_repair_preserves_feasible_rows_and_input(self):
        import numpy as np
        problem=VolumeProblem();repair=CandidateRepair(problem)
        original=np.array([[.2]*25,[.9]*25]);snapshot=original.copy()
        repaired=repair.apply(original)
        np.testing.assert_array_equal(original,snapshot)
        np.testing.assert_array_equal(repaired[0],original[0])
        self.assertLessEqual(repaired[1].mean(),.5+1e-12)
        np.testing.assert_allclose(repair.apply(repaired),repaired,rtol=0,atol=1e-15)

    def test_external_anchor_and_metadata_preserve_evaluated_coordinates(self):
        import numpy as np
        problem=VolumeProblem();repair=CandidateRepair(problem)
        proposed=np.full((1,25),.9);anchor=np.full(25,.2)
        evaluated=repair.apply(proposed,anchor=anchor)
        self.assertTrue(np.all(evaluated>=anchor))
        self.assertTrue(np.all(evaluated<=proposed))
        metadata=repair.metadata(proposed[0],evaluated[0],anchor=anchor)
        self.assertTrue(metadata['applied'])
        self.assertEqual(metadata['anchor_x'],anchor.tolist())
        self.assertEqual(metadata['proposed_x'],proposed[0].tolist())
        designs,details=repair.prepare_batch(proposed.tolist())
        self.assertTrue(details[0]['applied'])
        self.assertLessEqual(sum(designs[0])/25,.5+1e-12)

    def test_external_repair_rejects_bad_outputs_and_infeasible_baseline(self):
        import numpy as np
        problem=VolumeProblem();repair=CandidateRepair(problem)
        with self.assertRaisesRegex(ValueError,'feasible baseline'):
            repair.check_initial([1.]*25)
        for invalid in ([[0.]],np.full((1,25),float('nan')),np.ones((1,25))):
            with patch.object(problem,'repair_candidates',return_value=invalid):
                with self.assertRaises(ValueError):repair.apply(np.full((1,25),.8))


if __name__=='__main__':unittest.main()
