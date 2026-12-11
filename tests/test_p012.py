"""P012 public lifecycle, objective directions and failure behavior."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from flowfield import create_problem, CaseEvaluator
from flowfield.problems.level4_high_dimensional_topology.p012 import P012Problem, TopologyConfig
from flowfield.problems.level4_high_dimensional_topology.p012.metrics import scalarize
from flowfield.optimization import optimize
from flowfield.runtime import SimulationError
from flowfield.stability.runner import make_plan
from flowfield.stability.profiles import stricter


class P012Tests(unittest.TestCase):
    def test_registration_and_published_inputs(self):
        p=create_problem('P012');c=p.config
        self.assertEqual(p.dimension,400)
        self.assertEqual((c.reynolds,c.darcy,c.ramp_q,c.projection_beta),(100.,1e-4,.05,16.))
        self.assertEqual((c.density,c.dynamic_viscosity,c.specific_heat),(983.1,4.699e-4,4179.))
        self.assertEqual(c.weights,(.6,.4))
        self.assertAlmostEqual(c.alpha_max*c.density,469.9)
        self.assertAlmostEqual(c.inlet_speed*c.port_width*c.density/c.dynamic_viscosity,100.)
        self.assertNotEqual(c.fingerprint,replace(c,source_temperature=363.15).fingerprint)
        for key,val in [('geometry','invalid'),('scheme',5),('balance_tolerance',1e-3),
                        ('source_temperature',300),('design_nx',True),('density',float('nan'))]:
            with self.subTest(key=key),self.assertRaises(ValueError):replace(c,**{key:val})

    def test_objective_units_directions_and_fixed_scales(self):
        c=TopologyConfig()
        for scheme in range(1,5):
            c=replace(c,scheme=scheme)
            r=scalarize(c.heat_scale,c.dissipation_scale,.5,c)
            self.assertAlmostEqual(r['objective'],-c.weights[0]+c.weights[1])
            self.assertLess(scalarize(c.heat_scale*2,c.dissipation_scale,.5,c)['objective'],r['objective'])
            self.assertGreater(scalarize(c.heat_scale,c.dissipation_scale*2,.5,c)['objective'],r['objective'])
            self.assertFalse(scalarize(c.heat_scale,c.dissipation_scale,.6,c)['feasible'])
            self.assertEqual(r['objectives']['negative_heat_transfer'],-c.heat_scale)

    def test_cases_are_fresh_pinned_and_decodable(self):
        p=P012Problem()
        with tempfile.TemporaryDirectory() as root:
            case=p.write_case(p.initial_design(),Path(root)/'case')
            CaseEvaluator(p.case_definition)._load_case(case)
            manifest=json.loads((case/'case.json').read_text())
            self.assertFalse(manifest['paper_validated'])
            self.assertEqual(manifest['cells'],1728)
            with self.assertRaises(FileExistsError):p.write_case(p.initial_design(),case)
            (case/'0/T').write_text('changed')
            with self.assertRaisesRegex(ValueError,'Case input changed'):CaseEvaluator(p.case_definition)._load_case(case)

    def test_checker_plan_and_numerical_refinement(self):
        plan=make_plan(['P012'],studies=['repeat','mesh','numerics'])
        self.assertEqual(plan['case_count'],5)
        c=TopologyConfig();s=stricter('P012',c)
        self.assertEqual(s.heat_coefficient,c.heat_coefficient)
        self.assertEqual(s.reynolds,c.reynolds)
        self.assertEqual(s.filter_radius,c.filter_radius)
        self.assertLess(s.balance_tolerance,c.balance_tolerance)

    def test_failed_baseline_cannot_be_hidden_by_optimizer_penalty(self):
        p=P012Problem()
        with tempfile.TemporaryDirectory() as root,patch.object(p,'evaluate_raw',side_effect=SimulationError('unqualified')) as call:
            with self.assertRaisesRegex(SimulationError,'baseline did not qualify'):
                optimize(p,optimizer='random',budget=3,output=Path(root)/'optimization',with_ioh=False,failure_penalty=100)
            self.assertEqual(call.call_count,1)


if __name__=='__main__':unittest.main()
