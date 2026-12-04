"""Ideal-wet transport is an explicit, conservative constitutive alternative."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from flowfield.problems.level1_small_continuous.p011 import P011Problem,TaperedConfig
from flowfield.problems.level1_small_continuous.p011.config import water_provenance
from flowfield.problems.level1_small_continuous.p011.metrics import (
    F,proton_conductivity,prescribed_water_sources)


class P011WetWaterTests(unittest.TestCase):
    def test_saturated_all_ionomer_retains_phase_fraction_and_temperature_law(self):
        cfg=TaperedConfig(membrane_conductivity_model='saturated_vapor_all_ionomer')
        hydration=np.array([2.,8.,22.]);before=hydration.copy()
        sigma=proton_conductivity([3,4,5],[303.,303.,353.15],hydration,cfg)
        expected=6.8701417*np.array([.3**1.5,1.,.3**1.5*np.exp(1268*(1/303.-1/353.15))])
        np.testing.assert_allclose(sigma,expected,rtol=3e-15)
        np.testing.assert_array_equal(hydration,before)

    def test_crossover_sources_conserve_total_water_with_unequal_cell_volumes(self):
        # Equal/opposite integrated currents, unequal CL volumes and rates.
        mat=np.array([5,4,3,7]);volume=np.array([2.,3.,1.,2.])
        current=np.array([2.,0.,-4.,0.])
        for coefficient in (0.,.2,1.59):
            vapor,membrane=prescribed_water_sources(mat,current,coefficient)
            self.assertAlmostEqual(volume@membrane,0.,places=18)
            np.testing.assert_allclose(vapor+membrane,[0,0,2/F,0],atol=1e-20)
            self.assertAlmostEqual(volume@vapor,2/F,places=18)
            self.assertAlmostEqual(vapor[0],-2*coefficient/F,places=18)
            self.assertAlmostEqual(vapor[2],(2+4*coefficient)/F,places=18)

    def test_modes_are_validated_recorded_and_roundtrip(self):
        default=TaperedConfig()
        self.assertEqual(default.water_transport_model,'conservative_multiphase')
        for coefficient in (0.,.2):
            cfg=replace(default,water_transport_model='prescribed_wet_vapor',
                        net_water_transport_coefficient=coefficient)
            self.assertEqual(TaperedConfig(**json.loads(json.dumps(cfg.to_dict()))),cfg)
            self.assertNotEqual(default.fingerprint,cfg.fingerprint)
            provenance=water_provenance(cfg)
            self.assertEqual(provenance['net_water_transport_coefficient'],coefficient)
            self.assertIn('prescribed lambda',provenance['water_state'])
            self.assertFalse(provenance['paper_validated'])
        for model in ('wet',None,False,1):
            with self.subTest(model=model),self.assertRaisesRegex(ValueError,'water transport model'):
                TaperedConfig(water_transport_model=model)
        for coefficient in (-1.,float('nan'),float('inf'),True):
            with self.subTest(coefficient=coefficient),self.assertRaises(ValueError):
                TaperedConfig(net_water_transport_coefficient=coefficient)
        self.assertEqual(water_provenance(SimpleNamespace())['model'],'conservative_multiphase')

    def test_case_distinguishes_prescribed_state_from_conductivity_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Sub-saturated feed makes a prescribed initial water state
            # distinguishable from conductivity-only initialization.
            base=TaperedConfig(humidity_percent=50.)
            configs=[base,replace(base,membrane_conductivity_model='saturated_vapor_all_ionomer'),
                     replace(base,water_transport_model='prescribed_wet_vapor',
                             net_water_transport_coefficient=0.)]
            cases=[]
            for i,cfg in enumerate(configs):
                problem=P011Problem(config=cfg)
                cases.append(problem.write_case(problem.initial_design(),Path(tmp)/str(i)))
            self.assertEqual((cases[0]/'0/lambda').read_bytes(),(cases[1]/'0/lambda').read_bytes())
            self.assertNotEqual((cases[0]/'0/lambda').read_bytes(),(cases[2]/'0/lambda').read_bytes())
            manifest=json.loads((cases[2]/'case.json').read_text())
            self.assertEqual(manifest['water_model']['model'],'prescribed_wet_vapor')
            self.assertEqual(manifest['water_model']['net_water_transport_coefficient'],0.)
            properties=(cases[2]/'constant/modelProperties').read_text()
            self.assertIn('water_transport_model prescribed_wet_vapor;',properties)
            self.assertIn('net_water_transport_coefficient 0.0;',properties)


if __name__=='__main__':
    unittest.main()
