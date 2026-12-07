"""Constitutive membrane modes preserve transported water and explicit identity."""
import contextlib
from dataclasses import replace
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from flowfield.problems.level1_small_continuous.p011 import P011Problem, TaperedConfig
from flowfield.problems.level1_small_continuous.p011.kinetics import kinetic_provenance
from flowfield.problems.level1_small_continuous.p011.metrics import proton_conductivity


class P011ConductivityTests(unittest.TestCase):
    def test_explicit_and_historical_objects_retain_local_hydration(self):
        cfg=TaperedConfig(membrane_conductivity_model='local_hydration')
        self.assertEqual(cfg.membrane_conductivity_model,'local_hydration')
        material=np.array([3,4,5]);temperature=np.full(3,303.)
        hydration=np.array([2.,8.,22.])
        expected=np.array([.7018*math.sqrt(.3**3),3.7852,10.9798*math.sqrt(.3**3)])
        np.testing.assert_allclose(proton_conductivity(material,temperature,hydration,cfg),expected,rtol=2e-15)
        old=SimpleNamespace(ionomer_fraction=.3)
        np.testing.assert_array_equal(proton_conductivity(material,temperature,hydration,old),
                                      proton_conductivity(material,temperature,hydration,cfg))

    def test_saturated_mode_changes_only_pem_conductivity_without_mutating_water(self):
        material=np.array([0,3,4,5,8]);temperature=np.full(5,303.)
        hydration=np.array([0.,2.,8.,22.,0.]);saved=hydration.copy()
        local=proton_conductivity(material,temperature,hydration,TaperedConfig(membrane_conductivity_model='local_hydration'))
        saturated=proton_conductivity(material,temperature,hydration,
            TaperedConfig(membrane_conductivity_model='saturated_vapor'))
        # Springer conductivity at unit vapor activity is 6.8701417 S/m at
        # 303 K, independently of the water transported in the PEM cell.
        self.assertAlmostEqual(saturated[2],6.8701417,places=13)
        np.testing.assert_array_equal(saturated[[0,1,3,4]],local[[0,1,3,4]])
        np.testing.assert_array_equal(hydration,saved)
        hydration[2]=22.
        self.assertEqual(proton_conductivity(material,temperature,hydration,
            TaperedConfig(membrane_conductivity_model='saturated_vapor'))[2],saturated[2])

    def test_saturated_conductivity_retains_temperature_response(self):
        cfg=TaperedConfig(membrane_conductivity_model='saturated_vapor')
        sigma=proton_conductivity([4,4],[303.,353.15],[2.,22.],cfg)
        self.assertGreater(sigma[1],sigma[0])
        self.assertAlmostEqual(sigma[1]/sigma[0],math.exp(1268*(1/303.-1/353.15)),places=14)
        # When the local water content is saturated, both closures coincide.
        np.testing.assert_array_equal(proton_conductivity([4],[343.14],[14.003],cfg),
            proton_conductivity([4],[343.14],[14.003],TaperedConfig()))

    def test_mode_is_validated_serialized_and_changes_identity(self):
        default=TaperedConfig(membrane_conductivity_model='local_hydration');saturated=replace(default,membrane_conductivity_model='saturated_vapor')
        restored=TaperedConfig(**json.loads(json.dumps(saturated.to_dict())))
        self.assertEqual(restored,saturated)
        self.assertEqual(restored.fingerprint,saturated.fingerprint)
        self.assertNotEqual(default.fingerprint,saturated.fingerprint)
        for value in ('fixed',None,True,0,''):
            with self.subTest(value=value),self.assertRaisesRegex(ValueError,'conductivity model'):
                TaperedConfig(membrane_conductivity_model=value)
        with self.assertRaisesRegex(ValueError,'conductivity model'):
            proton_conductivity([4],[303.],[14.],SimpleNamespace(
                membrane_conductivity_model='invalid',ionomer_fraction=.3))

    def test_case_records_mode_and_preserves_initial_water_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);local=P011Problem();saturated=P011Problem(config=TaperedConfig(
                membrane_conductivity_model='saturated_vapor'))
            first=local.write_case(local.initial_design(),root/'local')
            second=saturated.write_case(saturated.initial_design(),root/'saturated')
            self.assertEqual((first/'0/lambda').read_bytes(),(second/'0/lambda').read_bytes())
            self.assertIn('membrane_conductivity_model saturated_vapor;',
                          (second/'constant/modelProperties').read_text())
            manifest=json.loads((second/'case.json').read_text())
            self.assertEqual(manifest['config']['membrane_conductivity_model'],'saturated_vapor')
            self.assertEqual(manifest['config']['porous_mobility_model'],'darcy_superficial')
            self.assertEqual(manifest['porous_transport']['mobility_model'],'darcy_superficial')
            self.assertIn('momentum_interpolation_model physical_diagonal;',
                          (second/'constant/modelProperties').read_text())
            self.assertEqual(manifest['momentum_interpolation']['model'],'physical_diagonal')
            provenance=manifest['kinetic_model']['membrane_conductivity']
            self.assertEqual(provenance['model'],'saturated_vapor')
            self.assertIn('transported lambda',provenance['saturated_vapor_interpretation'])
            self.assertFalse(manifest['paper_validated'])
        old=TaperedConfig().to_dict();old.pop('membrane_conductivity_model')
        self.assertEqual(kinetic_provenance(SimpleNamespace(**old))['membrane_conductivity']['model'],
                         'local_hydration')

    def test_benchmark_default_and_json_mode_use_the_same_config_path(self):
        from flowfield.benchmarking.runner import main
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'config.json'
            path.write_text(json.dumps({'membrane_conductivity_model':'saturated_vapor'}))
            for arguments,expected in (([],'saturated_vapor'),(['--config',str(path)],'saturated_vapor')):
                stream=io.StringIO()
                with patch.object(P011Problem,'preflight',side_effect=AssertionError('CFD forbidden')):
                    with contextlib.redirect_stdout(stream):
                        code=main(['--problem','P011','--regime','single','--optimizers','random',
                                   '--seeds','42','--budget','1','--dry-run','--output',str(root/'unused'),
                                   *arguments])
                self.assertEqual(code,0)
                instance=json.loads(stream.getvalue())['instances'][0]
                self.assertEqual(instance['config']['membrane_conductivity_model'],expected)
                self.assertEqual(instance['config']['porous_mobility_model'],'darcy_superficial')
                self.assertEqual(instance['config_sha256'],TaperedConfig(
                    membrane_conductivity_model=expected).fingerprint)
            self.assertFalse((root/'unused').exists())


if __name__=='__main__':
    unittest.main()
