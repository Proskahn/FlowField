"""Closure selection must be explicit and cannot reuse a prior model revision."""
import contextlib
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from flowfield import create_problem
from flowfield.config import load_config
from flowfield.evaluation import CaseEvaluator
from flowfield.problems.level1_small_continuous.p011 import P011Problem, TaperedConfig
from flowfield.problems.level1_small_continuous.p011.config import MODEL_REVISION


FRAME_DEFAULTS = dict(gas_velocity_frame='mass_average',
                      momentum_mass_transfer_model='comoving',
                      sensible_heat_model='species_total_flux')
LEGACY_FRAME = dict(gas_velocity_frame='molar_average',
                   momentum_mass_transfer_model='zero_velocity',
                   sensible_heat_model='legacy_bulk')


class P011ClosureConfigTests(unittest.TestCase):
    def test_source_informed_defaults_match_frozen_snapshot_and_legacy_is_fully_pinned(self):
        root=Path(__file__).resolve().parents[1]
        default=TaperedConfig()
        path=root/'benchmarks/P011/configs/v11/default.json'
        self.assertEqual(load_config(TaperedConfig,path),default)
        self.assertEqual(create_problem('P011').config,default)
        self.assertEqual(default.transfer_coefficient,1.)
        for electrode in ('anode','cathode'):
            for branch in ('oxidation','reduction'):
                self.assertEqual(getattr(default,f'{electrode}_{branch}_transfer_coefficient'),1.)
        self.assertEqual((default.anode_concentration_exponent,default.cathode_concentration_exponent),(.5,1.))
        self.assertEqual(default.cl_porosity,.3)
        self.assertEqual((default.activation_energy_anode,default.activation_energy_cathode),(0.,0.))
        self.assertEqual(default.open_circuit_voltage,1.18)
        self.assertEqual(default.membrane_conductivity_model,'saturated_vapor')
        self.assertEqual(default.water_transport_model,'conservative_multiphase')
        self.assertEqual(default.momentum_interpolation_model,'physical_diagonal')
        for key,value in FRAME_DEFAULTS.items():
            self.assertEqual(getattr(default,key),value)
        self.assertEqual(default.velocity_relaxation,.5)
        self.assertEqual(TaperedConfig(**default.to_dict()),default)
        legacy_path=root/'benchmarks/P011/configs/legacy-v6-default.json'
        values=json.loads(legacy_path.read_text())
        self.assertEqual(set(values),set(default.to_dict()))
        legacy=load_config(TaperedConfig,legacy_path)
        self.assertEqual(legacy.transfer_coefficient,.5)
        self.assertEqual((legacy.anode_concentration_exponent,legacy.cathode_concentration_exponent),(1.,1.))
        self.assertEqual(legacy.cl_porosity,.4)
        self.assertEqual((legacy.activation_energy_anode,legacy.activation_energy_cathode),(20000.,66000.))
        self.assertEqual(legacy.porous_mobility_model,'legacy_porosity_squared')
        self.assertEqual(legacy.membrane_conductivity_model,'local_hydration')
        self.assertEqual(legacy.momentum_interpolation_model,'legacy_relaxed')
        for key,value in LEGACY_FRAME.items():
            self.assertEqual(getattr(legacy,key),value)
        self.assertNotEqual(default.fingerprint,legacy.fingerprint)

    def test_fresh_problem_cli_optimizer_cli_and_benchmark_share_defaults(self):
        from flowfield.problems.level1_small_continuous.p011.cli import main as problem_cli
        from flowfield.optimization.cli import main as optimize_cli
        from flowfield.benchmarking.runner import main as benchmark_cli
        expected=TaperedConfig().to_dict()
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream):
            self.assertEqual(problem_cli(['kinetics']),0)
        self.assertEqual(json.loads(stream.getvalue())['config'],expected)
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'unused'
            stream=io.StringIO()
            with contextlib.redirect_stdout(stream):
                self.assertEqual(benchmark_cli(['--problem','P011','--optimizers','random',
                    '--seeds','42','--budget','1','--dry-run','--output',str(output)]),0)
            self.assertEqual(json.loads(stream.getvalue())['instances'][0]['config'],expected)
            with patch('flowfield.optimization.cli.create_problem',wraps=create_problem) as factory:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(optimize_cli(['--problem','P011','--optimizer','random',
                        '--budget','1','--dry-run','--output',str(output)]),0)
            factory.assert_called_once()
            self.assertEqual(factory.call_args.kwargs['config'].to_dict(),expected)
            self.assertFalse(output.exists())

    def test_corrected_darcy_default_and_explicit_legacy_are_distinct(self):
        default=TaperedConfig()
        self.assertEqual(MODEL_REVISION,'tapered-pemfc-two-phase-v11')
        self.assertEqual(default.porous_mobility_model,'darcy_superficial')
        legacy=replace(default,porous_mobility_model='legacy_porosity_squared')
        restored=TaperedConfig(**json.loads(json.dumps(legacy.to_dict())))
        self.assertEqual(restored,legacy)
        self.assertEqual(restored.fingerprint,legacy.fingerprint)
        self.assertNotEqual(default.fingerprint,legacy.fingerprint)
        self.assertNotEqual(P011Problem(config=default).ioh_name,P011Problem(config=legacy).ioh_name)
        for value in ('intrinsic',None,True,0,''):
            with self.subTest(value=value),self.assertRaisesRegex(ValueError,'porous mobility model'):
                TaperedConfig(porous_mobility_model=value)

    def test_old_case_revision_is_rejected_even_with_other_current_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            problem=P011Problem()
            case=problem.write_case(problem.initial_design(),Path(tmp)/'case')
            manifest=json.loads((case/'case.json').read_text())
            for revision in ('tapered-pemfc-two-phase-v6', 'tapered-pemfc-two-phase-v9',
                             'tapered-pemfc-two-phase-v9-graded-probe',
                             'tapered-pemfc-two-phase-v10'):
                manifest['model_revision']=revision
                (case/'case.json').write_text(json.dumps(manifest))
                with self.subTest(revision=revision),self.assertRaisesRegex(ValueError,'Invalid P011 manifest'):
                    CaseEvaluator(problem.case_definition)._load_case(case)

    def test_frame_correction_changes_only_three_closures_from_frozen_v10(self):
        root=Path(__file__).resolve().parents[1]
        configs=root/'benchmarks/P011/configs'
        previous=json.loads((configs/'v10/default.json').read_text())
        self.assertEqual(previous,json.loads((configs/'v9/default.json').read_text()))
        current=TaperedConfig()
        self.assertEqual(current.to_dict(),dict(previous,**FRAME_DEFAULTS))
        bridge_path=configs/'v11/v10-physics-legacy-frame.json'
        bridge_values=json.loads(bridge_path.read_text())
        self.assertEqual(bridge_values,dict(previous,**LEGACY_FRAME))
        self.assertEqual({key for key,value in current.to_dict().items()
                          if bridge_values[key]!=value},set(FRAME_DEFAULTS))
        bridge=load_config(TaperedConfig,bridge_path)
        self.assertEqual(bridge,replace(current,**LEGACY_FRAME))
        self.assertNotEqual(current.fingerprint,bridge.fingerprint)
        self.assertNotEqual(P011Problem(config=current).ioh_name,P011Problem(config=bridge).ioh_name)
        previous_fingerprint=hashlib.sha256(json.dumps(
            dict(revision='tapered-pemfc-two-phase-v10',config=previous),
            sort_keys=True,allow_nan=False).encode()).hexdigest()
        self.assertNotEqual(current.fingerprint,previous_fingerprint)
        self.assertNotEqual(bridge.fingerprint,previous_fingerprint)

    def test_frame_modes_validate_roundtrip_and_change_instance_identity(self):
        default=TaperedConfig()
        error_messages=dict(gas_velocity_frame='gas velocity frame',
                            momentum_mass_transfer_model='momentum mass-transfer model',
                            sensible_heat_model='sensible heat model')
        for key,value in LEGACY_FRAME.items():
            with self.subTest(field=key):
                changed=replace(default,**{key:value})
                self.assertEqual(TaperedConfig(**json.loads(json.dumps(changed.to_dict()))),changed)
                self.assertNotEqual(default.fingerprint,changed.fingerprint)
                self.assertNotEqual(P011Problem(config=default).ioh_name,P011Problem(config=changed).ioh_name)
            for invalid in (None,True,0,'','unknown'):
                with self.subTest(field=key,value=invalid),self.assertRaisesRegex(ValueError,error_messages[key]):
                    TaperedConfig(**{key:invalid})

    def test_benchmark_json_keeps_explicit_legacy_mode(self):
        from flowfield.benchmarking.runner import main
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);config=root/'legacy.json'
            config.write_text(json.dumps({'porous_mobility_model':'legacy_porosity_squared'}))
            stream=io.StringIO()
            with contextlib.redirect_stdout(stream):
                self.assertEqual(main(['--problem','P011','--optimizers','random','--seeds','42',
                    '--budget','1','--config',str(config),'--dry-run','--output',str(root/'unused')]),0)
            instance=json.loads(stream.getvalue())['instances'][0]
            self.assertEqual(instance['config']['porous_mobility_model'],'legacy_porosity_squared')
            self.assertEqual(instance['config_sha256'],TaperedConfig(
                porous_mobility_model='legacy_porosity_squared').fingerprint)
            self.assertIn('two-phase-v11',instance['instance'])
            self.assertFalse((root/'unused').exists())

    def test_benchmark_timeout_defaults_and_explicit_override(self):
        from flowfield.benchmarking.runner import main
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'unused'
            for problem,arguments,expected in (
                    ('P011',[],14400),('P002',[],1800),
                    ('P011',['--timeout','123'],123),('P002',['--timeout','123'],123)):
                with self.subTest(problem=problem,arguments=arguments):
                    stream=io.StringIO()
                    with contextlib.redirect_stdout(stream):
                        self.assertEqual(main(['--problem',problem,'--optimizers','random',
                            '--seeds','42','--budget','1','--dry-run','--output',str(output),*arguments]),0)
                    instance=json.loads(stream.getvalue())['instances'][0]
                    self.assertEqual(instance['runtime']['timeout_s'],expected)
            self.assertFalse(output.exists())

    def test_channel_mobility_uses_physical_diagonal_independently_of_relaxation(self):
        import numpy as np
        from flowfield.problems.level1_small_continuous.p011.metrics import channel_liquid_base_mobility
        # Two cells have V/A_p=0.05; mu_g/mu_l=0.05. Neither physical
        # coefficient can depend on the predictor's numerical relaxation.
        volume=np.array([.1,.2]);diagonal=np.array([2.,4.]);expected=np.full(2,.0025)
        for alpha in (.25,.35,.5):
            config=TaperedConfig(velocity_relaxation=alpha)
            physical=channel_liquid_base_mobility(volume,diagonal,2e-5,4e-4,config)
            np.testing.assert_allclose(physical,expected,rtol=2e-15,atol=0.)
            legacy=replace(config,momentum_interpolation_model='legacy_relaxed')
            old=SimpleNamespace(velocity_relaxation=alpha)
            np.testing.assert_allclose(channel_liquid_base_mobility(volume,diagonal,2e-5,4e-4,legacy),
                                       alpha*expected,rtol=2e-15,atol=0.)
            np.testing.assert_array_equal(channel_liquid_base_mobility(volume,diagonal,2e-5,4e-4,legacy),
                                          channel_liquid_base_mobility(volume,diagonal,2e-5,4e-4,old))

    def test_momentum_mode_validation_roundtrip_and_historical_presets(self):
        from flowfield.problems.level1_small_continuous.p011.metrics import channel_liquid_base_mobility
        default=TaperedConfig();legacy=replace(default,momentum_interpolation_model='legacy_relaxed')
        self.assertEqual(TaperedConfig(**json.loads(json.dumps(legacy.to_dict()))),legacy)
        self.assertNotEqual(default.fingerprint,legacy.fingerprint)
        for value in ('relaxed',None,True,0,''):
            with self.subTest(value=value),self.assertRaisesRegex(ValueError,'momentum interpolation model'):
                TaperedConfig(momentum_interpolation_model=value)
        with self.assertRaisesRegex(ValueError,'momentum interpolation model'):
            channel_liquid_base_mobility(1.,1.,1.,1.,SimpleNamespace(momentum_interpolation_model='bad'))
        root=Path(__file__).resolve().parents[1]/'benchmarks/P011/configs'
        for name in ('legacy-v6-default.json','li2026-xia2021-constant-j0.json','li2026-xia2021-assumed-arrhenius.json'):
            config=load_config(TaperedConfig,root/name)
            self.assertEqual(set(json.loads((root/name).read_text())),set(default.to_dict()))
            self.assertEqual(config.momentum_interpolation_model,'legacy_relaxed')
            for key,value in LEGACY_FRAME.items():
                self.assertEqual(getattr(config,key),value)


if __name__=='__main__':
    unittest.main()
