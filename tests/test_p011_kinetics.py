"""Kinetic conventions and the physical scale of the declared P011 defaults."""
import json
import math
import contextlib
from dataclasses import replace
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from flowfield.problems.level1_small_continuous.p011.config import (
    TaperedConfig, TRANSFER_COEFFICIENT_FIELDS, CONCENTRATION_FIELDS)
from flowfield.problems.level1_small_continuous.p011.kinetics import (
    FARADAY, RGAS, butler_volmer_rate, butler_volmer_slope,
    ideal_cathode_kinetic_diagnostic, transfer_coefficients, concentration_parameters)


class P011KineticsTests(unittest.TestCase):
    def legacy_config(self):
        path=Path(__file__).resolve().parents[1]/'benchmarks/P011/configs/legacy-v6-default.json'
        return TaperedConfig(**json.loads(path.read_text()))

    def test_legacy_value_resolves_all_omitted_branches_and_explicit_values_win(self):
        default = TaperedConfig()
        self.assertTrue(all(getattr(default, field) == 1. for field in TRANSFER_COEFFICIENT_FIELDS))
        config = TaperedConfig(transfer_coefficient=.7,
                              cathode_reduction_transfer_coefficient=1.)
        self.assertEqual(transfer_coefficients(config, 'anode'), (.7, .7))
        self.assertEqual(transfer_coefficients(config, 'cathode'), (.7, 1.))
        old = SimpleNamespace(transfer_coefficient=.6)
        self.assertEqual(transfer_coefficients(old, 'cathode'), (.6, .6))

    def test_effective_coefficients_can_include_electron_number(self):
        config = TaperedConfig(transfer_coefficient=1.,
                              anode_oxidation_transfer_coefficient=2.)
        self.assertEqual(transfer_coefficients(config, 'anode'), (2., 1.))
        self.assertEqual(transfer_coefficients(config, 'cathode'), (1., 1.))

    def test_coefficients_require_positive_finite_numbers(self):
        for field in ('transfer_coefficient', *TRANSFER_COEFFICIENT_FIELDS):
            for value in (0., -1., math.nan, math.inf, -math.inf, True, '0.5'):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    TaperedConfig(**{field: value})

    def test_canonical_json_roundtrip_keeps_explicit_branches_and_fingerprint(self):
        config = TaperedConfig(transfer_coefficient=.6,
                              cathode_reduction_transfer_coefficient=1.)
        recorded = json.loads(json.dumps(config.to_dict(), allow_nan=False))
        self.assertTrue(all(recorded[name] is not None for name in TRANSFER_COEFFICIENT_FIELDS))
        restored = TaperedConfig(**recorded)
        self.assertEqual(restored, config)
        self.assertEqual(restored.fingerprint, config.fingerprint)
        changed = TaperedConfig(**(recorded | {'cathode_reduction_transfer_coefficient': .9}))
        self.assertNotEqual(changed.fingerprint, config.fingerprint)
        # A recorded branch is explicit; the legacy shorthand is only a fallback.
        legacy_only = replace(config, transfer_coefficient=.8)
        self.assertEqual(transfer_coefficients(legacy_only, 'cathode'), (.6, 1.))

    def test_electrode_concentrations_resolve_legacy_and_preserve_explicit_labels(self):
        default = TaperedConfig()
        self.assertEqual(concentration_parameters(default,'anode'),(40.88,.5))
        self.assertEqual(concentration_parameters(default,'cathode'),(40.88,1.))
        # An explicit legacy scalar remains an instruction for BOTH electrodes.
        for order in (1.,.8):
            shared=TaperedConfig(concentration_exponent=order)
            for electrode in ('anode','cathode'):
                self.assertEqual(concentration_parameters(shared,electrode),(40.88,order))
        config = TaperedConfig(reference_concentration=40., concentration_exponent=.8,
                              anode_concentration_exponent=.5,
                              cathode_reference_concentration=56.4)
        self.assertEqual(concentration_parameters(config, 'anode'), (40., .5))
        self.assertEqual(concentration_parameters(config, 'cathode'), (56.4, .8))
        # Source labels are supplied literally, without silently swapping the
        # two molar reference values based on an expected ordering.
        literal = TaperedConfig(anode_reference_concentration=3.39,
                                cathode_reference_concentration=56.4,
                                anode_concentration_exponent=.5,
                                cathode_concentration_exponent=1.)
        self.assertEqual(concentration_parameters(literal, 'anode'), (3.39, .5))
        self.assertEqual(concentration_parameters(literal, 'cathode'), (56.4, 1.))
        old = SimpleNamespace(reference_concentration=17., concentration_exponent=.75)
        self.assertEqual(concentration_parameters(old, 'anode'), (17., .75))
        old.cathode_reference_concentration = None
        old.cathode_concentration_exponent = .5
        self.assertEqual(concentration_parameters(old, 'cathode'), (17., .5))

    def test_concentration_inputs_require_positive_finite_numbers(self):
        for field in ('reference_concentration', 'concentration_exponent', *CONCENTRATION_FIELDS):
            for value in (0., -1., math.nan, math.inf, -math.inf, True, '0.5'):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    TaperedConfig(**{field: value})

    def test_electrode_concentrations_roundtrip_and_change_fingerprint(self):
        config = TaperedConfig(anode_reference_concentration=3.39,
                              cathode_reference_concentration=56.4,
                              anode_concentration_exponent=.5)
        recorded = json.loads(json.dumps(config.to_dict(), allow_nan=False))
        self.assertTrue(all(recorded[name] is not None for name in CONCENTRATION_FIELDS))
        restored = TaperedConfig(**recorded)
        self.assertEqual(restored, config)
        self.assertEqual(restored.fingerprint, config.fingerprint)
        for field in CONCENTRATION_FIELDS:
            changed = TaperedConfig(**(recorded | {field: recorded[field]*1.1}))
            self.assertNotEqual(changed.fingerprint, config.fingerprint)
        legacy_only = replace(config, reference_concentration=1., concentration_exponent=.9)
        self.assertEqual(concentration_parameters(legacy_only, 'anode'), (3.39, .5))
        self.assertEqual(concentration_parameters(legacy_only, 'cathode'), (56.4, 1.))

    def test_zero_activation_energy_is_explicit_constant_exchange_current(self):
        config = TaperedConfig(activation_energy_anode=0., activation_energy_cathode=0.,
                              kinetic_reference_temperature=298.15)
        at_other_reference = replace(config, kinetic_reference_temperature=353.15)
        first = ideal_cathode_kinetic_diagnostic(config)
        second = ideal_cathode_kinetic_diagnostic(at_other_reference)
        self.assertEqual(first['cathode_prefactor_A_m3'], second['cathode_prefactor_A_m3'])
        self.assertEqual(first['power_density_mW_cm2'], second['power_density_mW_cm2'])
        for field in ('activation_energy_anode', 'activation_energy_cathode'):
            for value in (-1., math.nan, math.inf, -math.inf, True, '0'):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    TaperedConfig(**{field: value})

    def test_asymmetric_rate_has_equilibrium_sign_and_strictly_positive_slope(self):
        self.assertEqual(butler_volmer_rate(7., 0., 330., .4, 1.2), 0.)
        points = [-.1, -.02, -1e-14, 0., 1e-14, .02, .1]
        currents = [butler_volmer_rate(7., eta, 330., .4, 1.2) for eta in points]
        self.assertEqual(sorted(currents), currents)
        for eta, current in zip(points, currents):
            self.assertGreater(butler_volmer_slope(7., eta, 330., .4, 1.2), 0.)
            self.assertEqual(math.copysign(1., current), math.copysign(1., eta))
        self.assertNotAlmostEqual(currents[0], -currents[-1])

    def test_near_equilibrium_slope_and_finite_difference_are_consistent(self):
        pref, temperature, oxidation, reduction = 9., 343.14, .3, 1.1
        analytic_zero = pref*(oxidation+reduction)*FARADAY/(RGAS*temperature)
        rate = lambda eta: butler_volmer_rate(pref, eta, temperature, oxidation, reduction)
        self.assertAlmostEqual(rate(1e-18)/1e-18, analytic_zero, places=10)
        for eta in (-.05, .02):
            step = 1e-7
            independent = (rate(eta+step)-rate(eta-step))/(2*step)
            slope = butler_volmer_slope(pref, eta, temperature, oxidation, reduction)
            self.assertAlmostEqual(slope/independent, 1., places=9)

    def test_symmetric_legacy_law_is_preserved(self):
        for eta in (-.78, -.01, 0., .01, .78):
            expected = 2*12.6*math.sinh(.5*FARADAY*eta/(RGAS*343.14))
            got = butler_volmer_rate(12.6, eta, 343.14, .5, .5)
            self.assertAlmostEqual(got, expected, delta=max(abs(expected)*2e-15, 1e-20))

    def test_legacy_no_loss_diagnostic_retains_original_low_kinetic_power_scale(self):
        result = ideal_cathode_kinetic_diagnostic(self.legacy_config())
        self.assertAlmostEqual(result['power_density_mW_cm2'], 3.487761936189451, places=11)
        self.assertAlmostEqual(result['current_density_A_m2'], 87.19404840473626, places=9)
        self.assertAlmostEqual(result['current_A'], .003487761936189451, places=14)
        self.assertEqual(result['active_area_m2'], 40e-6)
        self.assertEqual(result['catalyst_thickness_m'], .0129e-3)
        self.assertFalse(result['cfd_executed'])
        self.assertFalse(result['rigorous_upper_bound'])
        self.assertFalse(result['paper_validated'])

    def test_diagnostic_accepts_old_config_and_respects_cathode_branch_override(self):
        values = self.legacy_config().to_dict()
        for name in (*TRANSFER_COEFFICIENT_FIELDS, *CONCENTRATION_FIELDS):
            values.pop(name)
        old = ideal_cathode_kinetic_diagnostic(SimpleNamespace(**values))
        self.assertAlmostEqual(old['power_density_mW_cm2'], 3.487761936189451, places=11)
        changed = ideal_cathode_kinetic_diagnostic(TaperedConfig(
            transfer_coefficient=.5,cathode_reduction_transfer_coefficient=.6))
        self.assertGreater(changed['power_density_mW_cm2'], old['power_density_mW_cm2'])
        self.assertEqual(changed['cathode_oxidation_transfer_coefficient'], .5)
        self.assertEqual(changed['cathode_reduction_transfer_coefficient'], .6)

    def test_cathode_diagnostic_uses_its_own_reference_and_order(self):
        baseline = ideal_cathode_kinetic_diagnostic(TaperedConfig())
        config = TaperedConfig(cathode_reference_concentration=81.76,
                              cathode_concentration_exponent=.5,
                              anode_reference_concentration=3.39,
                              anode_concentration_exponent=.25)
        changed = ideal_cathode_kinetic_diagnostic(config)
        oxygen = baseline['cathode_oxygen_concentration_mol_m3']
        expected_prefactor = 100.*math.sqrt(oxygen/81.76)
        self.assertAlmostEqual(changed['cathode_prefactor_A_m3'], expected_prefactor)
        self.assertAlmostEqual(changed['current_A']/baseline['current_A'],
                               expected_prefactor/baseline['cathode_prefactor_A_m3'])
        self.assertEqual(changed['cathode_reference_concentration_mol_m3'], 81.76)
        self.assertEqual(changed['cathode_concentration_exponent'], .5)
        anode_changed = ideal_cathode_kinetic_diagnostic(replace(
            config, anode_reference_concentration=500., anode_concentration_exponent=2.))
        self.assertEqual(anode_changed, changed)

    def test_ideal_diagnostic_reports_extreme_exponents_without_clipping(self):
        with self.assertRaisesRegex(ValueError, 'exceeds floating-point range'):
            ideal_cathode_kinetic_diagnostic(TaperedConfig(cathode_reduction_transfer_coefficient=100.))

    def test_cli_diagnostic_uses_config_without_running_cfd(self):
        from flowfield.problems.level1_small_continuous.p011 import P011Problem
        from flowfield.problems.level1_small_continuous.p011.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'config.json'
            path.write_text(json.dumps({'cathode_reduction_transfer_coefficient': .6}))
            stdout = io.StringIO()
            with patch.object(P011Problem, 'preflight', side_effect=AssertionError('CFD forbidden')):
                with contextlib.redirect_stdout(stdout):
                    self.assertEqual(main(['kinetics', '--config', str(path)]), 0)
            result = json.loads(stdout.getvalue())
        self.assertFalse(result['diagnostic']['cfd_executed'])
        self.assertEqual(result['kinetic_model']['coefficients']['cathode']['reduction'], .6)
        self.assertFalse(result['kinetic_model']['paper_validated'])

    def test_generated_case_records_and_supplies_each_branch_to_solver(self):
        from flowfield.problems.level1_small_continuous.p011 import P011Problem
        cfg = TaperedConfig(anode_oxidation_transfer_coefficient=.4,
                            anode_reduction_transfer_coefficient=.6,
                            cathode_oxidation_transfer_coefficient=.3,
                            cathode_reduction_transfer_coefficient=1.,
                            anode_reference_concentration=3.39,
                            cathode_reference_concentration=56.4,
                            anode_concentration_exponent=.5,
                            cathode_concentration_exponent=1.,
                            activation_energy_anode=0., activation_energy_cathode=0.)
        problem = P011Problem(config=cfg)
        with tempfile.TemporaryDirectory() as tmp:
            case = problem.write_case(problem.initial_design(), Path(tmp)/'case')
            props = (case/'constant/modelProperties').read_text()
            manifest = json.loads((case/'case.json').read_text())
        for field in (*TRANSFER_COEFFICIENT_FIELDS, *CONCENTRATION_FIELDS,
                      'activation_energy_anode', 'activation_energy_cathode'):
            self.assertIn(f'{field} {getattr(cfg, field)};', props)
            self.assertEqual(manifest['config'][field], getattr(cfg, field))
        self.assertEqual(manifest['kinetic_model']['coefficients']['anode'],
                         {'oxidation': .4, 'reduction': .6})
        self.assertEqual(manifest['kinetic_model']['coefficients']['cathode'],
                         {'oxidation': .3, 'reduction': 1.})
        self.assertFalse(manifest['paper_validated'])


if __name__ == '__main__':
    unittest.main()
