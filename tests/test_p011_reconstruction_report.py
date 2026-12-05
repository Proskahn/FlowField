"""Synthetic reporting checks; none of these records are CFD evidence."""
import copy
import contextlib
from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from flowfield.problems.level1_small_continuous.p011 import P011Problem, TaperedConfig
from flowfield.problems.level1_small_continuous.p011.case import saturation_pressure


SCRIPT = Path(__file__).resolve().parents[1]/'scripts/validate_p011_reconstruction.py'
spec = importlib.util.spec_from_file_location('validate_p011_reconstruction', SCRIPT)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class ReconstructionDiagnosticTests(unittest.TestCase):
    def fields(self):
        material = np.array([0, 1, 1, 2, 3, 4, 5, 6, 7, 8])
        volume = np.ones(10); volume[2] = 3.
        temperature = np.full(10, 343.14)
        rh = np.array([0, .8, 1.2, 1., 1., 0, .8, 1.1, .9, 0])
        vapor = rh*saturation_pressure(343.14)/101325.
        liquid = np.array([0, 0, .2, .1, .1, 0, 0, 1e-10, .05, 0])
        hydration = np.array([0, 0, 0, 0, 12., 9., 13., 0, 0, 0])
        return material, volume, temperature, hydration, vapor, liquid

    def test_regions_separate_pore_bulk_vapor_and_hydration_conventions(self):
        data = report.regional_water_diagnostics(*self.fields(), TaperedConfig())
        regions = data['regions']
        self.assertEqual(len(regions), 9)
        self.assertIsNone(regions['CBP']['relative_humidity'])
        self.assertIsNone(regions['CCH']['transported_hydration'])
        self.assertAlmostEqual(regions['CCH']['relative_humidity']['volume_weighted_mean'], 1.1)
        self.assertAlmostEqual(regions['CCH']['wet_cells_relative_humidity']['min'], 1.2)
        self.assertEqual(regions['CCH']['wet_cells'], 1)
        self.assertAlmostEqual(regions['CCH']['wet_cell_volume_fraction'], .75)
        self.assertEqual(regions['AGDL']['wet_cells'], 0)
        self.assertIsNone(regions['AGDL']['wet_cells_relative_humidity'])
        self.assertAlmostEqual(regions['CGDL']['liquid_concentration_per_pore_volume_mol_m3']['max'], .1*978/.018)
        self.assertAlmostEqual(regions['CGDL']['liquid_concentration_per_bulk_volume_mol_m3']['max'], .4*.1*978/.018)
        self.assertAlmostEqual(regions['CGDL']['vapor_concentration_per_bulk_volume_mol_m3']['max'],
            .4*.9*regions['CGDL']['vapor_concentration_per_gas_volume_mol_m3']['max'])
        self.assertAlmostEqual(regions['CCL']['water_equilibrium_target']['max'], 14.283)
        self.assertAlmostEqual(regions['CCL']['equilibrium_minus_transported_hydration']['max'], 2.283)
        self.assertEqual(regions['PEM']['transported_hydration']['min'], 9.)
        self.assertAlmostEqual(regions['PEM']['conductivity_hydration']['min'], 14.003)
        self.assertEqual(regions['CCL']['conductivity_hydration']['min'], 12.)
        self.assertIsNone(regions['PEM']['water_equilibrium_target'])

    def test_prescribed_water_and_all_wet_conductivity_do_not_get_conflated(self):
        config = TaperedConfig(water_transport_model='prescribed_wet_vapor',
                              membrane_conductivity_model='saturated_vapor_all_ionomer')
        data = report.regional_water_diagnostics(*self.fields(), config)['regions']
        for region in ('CCL', 'PEM', 'ACL'):
            self.assertAlmostEqual(data[region]['water_equilibrium_target']['min'], 14.003)
            self.assertAlmostEqual(data[region]['conductivity_hydration']['min'], 14.003)
        self.assertEqual(data['PEM']['transported_hydration']['min'], 9.)
        local = report.regional_water_diagnostics(*self.fields(), replace(config,
            membrane_conductivity_model='local_hydration'))['regions']
        self.assertEqual(local['PEM']['conductivity_hydration']['min'], 9.)

    def test_malformed_diagnostic_fields_are_rejected(self):
        for index, value in ((1, 0.), (2, float('nan')), (4, float('inf'))):
            with self.subTest(index=index):
                fields = [x.copy() for x in self.fields()]; fields[index][0] = value
                with self.assertRaises(ValueError):
                    report.regional_water_diagnostics(*fields, TaperedConfig())
        fields = list(self.fields()); fields[3] = fields[3][:-1]
        with self.assertRaises(ValueError):
            report.regional_water_diagnostics(*fields, TaperedConfig())


class ReconstructionRankingTests(unittest.TestCase):
    def records(self):
        refs = report.reference_summary()['designs']
        rows = []
        for mesh, factor in (('coarse', 1.005), ('medium', 1.001), ('fine', 1.)):
            for design in ('CFC', 'GA', 'IGA'):
                ref = refs[design]
                rows.append(dict(variant='base', design=design, mesh=mesh,
                    current_density_A_cm2=ref['current_density_A_cm2']*factor,
                    pressure_drop_Pa=ref['pressure_drop_Pa']*factor,
                    objective=ref['pressure_drop_Pa']/ref['current_density_A_cm2']*factor,
                    inlet_flow_m3_s=4e-7, active_area_m2=4e-5, cell_voltage_V=.4, objective_scale=1e5))
        return rows, refs

    def screen(self, rows, refs):
        comparisons = report.design_comparisons(rows, refs)
        return comparisons, report.pairwise_mesh_screens(rows, comparisons)

    def test_three_designs_get_all_pairs_and_independent_resolution_screens(self):
        comparisons, screens = self.screen(*self.records())
        self.assertEqual(len(comparisons), 9)
        self.assertEqual({(x['left'], x['right']) for x in screens}, {('CFC', 'GA'), ('CFC', 'IGA'), ('GA', 'IGA')})
        for screen in screens:
            self.assertTrue(screen['complete_three_mesh_pair'])
            self.assertTrue(screen['refinement_screen_passed'])
            self.assertTrue(screen['ranking_resolution_screen_passed'])
            self.assertTrue(screen['expected_published_ranking_screen_passed'])
        self.assertLess(comparisons[0]['right_minus_left']['objective'], 0.)

    def test_medium_only_ga_never_passes_refinement_or_three_mesh_resolution(self):
        rows, refs = self.records()
        rows = [x for x in rows if x['design'] != 'GA' or x['mesh'] == 'medium']
        _, screens = self.screen(rows, refs)
        for screen in screens:
            if 'GA' in (screen['left'], screen['right']):
                self.assertEqual(screen['shared_meshes'], ['medium'])
                self.assertFalse(screen['complete_three_mesh_pair'])
                self.assertIsNone(screen['refinement_screen_passed'])
                self.assertIsNone(screen['ranking_resolution_screen_passed'])
                for metric in screen['rankings'].values():
                    self.assertIsNone(metric['combined_absolute_medium_fine_changes'])
                    self.assertIsNone(metric['fine_difference_exceeds_combined_changes'])

    def test_small_separation_and_mesh_sign_flip_fail_resolution(self):
        rows, refs = self.records()
        iga = next(x for x in rows if x['design'] == 'IGA' and x['mesh'] == 'fine')
        ga = next(x for x in rows if x['design'] == 'GA' and x['mesh'] == 'fine')
        iga['current_density_A_cm2'] = ga['current_density_A_cm2']+1e-8
        _, screens = self.screen(rows, refs)
        pair = next(x for x in screens if (x['left'], x['right']) == ('GA', 'IGA'))
        self.assertFalse(pair['rankings']['current_density_A_cm2']['fine_difference_exceeds_combined_changes'])
        self.assertFalse(pair['ranking_resolution_screen_passed'])
        iga['current_density_A_cm2'] = ga['current_density_A_cm2']-.01
        _, screens = self.screen(rows, refs)
        pair = next(x for x in screens if (x['left'], x['right']) == ('GA', 'IGA'))
        self.assertFalse(pair['rankings']['current_density_A_cm2']['same_sign_on_all_meshes'])

    def test_scalar_reference_direction_requires_actual_common_feed_and_voltage(self):
        for key in ('inlet_flow_m3_s', 'active_area_m2', 'cell_voltage_V', 'objective_scale'):
            rows, refs = self.records()
            next(x for x in rows if x['design'] == 'IGA' and x['mesh'] == 'fine')[key] *= 2
            comparisons, screens = self.screen(rows, refs)
            pair = next(x for x in comparisons if (x['left'], x['right'], x['mesh']) == ('CFC', 'IGA', 'fine'))
            with self.subTest(key=key):
                self.assertFalse(pair['objective_expectation_applicable'])
                self.assertIsNone(pair['expected_paper_directions_match']['objective'])
                self.assertFalse(next(x for x in screens if (x['left'], x['right']) == ('CFC', 'IGA'))['expected_published_ranking_screen_passed'])


class ReconstructionGateTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_direct_or_one_child_case_is_accepted_but_ambiguity_is_rejected(self):
        direct = self.root/'direct'; direct.mkdir(); (direct/'case.json').write_text('{}')
        self.assertEqual(report.resolve_case_directory(direct, 'test'), direct)
        container = self.root/'container'; child = container/'P011-one'; child.mkdir(parents=True)
        (child/'case.json').write_text('{}')
        self.assertEqual(report.resolve_case_directory(container, 'test'), child)
        for parent in (container, direct):
            extra = parent/'P011-extra'; extra.mkdir(); (extra/'case.json').write_text('{}')
            with self.subTest(parent=parent), self.assertRaisesRegex(ValueError, 'exactly one'):
                report.resolve_case_directory(parent, 'test')

    def test_comparator_checks_nested_numbers_strings_booleans_lists_and_null(self):
        audited = dict(value=1., model='mass_average', passed=True, optional=None, nested=[{'v': .2}])
        report.compare_recorded_numbers(copy.deepcopy(audited), audited, 'case')
        for key, value in (('value', float('nan')), ('value', float('inf')), ('value', True),
                           ('model', 'molar_average'), ('passed', 1), ('optional', False), ('nested', [])):
            altered = copy.deepcopy(audited); altered[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                report.compare_recorded_numbers(altered, audited, 'case')
        altered = copy.deepcopy(audited); altered['nested'][0]['v'] = .3
        with self.assertRaisesRegex(ValueError, r'nested\[0\].v'):
            report.compare_recorded_numbers(altered, audited, 'case')
        with self.assertRaises(ValueError):
            report.compare_recorded_numbers(float('inf'), float('inf'), 'case')

    def study(self):
        problem = P011Problem()
        case = problem.write_case(problem.initial_design(), self.root/'case')
        config = self.root/'config.json'; config.write_text(json.dumps(problem.config.to_dict()))
        study = self.root/'study.json'
        study.write_text(json.dumps(dict(configurations={'base':dict(path=str(config), sha256=report.sha(config))},
            cases=[dict(label='base-CFC-coarse', variant='base', design='CFC', mesh='coarse', directory=str(case))])))
        return case, config, study, self.root/'archive'

    def test_mutated_declared_config_and_actual_inputs_write_no_archive(self):
        case, config, study, archive = self.study()
        original = config.read_bytes(); config.write_bytes(original+b' ')
        with self.assertRaisesRegex(ValueError, 'configuration hash changed'):
            report.main(['--study', str(study), '--archive', str(archive)])
        self.assertFalse(archive.exists())
        config.write_bytes(original)
        properties = case/'constant/modelProperties'; properties.write_bytes(properties.read_bytes()+b'\n// changed\n')
        with self.assertRaisesRegex(ValueError, 'Case input changed'):
            report.main(['--study', str(study), '--archive', str(archive)])
        self.assertFalse(archive.exists())

    def test_recorded_config_hash_and_result_flags_cannot_bypass_audit(self):
        case, _, study, archive = self.study()
        manifest = json.loads((case/'case.json').read_text())
        audited = dict(objective=2., unpenalized_objective=2., metrics={'checks':{'balance':0.}},
                       objectives={'pumping_power_W':1e-6}, constraints={}, feasible=True, paper_validated=False)
        original = dict(manifest, status='ok', **audited)
        for key, changed in (('config_sha256', '0'*64), ('feasible', False), ('unpenalized_objective', 3.)):
            recorded = copy.deepcopy(original); recorded[key] = changed
            (case/'result.json').write_text(json.dumps(recorded))
            with self.subTest(key=key), patch.object(report.CaseEvaluator, 'extract_results', return_value=audited):
                with self.assertRaisesRegex(ValueError, key):
                    report.main(['--study', str(study), '--archive', str(archive)])
            self.assertFalse(archive.exists())

    def test_direct_case_report_archives_diagnostics_without_claiming_validation(self):
        # Exercise only report plumbing with explicitly fabricated audit data;
        # the real qualification gate is covered by the rejection tests above.
        case, _, study, archive = self.study()
        manifest = json.loads((case/'case.json').read_text())
        audited = dict(objective=2., unpenalized_objective=2., metrics=dict(checks={'balance':0.},
            current_density_A_cm2=1., pressure_drop_Pa=5., inlet_flow_m3_s=4e-7),
            objectives={'pumping_power_W':1e-6}, constraints={}, feasible=True, paper_validated=False)
        binary = case/'bin/flowfieldP011Foam'; binary.parent.mkdir(); binary.write_bytes(b'synthetic test binary')
        post = case/'postProcessing/p011'; post.mkdir(parents=True)
        (post/'status.json').write_text(json.dumps({'iteration':0}))
        result = dict(manifest, status='ok', solver_binary_sha256=report.sha(binary), **audited)
        (case/'result.json').write_text(json.dumps(result))
        with patch.object(report.CaseEvaluator, 'extract_results', return_value=audited), contextlib.redirect_stdout(io.StringIO()):
            report.main(['--study', str(study), '--archive', str(archive)])
        data = json.loads((archive/'report.json').read_text())
        self.assertFalse(data['paper_validated'])
        self.assertFalse(data['calibration_performed'])
        self.assertFalse(data['default_mesh_validation']['complete_CFC_IGA_three_mesh_matrix'])
        self.assertFalse(data['default_mesh_validation']['complete_CFC_GA_IGA_three_mesh_matrix'])
        self.assertEqual(data['pairwise_mesh_rankings'], [])
        row = data['observations'][0]
        self.assertEqual(row['cathode_max_water_concentration_mol_m3'], row['cathode_max_vapor_concentration_per_gas_volume_mol_m3'])
        self.assertEqual(len(row['regional_water_diagnostics']['regions']), 9)
        self.assertEqual(row['input_sha256'], manifest['input_sha256'])
        self.assertEqual(row['solver_binary_sha256'], report.sha(binary))
        self.assertIn('0/T', row['final_field_sha256'])
        self.assertTrue((archive/'base-CFC-coarse/independent-audit.json').is_file())
        for name, digest in json.loads((archive/'inventory.json').read_text()).items():
            self.assertEqual(report.sha(archive/name), digest)


if __name__ == '__main__':
    unittest.main()
