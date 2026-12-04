"""Reject unqualified/mixed inputs before a P011 comparison report is written.

Synthetic records test reporting gates only; they are not CFD evidence.
"""
import csv
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from flowfield.problems.level1_small_continuous.p011 import P011Problem,TaperedConfig
from flowfield.problems.level1_small_continuous.p011.metrics import BALANCES

SCRIPT=Path(__file__).resolve().parents[1]/'scripts/validate_p011_paper.py'
spec=importlib.util.spec_from_file_location('validate_p011_paper',SCRIPT)
report=importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class P011PaperReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        self.reference=report.reference_summary()['designs']['CFC']

    def case(self,name='case'):
        problem=P011Problem()
        case=problem.write_case(problem.initial_design(),self.root/name)
        (case/'bin').mkdir();(case/'bin/flowfieldP011Foam').write_bytes(b'synthetic binary for reporting tests')
        manifest=json.loads((case/'case.json').read_text())
        metrics=dict(current_density_A_cm2=1.,power_density_mW_cm2=400.,pressure_drop_Pa=14.,
                     cells=manifest['cells'],iteration=5,checks={'saved_gas_balance':1e-5},paper_validated=False)
        audited=dict(objective=2.,unpenalized_objective=2.,metrics=metrics,
                     objectives={'pumping_power_W':1e-6,'negative_output_power_W':-.16},
                     constraints={},feasible=True,paper_validated=False)
        result=dict(manifest,status='ok',solver_binary_sha256=report.sha(case/'bin/flowfieldP011Foam'),**audited)
        path=case/'result.json';path.write_text(json.dumps(result))
        return path,audited

    def qualify(self,path):
        return report.qualified_case(path,'CFC','coarse',self.reference,TaperedConfig().to_dict())

    def test_status_ok_cannot_replace_the_actual_convergence_history_gate(self):
        path,_=self.case();case=path.parent
        (case/'log.checkMesh').write_text('Mesh OK.\nEnd\n')
        post=case/'postProcessing/p011';post.mkdir(parents=True)
        (post/'status.json').write_text(json.dumps({'converged':True}))
        rows=[dict(iteration=i,voltage_V=.4,field_change=1e-7,charge_residual=1e-10,
                   **{key:1e-7 for key in BALANCES}) for i in range(1,5)]
        with (post/'history.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        # Calls the real immutable-input loader and the real extraction gate.
        with self.assertRaisesRegex(ValueError,'Missing, restarted or nonfinite P011 history'):
            self.qualify(path)

    def test_wrong_defaults_and_unsupported_validation_claim_are_rejected(self):
        path,_=self.case();original=json.loads(path.read_text())
        changed=json.loads(path.read_text());changed['config']['exchange_current_cathode']=101.
        path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError,'frozen current defaults'):
            self.qualify(path)
        original['paper_validated']=True;path.write_text(json.dumps(original))
        with self.assertRaisesRegex(ValueError,'unsupported paper-validation claim'):
            self.qualify(path)

    def test_recorded_metrics_must_match_independent_extraction(self):
        path,audited=self.case();changed=json.loads(path.read_text())
        changed['metrics']['power_density_mW_cm2']=500.;path.write_text(json.dumps(changed))
        with patch.object(report.CaseEvaluator,'extract_results',return_value=audited) as extraction:
            with self.assertRaisesRegex(ValueError,'metrics.power_density_mW_cm2'):
                self.qualify(path)
            extraction.assert_called_once_with(path.parent)
        for value in (float('nan'),float('inf'),True):
            with self.subTest(value=value),self.assertRaises(ValueError):
                report.match_numbers(value,1.,'metric')

    def test_binary_and_result_manifest_fingerprints_are_verified(self):
        path,_=self.case();original=(path.parent/'bin/flowfieldP011Foam').read_bytes()
        (path.parent/'bin/flowfieldP011Foam').write_bytes(original+b'changed')
        with self.assertRaisesRegex(ValueError,'binary hash mismatch'):
            self.qualify(path)
        (path.parent/'bin/flowfieldP011Foam').write_bytes(original)
        changed=json.loads(path.read_text());changed['config_sha256']='0'*64
        path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError,'result/manifest mismatch'):
            self.qualify(path)

    def test_mixed_solver_sources_are_rejected_even_when_declared_hash_is_updated(self):
        first,_=self.case('first');second,_=self.case('second')
        name='solver/Darcy.H';source=second.parent/name
        source.write_bytes(source.read_bytes()+b'\n// mixed solver\n')
        manifest=json.loads((second.parent/'case.json').read_text())
        manifest['input_sha256'][name]=report.sha(source)
        (second.parent/'case.json').write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError,'mixed solver'):
            report.shared_solver_sources([first.parent,second.parent])

    def test_ga_medium_is_required_and_partial_matrix_writes_no_archive(self):
        self.assertEqual(len(report.REQUIRED_CASES),7)
        self.assertIn(('GA','medium'),report.REQUIRED_CASES)
        for design,mesh in report.REQUIRED_CASES:
            if design=='GA':continue
            case=self.root/f'default-{design}-{mesh}'/'P011-placeholder'
            case.mkdir(parents=True);(case/'result.json').write_text('{}')
        archive=self.root/'archive';output=self.root/'report.json'
        with patch.object(report,'qualified_case',side_effect=AssertionError('Must check complete matrix first')):
            with self.assertRaisesRegex(ValueError,'default-GA-medium'):
                report.main(['--root',str(self.root),'--archive',str(archive),'--output',str(output)])
        self.assertFalse(archive.exists());self.assertFalse(output.exists())

    def test_passing_engineering_screens_never_becomes_automatic_paper_validation(self):
        # Isolate report/archival plumbing from the separately tested CFD
        # qualification gate. These fabricated records are not solver results.
        refs=report.reference_summary()['designs'];records={}
        for design,mesh in report.REQUIRED_CASES:
            case=self.root/f'default-{design}-{mesh}'/'P011-synthetic';case.mkdir(parents=True)
            metrics=dict(current_density_A_cm2=refs[design]['current_density_A_cm2'],
                power_density_mW_cm2=refs[design]['power_density_mW_cm2'],
                pressure_drop_Pa=refs[design]['pressure_drop_Pa'],inlet_flow_m3_s=4e-7,
                checks={'balance':1e-7},paper_validated=False)
            result=dict(cells=10,config_sha256='synthetic',solver_binary_sha256='synthetic',
                input_sha256={'solver/Charge.H':'synthetic'},geometry_source_sha256='synthetic',
                design_geometry={'active_area_m2':4e-5},config={'cell_voltage':.4,'objective_scale':1e5})
            audited=dict(metrics=metrics,objective={'CFC':3.,'GA':2.9,'IGA':2.8}[design],paper_validated=False)
            records[case]=result,audited
            for name in ('case.json','design.json','result.json','log.checkMesh','log.wmake','log.flowfieldP011Foam'):
                (case/name).write_text('{}')
            post=case/'postProcessing/p011';post.mkdir(parents=True)
            (post/'history.csv').write_text('iteration,voltage_V\n5,0.4\n')
            (post/'status.json').write_text('{}')
            (case/'solver').mkdir();(case/'solver/Charge.H').write_text('// synthetic archive fixture\n')
        hashes={'solver/Charge.H':report.sha(next(iter(records))/'solver/Charge.H')}
        for objective,expected in ((2.8,True),(3.2,False)):
            with self.subTest(IGA_objective=objective):
                for case,(_,audited) in records.items():
                    if case.parent.name.startswith('default-IGA'):audited['objective']=objective
                archive=self.root/f'archive-{objective}';output=self.root/f'report-{objective}.json'
                with patch.object(report,'qualified_case',side_effect=lambda path,*args:records[path.parent]):
                    with patch.object(report,'shared_solver_sources',return_value=hashes):
                        with contextlib.redirect_stdout(io.StringIO()):
                            report.main(['--root',str(self.root),'--archive',str(archive),'--output',str(output)])
                data=json.loads(output.read_text())
                self.assertTrue(data['paper_comparison_passed'])
                self.assertTrue(data['refinement_screen_passed'])
                self.assertTrue(data['ranking_resolution_screen_passed'])
                self.assertEqual(data['expected_published_ranking_screen_passed'],expected)
                self.assertEqual(data['benchmark_restart_recommended'],expected)
                self.assertFalse(data['paper_validated'])
                self.assertFalse(data['calibration_performed'])
                self.assertEqual(len(data['observations']),7)
                self.assertTrue((archive/'default-GA-medium/independent-audit.json').is_file())

    def test_published_objective_direction_requires_common_inputs_and_correct_sign(self):
        references=report.reference_summary()['designs'];cases={}
        for mesh in ('coarse','medium','fine'):
            for design,current,pressure in (('CFC',.858585,4.68737),('IGA',.89547,5.94524)):
                cases[design,mesh]=dict(current_density_A_cm2=current,pressure_drop_Pa=pressure,
                    objective=pressure/current,inlet_flow_m3_s=4e-7,active_area_m2=4e-5,
                    cell_voltage_V=.4,objective_scale=1e5)
        screen=report.published_ranking_screen(cases,references)
        self.assertFalse(screen['fine_expected_ranking_match'])
        self.assertLess(screen['objective_expectation']['conditional_IGA_to_CFC_ratio_from_figure7f'],1.)
        self.assertFalse(screen['objective_expectation']['exact_published_CFC_objective_available'])
        for mesh in ('coarse','medium','fine'):
            self.assertEqual(screen['per_mesh'][mesh]['matches_expected_direction'],
                {'current_density_A_cm2':True,'pressure_drop_Pa':True,'objective':False})
        # A lower measured scalar cannot qualify the conditional expectation
        # when flow or area changes between the two designs.
        cases['IGA','fine']['objective']=cases['CFC','fine']['objective']*.9
        for key in ('inlet_flow_m3_s','active_area_m2'):
            old=cases['IGA','fine'][key];cases['IGA','fine'][key]*=2
            screen=report.published_ranking_screen(cases,references)
            self.assertFalse(screen['per_mesh']['fine']['objective_expectation_applicable'])
            self.assertIsNone(screen['per_mesh']['fine']['matches_expected_direction']['objective'])
            self.assertFalse(screen['fine_expected_ranking_match'])
            cases['IGA','fine'][key]=old


if __name__=='__main__':
    unittest.main()
