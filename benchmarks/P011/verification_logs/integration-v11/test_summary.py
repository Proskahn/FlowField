import copy
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('summary', HERE/'summarize_validation.py')
summary=importlib.util.module_from_spec(spec);spec.loader.exec_module(summary)


def fixture():
    study=summary.read(summary.ROOT/'runs/p011-mass-frame-v11-20261204/study.json')
    configs={k:summary.read(summary.ROOT/v['path']) for k,v in study['configurations'].items()}
    rows=[]
    for item in study['cases']:
        row=dict(item,model_revision=summary.REVISION,config=dict(configs[item['variant']],mesh=item['mesh']),
            numerical_audit_passed=True,initialization={'method':'bounded guess'} if item['label'] in summary.PRIMARY else None,
            current_density_A_cm2=1.,pressure_drop_Pa=5.,objective=1.,cells=100,config_sha256='config',
            input_sha256={'solver/Gas.H':'source'},solver_binary_sha256='binary',final_field_sha256={'123/U':'field'},max_audit_error=1e-5,
            regional_water_diagnostics={'regions':{'cathodeChannel':{'relative_humidity':{'max':1.2,'volume_weighted_mean':1.1}}}},
            published_comparison={k:dict(published=v,relative_error=actual/v-1,within_five_percent=False)
                for k,v,actual in [('current_density_A_cm2',1.2021,1.),('pressure_drop_Pa',15.,5.)]})
        rows.append(row)
    pairwise=[dict(variant='mass-frame',left=a,right=b,complete_three_mesh_pair=True,
                  ranking_resolution_screen_passed=False,expected_published_ranking_screen_passed=False)
              for a,b in [('CFC','GA'),('CFC','IGA'),('GA','IGA')]]
    coupled=dict(study=study,observations=rows,numerical_audits_passed=True,paper_validated=False,calibration_performed=False,
                 default_mesh_validation={'complete_CFC_GA_IGA_three_mesh_matrix':True,'refinement_screen_passed':False},
                 pairwise_mesh_rankings=pairwise,all_current_and_pressure_reference_screens_passed=False)
    controls=dict(complete=True,missing_or_unqualified=[],all_requested_audits_passed=True,all_control_screens_passed=True,
        all_completed_atom_audits_passed=True,requested_reference_labels=sorted(summary.PRIMARY),relative_screen=1e-4,
        comparisons=[dict(label=k,status='compared',screen_passed=True,comparison_metadata_qualified=True,
                          relative_screen=1e-4,relative_changes={q:1e-6 for q in summary.QUANTITIES}) for k in summary.CONTROL_LABELS],
        atom_audits={},case_records={},paper_validated=False,calibration_performed=False)
    pressure=dict(cases=[],numerical_audits_passed=True,paper_validated=False,calibration_performed=False)
    for row in rows:
        label=row['label']
        if label not in summary.PRIMARY:continue
        controls['case_records'][label]=dict(status='audited',numerical_audit_passed=True,
            quantities={q:row[q] for q in summary.QUANTITIES},input_sha256=row['input_sha256'],solver_binary_sha256='binary')
        controls['atom_audits'][label]=dict(all_local_flux_defects_within_configured_balance_tolerance=True,
            atoms={element:{'local_L1_flux_defect_relative':1e-5} for element in ('H','O','N')},
            equations={'H':'2*water+ionicCurrent/F','O':'oxygen','N':'nitrogen'},configured_balance_tolerance=.001,
            saved_field_sha256=row['final_field_sha256'])
        pressure['cases'].append(dict(label=label,numerical_qualification_passed=True,current_density_A_cm2=1.,
            cathode_pressure_definitions={'static_area_drop_Pa':5.},range_observables={'both_electrodes':15.},
            actual_input_sha256=row['input_sha256'],observed_saved_sha256=row['final_field_sha256'],
            cross_electrode_range_warning='Not pumping loss'))
    return study,coupled,controls,pressure,configs


class SummaryTests(unittest.TestCase):
    def test_completed_numerical_evidence_preserves_failed_paper_and_ranking_screens(self):
        result=summary.build_summary(*fixture())
        self.assertEqual(len(result['reference_cases']),9)
        self.assertEqual(len(result['closure_sensitivities']),6)
        self.assertFalse(result['paper_validated'])
        self.assertFalse(result['paper_screens']['fine_current_and_pressure_passed'])
        self.assertFalse(result['numerical_validation']['all_pairwise_ranking_resolution_screens_passed'])
        self.assertFalse(result['figure4_distinct_current_diagnostic']['used_for_benchmark_screen'])
        self.assertEqual([x['classification'] for x in result['excluded_trials']],['failed_startup','intentional_stop','intentional_stop','intentional_stop'])

    def test_missing_coupled_or_primary_evidence_cannot_be_summarized(self):
        for field in ('observations','study'):
            args=list(fixture())
            if field=='observations':args[1]['observations'].pop()
            else:args[0]['cases'].pop()
            with self.assertRaises(ValueError):summary.build_summary(*args)
        args=list(fixture());args[2]['atom_audits'].pop('warm-GA-fine')
        with self.assertRaisesRegex(ValueError,'omit'):summary.build_summary(*args)

    def test_physical_change_or_unqualified_control_refuses_summary(self):
        args=list(fixture());args[4]['mass-frame']['phase_change_rate']=300
        with self.assertRaisesRegex(ValueError,'physical settings'):summary.build_summary(*args)
        args=list(fixture());args[2]['complete']=False
        with self.assertRaisesRegex(ValueError,'incomplete'):summary.build_summary(*args)
        args=list(fixture());args[2]['comparisons'][0]['relative_changes']['objective']=.001
        with self.assertRaisesRegex(ValueError,'scalar screen'):summary.build_summary(*args)

    def test_pressure_range_and_figure4_cannot_replace_the_benchmark_observables(self):
        args=list(fixture());args[3]['cases'][0]['cathode_pressure_definitions']['static_area_drop_Pa']=15.
        with self.assertRaisesRegex(ValueError,'cathode_port_drop'):summary.build_summary(*args)
        args=list(fixture());row=next(r for r in args[1]['observations'] if r['label']=='warm-CFC-fine')
        row['published_comparison']['current_density_A_cm2']['published']=1.099
        with self.assertRaisesRegex(ValueError,'Figure7'):summary.build_summary(*args)

    def test_superseded_sorption_cannot_be_used_as_the_qualified_replacement(self):
        args=list(fixture())
        case=next(x for x in args[0]['cases'] if x['label']=='sorption-100-CFC-coarse')
        case['directory']='runs/p011-mass-frame-v11-20261204/sorption-100-CFC-coarse'
        with self.assertRaisesRegex(ValueError,'long-iteration replacement'):summary.build_summary(*args)
        args=list(fixture());args[0]['excluded_trials'].pop()
        with self.assertRaisesRegex(ValueError,'Excluded trial accounting'):summary.build_summary(*args)

    def test_archive_tampering_and_path_escape_are_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);p=root/'report.json';p.write_text('{}')
            (root/'inventory.json').write_text(json.dumps({'report.json':summary.sha(p)}))
            summary.archive(p,root)
            (root/'inventory.json').write_text(json.dumps({'files':[{'path':'report.json','sha256':summary.sha(p),'bytes':2}]}))
            summary.archive(p,root)
            p.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,'changed'):summary.archive(p,root)
            (root/'inventory.json').write_text(json.dumps({'report.json':summary.sha(p),'../escape':'bad'}))
            with self.assertRaisesRegex(ValueError,'Unsafe'):summary.archive(p,root)

    def test_existing_output_and_missing_prerequisites_never_overwrite_or_create_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/'summary.json';output.write_text('preserve')
            args=SimpleNamespace(repo=summary.ROOT,output=output,study=Path(temp)/'absent')
            with self.assertRaisesRegex(ValueError,'overwrite'):summary.generate(args)
            self.assertEqual(output.read_text(),'preserve')
            output.unlink()
            with self.assertRaises(FileNotFoundError):summary.generate(args)
            self.assertFalse(output.exists())


if __name__=='__main__':unittest.main()
