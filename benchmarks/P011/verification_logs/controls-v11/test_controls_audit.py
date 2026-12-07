"""Control-screen semantics and strict qualification before extraction."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('controls',HERE/'audit_controls.py')
controls=importlib.util.module_from_spec(spec);spec.loader.exec_module(controls)


def row(label='cold',initialized=False):
    inputs={'constant/polyMesh/'+n:n for n in ('points','faces','owner','neighbour','boundary')}
    inputs.update({'0/material':'material','solver/Gas.H':'same'})
    return dict(label=label,status='audited',config={'temperature_K':343.14,'phase_change_rate':100.,'voltage_ramp_iterations':80},
        model_revision='tapered-pemfc-two-phase-v11',design_geometry={'width':1.},input_sha256=inputs,
        solver_binary_sha256='binary',initialization={'initial_guess':True} if initialized else None,
        quantities=dict(current_density_A_cm2=1.,pressure_drop_Pa=5.,objective=1.2))


class ControlsTests(unittest.TestCase):
    def test_ga_nearest_initialization_control_and_full_reference_matrix_are_declared(self):
        expected={f'warm-{design}-{mesh}' for design in ('CFC','IGA','GA') for mesh in ('coarse','medium','fine')}
        self.assertEqual(set(controls.REFERENCES),expected)
        self.assertEqual(len(controls.PAIRS),5)
        declared=next(pair for pair in controls.PAIRS if pair[0]=='GA-coarse-cold-warm')
        self.assertEqual(declared,('GA-coarse-cold-warm','GA-coarse-cold','warm-GA-coarse','cold-warm'))
        baseline=row('GA-coarse-cold');candidate=row('warm-GA-coarse',True)
        baseline['design_geometry']=candidate['design_geometry']={'design':'GA'}
        candidate['initialization']={'nearest_mapping':{'method':'nearest-material','qualified_solution':False}}
        candidate['config']['voltage_ramp_iterations']=1
        result=controls.pair_comparison(declared[0],baseline,candidate,declared[3])
        self.assertTrue(result['screen_passed'])
        self.assertEqual(result['candidate_initialization'],candidate['initialization'])
        candidate['config']['phase_change_rate']=300.
        self.assertFalse(controls.pair_comparison(declared[0],baseline,candidate,declared[3])['screen_passed'])

    def test_numeric_screen_preserves_declared_ramp_difference(self):
        baseline=row();candidate=row('warm',True);candidate['config']['voltage_ramp_iterations']=1
        candidate['quantities']={k:v*(1+5e-5) for k,v in candidate['quantities'].items()}
        result=controls.pair_comparison('control',baseline,candidate,'cold-warm')
        self.assertTrue(result['screen_passed']);self.assertTrue(result['mesh_byte_equal'])
        self.assertEqual(result['exact_config_differences'],{'voltage_ramp_iterations':{'baseline':80,'candidate':1}})
        candidate['quantities']['objective']*=1.001
        self.assertFalse(controls.pair_comparison('control',baseline,candidate,'cold-warm')['screen_passed'])

    def test_wrong_physics_mesh_solver_or_initialization_cannot_pass_on_numbers_alone(self):
        for change in ('physics','mesh','solver','initialization'):
            with self.subTest(change=change):
                baseline=row();candidate=row('warm',True)
                if change=='physics':candidate['config']['phase_change_rate']=1000.
                elif change=='mesh':candidate['input_sha256']['constant/polyMesh/points']='different'
                elif change=='solver':candidate['input_sha256']['solver/Gas.H']='different'
                else:candidate['initialization']=None
                result=controls.pair_comparison('control',baseline,candidate,'cold-warm')
                self.assertTrue(result['numerical_screen_passed']);self.assertFalse(result['screen_passed'])

    def test_legacy_bridge_has_effective_old_flags_and_records_changed_sources(self):
        baseline=row('v10');baseline['model_revision']='tapered-pemfc-two-phase-v10'
        candidate=row('v11');candidate['config'].update(controls.LEGACY_FLAGS)
        candidate['input_sha256']['solver/Gas.H']='new-conditional-source'
        result=controls.pair_comparison('legacy',baseline,candidate,'legacy-bridge')
        self.assertTrue(result['screen_passed']);self.assertFalse(result['solver_sources_byte_equal'])
        self.assertEqual(set(result['exact_config_differences']),set(controls.LEGACY_FLAGS))
        candidate['config']['gas_velocity_frame']='mass_average'
        self.assertFalse(controls.pair_comparison('legacy',baseline,candidate,'legacy-bridge')['screen_passed'])

    def test_missing_case_is_explicitly_incomplete(self):
        result=controls.pair_comparison('control',row(),{'label':'warm','status':'pending'},'cold-warm')
        self.assertEqual(result['status'],'incomplete');self.assertFalse(result['screen_passed'])

    def test_pending_failed_and_ambiguous_cases_are_never_extracted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.assertEqual(controls.inspect_case(root,'missing')['status'],'missing')
            (root/'pending').mkdir();(root/'pending/case.json').write_text('{}')
            (root/'failed').mkdir();(root/'failed/case.json').write_text('{}');(root/'failed/result.json').write_text(json.dumps({'status':'failed'}))
            for i in range(2):
                d=root/'ambiguous'/f'P011-{i}';d.mkdir(parents=True);(d/'case.json').write_text('{}')
            with patch.object(controls,'CaseEvaluator') as extractor:
                for label in ('missing','pending','failed','ambiguous'):
                    state=controls.inspect_case(root,label);record,audit,manifest=controls.audit_current(state)
                    self.assertIsNone(audit);self.assertIsNone(manifest);self.assertNotEqual(record['status'],'audited')
                extractor.assert_not_called()


if __name__=='__main__':unittest.main()
