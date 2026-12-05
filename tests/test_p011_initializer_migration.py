"""Pinned historical-code audits are required for an explicit v11 initial guess."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from test_p011_initializer import init,fixture,manifest_write
from flowfield.problems.level1_small_continuous.p011 import geometry
from flowfield.problems.level1_small_continuous.p011.case import generate_case
from flowfield.problems.level1_small_continuous.p011.config import TaperedConfig,decode


def inventory(archive):
    data={str(p.relative_to(archive)):init.sha(p) for p in archive.rglob('*') if p.is_file() and p!=archive/'inventory.json'}
    (archive/'inventory.json').write_text(json.dumps(data))
    return init.sha(archive/'inventory.json')


def archive(root,name,case,source):
    dest=root/name;package=dest/'python-source/flowfield';package.mkdir(parents=True)
    (package/'__init__.py').write_text('')
    # This synthetic extractor is independently staged and executed. It is a
    # fixture for the trust/provenance protocol, never a CFD qualification.
    (package/'evaluation.py').write_text('import json,pathlib\nclass CaseEvaluator:\n def __init__(self,case):pass\n def extract_results(self,path):\n  return json.loads((pathlib.Path(__file__).parent/"expected.json").read_text())\n')
    p011=package/'problems/level1_small_continuous/p011';p011.mkdir(parents=True)
    (p011/'evaluation.py').write_text('CASE=None\n')
    shutil.copytree(case/'solver',p011/'solver')
    manifest=json.loads((case/'case.json').read_text())
    (p011/'config.py').write_text('MODEL_REVISION='+repr(manifest['model_revision'])+'\n')
    if source:
        recorded=json.loads((case/'result.json').read_text())
        expected={k:recorded[k] for k in ('objective','objectives','metrics')}
        (package/'expected.json').write_text(json.dumps(expected))
        (dest/'source').mkdir()
        for name in ('case.json','result.json','design.json'):shutil.copy2(case/name,dest/'source'/name)
        row=dict(label='source',case_directory=str(case.resolve()),numerical_audit_passed=True,
            **{k:manifest[k] for k in ('model_revision','config','config_sha256','cells')},
            solver_binary_sha256=recorded['solver_binary_sha256'],
            final_field_sha256={str(p.relative_to(case)):init.sha(p) for p in (case/'100').iterdir() if p.is_file()})
        (dest/'report.json').write_text(json.dumps(dict(observations=[row])))
    inventory(dest)
    return dest


def migration_fixture(root):
    source,target,_=fixture(root)
    # Migration intentionally permits no remeshing: regenerate the temporary
    # destination fixture on exactly the source mesh topology.
    shutil.rmtree(target);config=TaperedConfig(mesh='coarse',voltage_ramp_iterations=1)
    source_manifest=json.loads((source/'case.json').read_text())
    with patch.dict(geometry.RESOLUTION,{'coarse':(2,2,1,2,1,1,2,2)}):
        generate_case(target,decode(source_manifest['design_geometry']['normalized_design'],config),config)
    sm=json.loads((source/'case.json').read_text());sm['model_revision']='tapered-pemfc-two-phase-v10'
    for key in init.MIGRATION_FLAGS:sm['config'].pop(key)
    # A distinct synthetic historical solver inventory proves that the
    # normal same-solver path cannot authorize cross-model transfer.
    header=source/'solver/Common.H';header.write_text(header.read_text()+'\n// synthetic historical fixture\n')
    sm['input_sha256']['solver/Common.H']=init.sha(header)
    manifest_write(source,sm);sm=json.loads((source/'case.json').read_text())
    result=json.loads((source/'result.json').read_text());result.update(sm)
    result.update(objective=.5,objectives={'loss':.5})
    (source/'result.json').write_text(json.dumps(result))
    sa=archive(root,'old-archive',source,True);ta=archive(root,'new-archive',target,False)
    protocol=root/'migration.json'
    protocol.write_text(json.dumps(dict(protocol=init.MIGRATION_PROTOCOL,
        source_archive=dict(path=str(sa),inventory_sha256=init.sha(sa/'inventory.json'),python_source='python-source'),
        target_archive=dict(path=str(ta),inventory_sha256=init.sha(ta/'inventory.json'),python_source='python-source'))))
    return source,target,protocol,sa,ta


def repin(protocol,key,archive):
    data=json.loads(protocol.read_text());data[key]['inventory_sha256']=inventory(archive);protocol.write_text(json.dumps(data))


class P011InitializerMigrationTests(unittest.TestCase):
    def test_migration_cannot_be_combined_with_nearest_material(self):
        with self.assertRaisesRegex(ValueError,'exact-mesh column'):
            init.initialize('unused-source','unused-target',v11_migration_protocol='unused.json',mapping_method='nearest-material')

    def test_strict_default_refuses_migration_and_explicit_protocol_records_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,target,protocol,sa,ta=migration_fixture(Path(tmp))
            before={str(p.relative_to(source)):init.sha(p) for p in source.rglob('*') if p.is_file()}
            with self.assertRaisesRegex(ValueError,'Physical configuration'):init.initialize(source,target)
            result=init.initialize(source,target,v11_migration_protocol=protocol)
            migration=result['model_migration']
            self.assertEqual(migration['source_independent_audit']['objective'],.5)
            self.assertEqual(set(migration['changed_model_flags']),set(init.MIGRATION_FLAGS))
            self.assertIn('not frame-equivalent',migration['interpretation'])
            self.assertEqual(len(migration['exact_mesh_and_material_sha256']),6)
            self.assertEqual(set(result['numerical_setting_differences']),{'voltage_ramp_iterations'})
            self.assertFalse(result['qualified_solution']);self.assertTrue(result['requires_full_new_CFD_qualification'])
            self.assertEqual(before,{str(p.relative_to(source)):init.sha(p) for p in source.rglob('*') if p.is_file()})
            init.verify_manifest(target)

    def test_changed_frozen_code_or_final_fields_are_refused_without_target_writes(self):
        for change in ('code','field','inventory','solver'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as tmp:
                source,target,protocol,sa,ta=migration_fixture(Path(tmp));before=init.sha(target/'case.json')
                if change=='code':(sa/'python-source/flowfield/evaluation.py').write_text('raise RuntimeError("tampered")')
                elif change=='field':(source/'100/T').write_text((source/'100/T').read_text()+'\n// changed\n')
                elif change=='inventory':(sa/'inventory.json').write_text('{}')
                else:
                    p=target/'solver/Common.H';p.write_text(p.read_text()+'\n// changed\n')
                    m=json.loads((target/'case.json').read_text());m['input_sha256']['solver/Common.H']=init.sha(p);manifest_write(target,m)
                    before=init.sha(target/'case.json')
                with self.assertRaises(ValueError):init.initialize(source,target,v11_migration_protocol=protocol)
                self.assertEqual(before,init.sha(target/'case.json'))
                self.assertFalse((target/'.initialization-in-progress').exists())

    def test_independent_historical_extraction_must_match_recorded_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,target,protocol,sa,ta=migration_fixture(Path(tmp));before=init.sha(target/'case.json')
            p=sa/'python-source/flowfield/expected.json';result=json.loads(p.read_text());result['objective']=.7;p.write_text(json.dumps(result))
            repin(protocol,'source_archive',sa)
            with self.assertRaisesRegex(ValueError,'audit/result number differs'):init.initialize(source,target,v11_migration_protocol=protocol)
            self.assertEqual(before,init.sha(target/'case.json'))

    def test_migration_refuses_other_physics_flags_or_mesh_changes(self):
        for change in ('physical','flag','mesh','revision'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as tmp:
                source,target,protocol,sa,ta=migration_fixture(Path(tmp));m=json.loads((target/'case.json').read_text())
                if change=='physical':m['config']['phase_change_rate']*=2
                elif change=='flag':m['config']['gas_velocity_frame']='molar_average'
                elif change=='revision':m['model_revision']='tapered-pemfc-two-phase-v12'
                else:
                    p=target/'0/material';p.write_text(p.read_text()+'\n// altered material serialization\n');m['input_sha256']['0/material']=init.sha(p)
                manifest_write(target,m);before=init.sha(target/'case.json')
                with self.assertRaises(ValueError):init.initialize(source,target,v11_migration_protocol=protocol)
                self.assertEqual(before,init.sha(target/'case.json'))


if __name__=='__main__':unittest.main()
