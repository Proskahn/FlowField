"""Warm-start transfer must respect material interfaces and immutable cases."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from flowfield.problems.level1_small_continuous.p011 import geometry
from flowfield.problems.level1_small_continuous.p011.case import generate_case
from flowfield.problems.level1_small_continuous.p011.config import TaperedConfig,decode,normalized,REFERENCE_WIDTHS

SCRIPT = Path(__file__).resolve().parents[1]/'scripts/initialize_p011_from_case.py'
spec = importlib.util.spec_from_file_location('p011_initializer', SCRIPT)
init = importlib.util.module_from_spec(spec);spec.loader.exec_module(init)


def manifest_write(case, manifest):
    manifest['config_sha256'] = init.config_hash(manifest)
    (case/'case.json').write_text(json.dumps(manifest,indent=2)+'\n')


def set_field(path, array):
    path.write_text(init.replace_internal(path.read_text(),array))


def fixture(root, source_name='source', target_name='target'):
    source,target = root/source_name,root/target_name
    c = TaperedConfig(mesh='coarse')
    # Tiny structured but tapered meshes; this patch only affects fixture
    # generation in this process, never production sources or real cases.
    with patch.dict(geometry.RESOLUTION,{'coarse':(2,2,1,2,1,1,2,2)}):
        generate_case(source,decode(normalized(REFERENCE_WIDTHS['IGA']),c),c)
    tc = TaperedConfig(mesh='coarse',voltage_ramp_iterations=1)
    original_fractions = geometry._fractions
    def fractions(n,**kwargs):
        if n==3: kwargs=dict(kwargs,expansion=8.)
        return original_fractions(n,**kwargs)
    with patch.dict(geometry.RESOLUTION,{'coarse':(2,2,1,2,1,1,3,3)}),patch.object(geometry,'_fractions',side_effect=fractions):
        generate_case(target,decode(normalized(REFERENCE_WIDTHS['IGA']),tc),tc)
    a = init.mesh(source,source/'0');n = a['cells'];mat=a['material'];z=a['centers'][:,2]
    ii,jj=a['logical'][:,:2].T
    profile=mat*1000+ii*100+jj*10+2e5*z
    saved=source/'100';saved.mkdir()
    for name in (*init.FIELDS,'material'):
        (saved/name).write_bytes((source/'0'/name).read_bytes())
    set_field(saved/'p',profile)
    set_field(saved/'U',np.column_stack((profile,profile*2,-profile)))
    # Species sum varies by column but is preserved by common convex weights.
    gas=np.isin(mat,(1,2,3,5,6,7));yw=np.zeros(n);yr=np.zeros(n)
    yw[gas]=.2+20*z[gas];yr[gas]=np.where(mat[gas]>=5,1-yw[gas],.3-yw[gas])
    set_field(saved/'yw',yw);set_field(saved/'yr',yr)
    sm=json.loads((source/'case.json').read_text())
    (source/'bin').mkdir();(source/'bin/flowfieldP011Foam').write_bytes(b'unit-test fixture binary; never executed')
    status=source/'postProcessing/p011';status.mkdir(parents=True)
    (status/'status.json').write_text(json.dumps(dict(converged=True,iteration=100,cells=n,processes=1)))
    result=dict(sm,status='ok',mesh_validation=dict(passed=True),metrics=dict(iteration=100),
                solver_binary_sha256=init.sha(source/'bin/flowfieldP011Foam'))
    (source/'result.json').write_text(json.dumps(result));(source/'.execution-started').write_text('fixture only')
    return source,target,a


class P011InitializerTests(unittest.TestCase):
    def test_explicit_nearest_material_supports_new_columns_only_within_same_model(self):
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            source,target,a=fixture(Path(tmp));shutil.rmtree(target)
            config=TaperedConfig(mesh='coarse',voltage_ramp_iterations=1)
            design=json.loads((source/'design.json').read_text())
            with patch.dict(geometry.RESOLUTION,{'coarse':(3,3,1,2,1,1,3,3)}):
                generate_case(target,decode(design['normalized_design'],config),config)
            b=init.mesh(target,target/'0');self.assertNotEqual((a['nx'],a['ny']),(b['nx'],b['ny']))
            original={name:(target/'0'/name).read_text() for name in init.FIELDS}
            source_hashes={str(p.relative_to(source)):init.sha(p) for p in source.rglob('*') if p.is_file()}
            with self.assertRaisesRegex(ValueError,'nx, ny'):init.initialize(source,target)
            info=init.initialize(source,target,mapping_method='nearest-material')
            source_p=init.values((source/'100/p').read_text(),'internalField',a['cells'])
            actual=init.values((target/'0/p').read_text(),'internalField',b['cells'])
            for material in range(9):
                self.assertTrue(set(actual[b['material']==material])<=set(source_p[a['material']==material]))
            velocity=init.values((target/'0/U').read_text(),'internalField',b['cells'],3)
            np.testing.assert_allclose(velocity,np.column_stack((actual,2*actual,-actual)))
            for name in init.FIELDS:
                self.assertEqual(init.INTERNAL.sub('<internal>',original[name]),init.INTERNAL.sub('<internal>',(target/'0'/name).read_text()))
            self.assertFalse(info['nearest_mapping']['conservative_transfer'])
            self.assertFalse(info['qualified_solution']);self.assertTrue(info['requires_full_new_CFD_qualification'])
            self.assertEqual(source_hashes,{str(p.relative_to(source)):init.sha(p) for p in source.rglob('*') if p.is_file()})

    def test_nearest_material_refuses_cross_revision_and_physical_changes(self):
        for change in ('revision','physical'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as tmp:
                source,target,_=fixture(Path(tmp));m=json.loads((target/'case.json').read_text())
                if change=='revision':m['model_revision']='different-model'
                else:m['config']['phase_change_rate']*=2
                manifest_write(target,m);before=init.sha(target/'case.json')
                with self.assertRaises(ValueError):init.initialize(source,target,mapping_method='nearest-material')
                self.assertEqual(before,init.sha(target/'case.json'))

    def test_tapered_mapping_preserves_material_interfaces_bounds_and_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,target,a=fixture(Path(tmp));b=init.mesh(target,target/'0')
            old={f:(target/'0'/f).read_text() for f in (*init.FIELDS,'material')}
            source_hashes={str(p.relative_to(source)):init.sha(p) for p in source.rglob('*') if p.is_file()}
            info=init.initialize(source,target)
            actual=init.values((target/'0/p').read_text(),'internalField',b['cells'])
            for c,(i,j,_) in enumerate(b['logical']):
                selected=(a['logical'][:,0]==i)&(a['logical'][:,1]==j)&(a['material']==b['material'][c])
                clamped=np.clip(b['centers'][c,2],a['centers'][selected,2].min(),a['centers'][selected,2].max())
                expected=b['material'][c]*1000+i*100+j*10+2e5*clamped
                self.assertAlmostEqual(actual[c],expected,places=9)
            u=init.values((target/'0/U').read_text(),'internalField',b['cells'],3)
            np.testing.assert_allclose(u,np.column_stack((actual,actual*2,-actual)),rtol=1e-14)
            for f in init.FIELDS:
                self.assertEqual(init.INTERNAL.sub('<internal>',old[f]),
                                 init.INTERNAL.sub('<internal>',(target/'0'/f).read_text()))
            self.assertEqual(old['material'],(target/'0/material').read_text())
            yr=init.values((target/'0/yr').read_text(),'internalField',b['cells'])
            yw=init.values((target/'0/yw').read_text(),'internalField',b['cells'])
            anode=np.isin(b['material'],(5,6,7));cathode=np.isin(b['material'],(1,2,3))
            np.testing.assert_allclose((yr+yw)[anode],1.,atol=1e-15)
            np.testing.assert_allclose((yr+yw)[cathode],.3,atol=1e-15)
            self.assertTrue((yr>=0).all() and (yw>=0).all())
            self.assertGreater(info['endpoint_extrapolated_cells'],0)
            self.assertEqual(info['numerical_setting_differences']['voltage_ramp_iterations'],dict(source=80,target=1))
            self.assertFalse(info['qualified_solution']);init.verify_manifest(target)
            self.assertEqual(source_hashes,{str(p.relative_to(source)):init.sha(p) for p in source.rglob('*') if p.is_file()})
            with self.assertRaisesRegex(ValueError,'already initialized'): init.initialize(source,target)

    def test_all_used_destination_markers_refused_without_writes(self):
        for marker in ('.execution-started','.initialization-in-progress','bin','log.checkMesh','log.wmake','postProcessing','result.json','1'):
            with self.subTest(marker=marker),tempfile.TemporaryDirectory() as tmp:
                source,target,_=fixture(Path(tmp))
                if marker in ('bin','postProcessing','1'): (target/marker).mkdir()
                else: (target/marker).write_text('used')
                before={str(p.relative_to(target)):init.sha(p) for p in target.rglob('*') if p.is_file()}
                with self.assertRaises(ValueError): init.initialize(source,target)
                self.assertEqual(before,{str(p.relative_to(target)):init.sha(p) for p in target.rglob('*') if p.is_file()})

    def test_corrupted_source_input_binary_or_unqualified_result_refused(self):
        for alteration in ('input','binary','failed','unconverged'):
            with self.subTest(alteration=alteration),tempfile.TemporaryDirectory() as tmp:
                source,target,_=fixture(Path(tmp));before=init.sha(target/'case.json')
                if alteration=='input': (source/'0/p').write_text('changed')
                elif alteration=='binary': (source/'bin/flowfieldP011Foam').write_text('changed')
                elif alteration=='failed':
                    p=source/'result.json';d=json.loads(p.read_text());d['status']='failed';p.write_text(json.dumps(d))
                else:
                    p=source/'postProcessing/p011/status.json';d=json.loads(p.read_text());d['converged']=False;p.write_text(json.dumps(d))
                with self.assertRaises(ValueError): init.initialize(source,target)
                self.assertEqual(before,init.sha(target/'case.json'))

    def test_physical_config_difference_and_target_input_corruption_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,target,_=fixture(Path(tmp));tm=json.loads((target/'case.json').read_text())
            tm['config']['exchange_current_anode']*=2;manifest_write(target,tm)
            with self.assertRaisesRegex(ValueError,'Physical configuration'): init.initialize(source,target)
        with tempfile.TemporaryDirectory() as tmp:
            source,target,_=fixture(Path(tmp));(target/'0/U').write_text('changed')
            with self.assertRaisesRegex(ValueError,'hash mismatch'): init.initialize(source,target)

    def test_mismatched_logical_columns_and_material_columns_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,target,a=fixture(Path(tmp));b=init.mesh(target,target/'0')
            bad=copy.deepcopy(b);bad['nx']+=1
            with self.assertRaisesRegex(ValueError,'nx, ny'): init.mapping(a,bad)
            bad=copy.deepcopy(b);bad['material'][bad['material']==4]=3
            with self.assertRaisesRegex(ValueError,'material columns'): init.mapping(a,bad)

    def test_stale_saved_iteration_and_changed_material_refused(self):
        for alteration in ('newtime','material'):
            with self.subTest(alteration=alteration),tempfile.TemporaryDirectory() as tmp:
                source,target,a=fixture(Path(tmp))
                if alteration=='newtime': (source/'101').mkdir()
                else:
                    changed=a['material'].copy();changed[0]=1;set_field(source/'100/material',changed)
                with self.assertRaises(ValueError): init.initialize(source,target)

    def test_write_failure_rolls_back_all_initial_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,target,_=fixture(Path(tmp))
            before={str(p.relative_to(target)):init.sha(p) for p in target.rglob('*') if p.is_file()}
            original_write=init.atomic_write;calls=0
            def failing_write(path,data):
                nonlocal calls
                calls+=1
                if calls==3: raise OSError('simulated interrupted commit')
                original_write(path,data)
            with patch.object(init,'atomic_write',side_effect=failing_write):
                with self.assertRaisesRegex(OSError,'simulated'):init.initialize(source,target)
            self.assertEqual(before,{str(p.relative_to(target)):init.sha(p) for p in target.rglob('*') if p.is_file()})
            self.assertFalse((target/'.initialization-in-progress').exists())
            init.verify_manifest(target)


if __name__=='__main__': unittest.main()
