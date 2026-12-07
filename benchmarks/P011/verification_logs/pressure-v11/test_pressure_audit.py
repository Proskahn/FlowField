"""Numerical definitions only; these tests do not validate the PEMFC model."""
import importlib.util
from pathlib import Path
import math
import tempfile
import unittest

import numpy as np


SPEC = importlib.util.spec_from_file_location('pressure_v11', Path(__file__).with_name('pressure_audit.py'))
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)
check = unittest.TestCase()


def test_square_duct_known_conductance_and_peak_ratio():
    conductance, peak = audit.rectangular_duct(.001, .001)
    # Exact laminar square-duct Poiseuille coefficient and peak/mean ratio.
    assert math.isclose(1e-12/conductance, 28.45415377, rel_tol=1e-8)
    assert math.isclose(peak, 2.096256, rel_tol=1e-6)
    assert audit.rectangular_duct(.002, .001) == audit.rectangular_duct(.001, .002)
    with check.assertRaises(ValueError):
        audit.rectangular_duct(0, .001)


def test_signed_and_absolute_flow_means_remain_distinct_with_backflow():
    row = audit.port_statistics(np.array([10., 2.]), np.array([.5, 1.]),
        np.array([1., 3.]), np.array([-3., 1.]), np.array([-6., 1.]), True)
    assert row['static_area_mean_Pa'] == 4
    assert row['static_abs_volume_flow_mean_Pa'] == 8
    assert row['static_signed_volume_flow_mean_Pa'] == 14
    assert math.isclose(row['static_abs_mass_flow_mean_Pa'], 62/7)
    assert math.isclose(row['static_signed_mass_flow_mean_Pa'], 58/5)
    assert row['counterflow_faces'] == 1
    assert row['gross_inflow_volume_m3_s'] == 3
    assert row['gross_outflow_volume_m3_s'] == 1
    assert row['total_area_mean_Pa']-row['static_area_mean_Pa'] == .875
    assert audit.weighted_mean(np.array([1.,2.]), np.array([-1.,1.])) is None


def test_pressure_work_has_outward_flux_sign_and_distinguishes_unequal_flow():
    work = audit.pressure_work([(np.array([8., 4.]),np.array([-2.,-1.])),
                               (np.array([2.]),np.array([2.]))])
    assert work == 16
    # With unequal inlet/outlet flow, this work depends on a common pressure
    # reference, whereas the difference of normalized port means does not.
    shifted = audit.pressure_work([(np.array([18.,14.]),np.array([-2.,-1.])),
                                  (np.array([12.]),np.array([2.]))])
    assert shifted-work == 10


def test_cross_electrode_range_is_not_invariant_to_independent_reference():
    cathode = [audit.point(0,'cathodeOutlet','boundary_face',0,[0,0,0]),
               audit.point(5,'cathodeInlet','boundary_face',1,[1,0,0])]
    anode = [audit.point(-8,'anode_CL','cell_center',2,[0,1,0],5),
             audit.point(0,'anodeOutlet','boundary_face',3,[1,1,0])]
    whole = audit.range_record(cathode+anode)
    assert whole['range_Pa'] == 13
    assert whole['extrema_in_different_electrodes'] is True
    assert whole['is_cathode_port_pumping_loss'] is False
    shifted = [dict(p,pressure_Pa=p['pressure_Pa']+20) for p in anode]
    assert audit.range_record(cathode+shifted)['range_Pa'] == 20
    assert audit.range_record(cathode)['range_Pa'] == 5
    assert audit.range_record(anode)['range_Pa'] == audit.range_record(shifted)['range_Pa']


def check_strict_metadata_and_case_path_resolution(tmp_path):
    direct = tmp_path/'direct'; direct.mkdir(); (direct/'case.json').write_text('{}')
    assert audit.case_directory(direct) == direct.resolve()
    child = tmp_path/'parent'/'P011-one'; child.mkdir(parents=True); (child/'case.json').write_text('{}')
    assert audit.case_directory(child.parent) == child.resolve()
    other = child.parent/'P011-two'; other.mkdir(); (other/'case.json').write_text('{}')
    with check.assertRaises(ValueError):
        audit.case_directory(child.parent)
    audit.compare({'ok':True,'value':[1.0,None]}, {'ok':True,'value':[1.0,None]}, 'valid')
    for recorded,audited in [(1,True),(float('nan'),1.0),({'x':1,'y':2},{'x':1}),('old','new')]:
        with check.assertRaises(ValueError):
            audit.compare(recorded,audited,'invalid')


def check_input_hashes_reject_mutated_and_escaping_paths(tmp_path):
    path = tmp_path/'input'; path.write_text('before')
    expected = {'input':audit.sha(path)}
    assert audit.verify_hashes(tmp_path,expected) == expected
    path.write_text('after')
    with check.assertRaises(ValueError):
        audit.verify_hashes(tmp_path,expected)
    with check.assertRaises(ValueError):
        audit.verify_hashes(tmp_path,{'../outside':'irrelevant'})


def test_strict_metadata_and_case_path_resolution():
    with tempfile.TemporaryDirectory() as directory:
        check_strict_metadata_and_case_path_resolution(Path(directory))


def test_input_hashes_reject_mutated_and_escaping_paths():
    with tempfile.TemporaryDirectory() as directory:
        check_input_hashes_reject_mutated_and_escaping_paths(Path(directory))


if __name__ == '__main__':
    suite = unittest.TestSuite(unittest.FunctionTestCase(value) for name,value in list(globals().items())
                               if name.startswith('test_') and callable(value))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
