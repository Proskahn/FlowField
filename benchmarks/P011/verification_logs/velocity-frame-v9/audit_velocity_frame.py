#!/usr/bin/env python3
"""Read-only molar-to-mass velocity diagnostics from completed P011 fields.

No CFD is executed and no case is changed. Face flux conversion is exact for
the saved discrete species fluxes; cell vectors are area-weighted least-squares
reconstructions, not a new converged momentum solution.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from flowfield.problems.level1_small_continuous.p011 import metrics as m


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(x, selected, weights):
    y = np.asarray(x)[selected]
    w = weights[selected]
    order = np.argsort(y)
    cumulative = np.cumsum(w[order]) / w.sum()
    return dict(mean=float(np.average(y, weights=w)),
                rms=float(np.sqrt(np.average(y*y, weights=w))),
                minimum=float(y.min()), maximum=float(y.max()),
                p95=float(y[order][np.searchsorted(cumulative, .95)]))


def audit(case):
    manifest = json.loads((case/'case.json').read_text())
    cfg = SimpleNamespace(**manifest['config'])
    status = json.loads((case/'postProcessing/p011/status.json').read_text())
    if not status['converged']:
        raise ValueError(f'Incomplete case: {case}')
    latest = case/str(status['iteration'])
    a = m.mesh_arrays(case, manifest['design_geometry'], cfg)
    mat, vol, o, n = a['material'], a['volumes'], a['o'], a['n']
    nc, nf = len(mat), len(o)
    inter = n >= 0
    gas = np.isin(mat, (1, 2, 3, 5, 6, 7))
    an = mat >= 5
    active = gas[o] & ((n < 0) | gas[np.maximum(n, 0)])
    names = ('material', 'T', 's', 'p', 'yr', 'yw', 'srcReact', 'srcVapor')
    fields = {name: m.values((latest/name).read_text(), 'internalField', nc)
              for name in names}
    u = m.values((latest/'U').read_text(), 'internalField', nc, 3)
    if not np.array_equal(mat, fields['material']):
        raise ValueError('Saved material does not match prescribed geometry')
    def surface(name):
        text = (latest/name).read_text()
        q = np.zeros(nf)
        q[:a['ni']] = m.values(text, 'internalField', a['ni'])
        for patch, idx in a['patches'].items():
            q[idx] = m.values(m.block(text, patch), 'value', len(idx))
        return q
    qg, qr, qw = [surface('phi'+name) for name in ('Gas', 'React', 'Vapor')]
    qn = np.where(an[o], 0., qg-qr-qw)
    ct = cfg.outlet_pressure/(m.R*fields['T'])
    cf = ct[o].copy()
    cf[inter] = 2/(1/ct[o[inter]] + 1/ct[n[inter]])
    donor = np.where(inter & (qg < 0), n, o)
    xr, xw = fields['yr'][donor].copy(), fields['yw'][donor].copy()
    xin = (manifest['design_geometry']['humidity_percent']*.01
           *m.saturation_pressure(cfg.temperature_K)/cfg.outlet_pressure)
    for patch, idx in a['patches'].items():
        if patch.endswith(('Inlet','Outlet')):
            boundary = idx if patch.endswith('Inlet') else idx[qg[idx] < 0]
            xw[boundary] = xin
            xr[boundary] = (1-xin)*(1 if patch.startswith('anode') else .21)
    xn = np.where(an[o], 0., 1-xr-xw)
    jr, jw, jn = qr-xr*qg, qw-xw*qg, qn-xn*qg
    mr = np.where(an[o], .002, .032)
    molar_mass_face = mr*xr + .018*xw + .028*xn
    rho_face = cf*molar_mass_face
    mass_diffusion = mr*jr + .018*jw + .028*jn
    total_mass = mr*qr + .018*qw + .028*qn
    adv_mass = molar_mass_face*qg
    velocity_normal = np.zeros(nf)
    velocity_normal[active] = mass_diffusion[active]/(rho_face[active]*a['area'][active])
    # Area-weighted fit of all face-normal velocities. Both owner/neighbour
    # use the same normal/flux orientation, giving the same physical vector.
    idx = np.flatnonzero(active)
    cells = np.concatenate((o[idx], n[idx[inter[idx]]]))
    fi = np.concatenate((idx, idx[inter[idx]]))
    normal, weight = a['normal'][fi], a['area'][fi]
    matrix = np.zeros((nc, 3, 3))
    rhs = np.zeros((nc, 3))
    rhs_u = np.zeros((nc, 3))
    for i in range(3):
        rhs[:, i] = np.bincount(cells, weight*normal[:, i]*velocity_normal[fi], minlength=nc)
        rhs_u[:, i] = np.bincount(cells, normal[:, i]*qg[fi]/cf[fi], minlength=nc)
        for j in range(3):
            matrix[:, i, j] = np.bincount(cells, weight*normal[:, i]*normal[:, j], minlength=nc)
    delta = np.zeros((nc, 3)); uface = np.zeros((nc, 3))
    delta[gas] = np.linalg.solve(matrix[gas], rhs[gas, :, None])[:, :, 0]
    uface[gas] = np.linalg.solve(matrix[gas], rhs_u[gas, :, None])[:, :, 0]
    speed, delta_speed = np.linalg.norm(u, axis=1), np.linalg.norm(delta, axis=1)
    result = dict(case_directory=str(case.resolve()), revision=manifest['model_revision'],
                  mesh=cfg.mesh, final_iteration=status['iteration'],
                  face_mass_conversion_max_error_kg_s=float(np.max(np.abs(total_mass-adv_mass-mass_diffusion))),
                  molar_diffusion_sum_max_mol_s=float(np.max(np.abs(jr+jw+jn))),
                  regions={}, ports={}, axial_planes={}, input_hashes={})
    for code, name in [(1,'cathode_channel'), (2,'cathode_GDL'), (3,'cathode_CL'),
                       (5,'anode_CL'), (6,'anode_GDL'), (7,'anode_channel')]:
        mask = mat == code
        result['regions'][name] = dict(
            U_molar_norm_m_s=stats(speed, mask, vol),
            delta_U_mass_minus_molar_norm_m_s=stats(delta_speed, mask, vol),
            ratio_volume_mean_norms=float(np.average(delta_speed[mask], weights=vol[mask])
                                        /np.average(speed[mask], weights=vol[mask])),
            delta_U_components_mean_m_s=np.average(delta[mask], axis=0, weights=vol[mask]).tolist(),
            delta_U_axial_absolute_m_s=stats(np.abs(delta[:,0]), mask, vol),
            pressure_Pa=stats(fields['p'], mask, vol),
            U_face_reconstruction_difference_m_s=stats(np.linalg.norm(uface-u,axis=1), mask, vol))
        if code not in (1, 7):
            mu = cfg.hydrogen_viscosity if code >= 5 else cfg.air_viscosity
            permeability = cfg.permeability_cl if code in (3, 5) else cfg.permeability_gdl
            darcy_delta_gradient = mu*delta[:,2]/(permeability*(1-fields['s'])**3)
            thickness = (.0129 if code in (3,5) else .3)*1e-3
            result['regions'][name]['frozen_field_transverse_Darcy_delta_p_scale_Pa'] = (
                float(np.average(darcy_delta_gradient[mask], weights=vol[mask])*thickness))
    for patch, idx in a['patches'].items():
        if patch.endswith(('Inlet','Outlet')):
            result['ports'][patch] = dict(total_molar_flow_mol_s=float(qg[idx].sum()),
                actual_total_mass_flow_kg_s=float(total_mass[idx].sum()),
                diffusive_mass_flow_kg_s=float(mass_diffusion[idx].sum()),
                area_m2=float(a['area'][idx].sum()))
    # Streamwise cut faces are normal to x in this mapped topology. Summed
    # flux ratios assess axial channel transport without near-stagnation ratios.
    for code, label in [(1,'cathode'), (7,'anode')]:
        mask = inter & (mat[o] == code) & (mat[np.maximum(n,0)] == code) & (np.abs(a['normal'][:,0]) > .99999)
        planes = []
        for xpos in np.unique(np.round(a['face_centers'][mask,0], 12)):
            ii = np.flatnonzero(mask & (np.abs(a['face_centers'][:,0]-xpos)<1e-11))
            sign = np.sign(a['normal'][ii,0])
            mass_adv = float((adv_mass[ii]*sign).sum())
            mass_diff = float((mass_diffusion[ii]*sign).sum())
            planes.append(dict(x_m=float(xpos), advective_mass_kg_s=mass_adv,
                diffusive_mass_kg_s=mass_diff, ratio=mass_diff/mass_adv))
        result['axial_planes'][label] = planes
    def div(q):
        return np.bincount(o, weights=q, minlength=nc)-np.bincount(n[inter], weights=q[inter], minlength=nc)
    src_mass = np.where(an,.002,.032)*fields['srcReact']+.018*fields['srcVapor']
    scale = np.sum(vol[gas]*np.abs(src_mass[gas]))
    result['mass_balance'] = dict(
        species_weighted_flux_residual_l1_relative=float(np.abs(div(total_mass)-vol*src_mass)[gas].sum()/scale),
        rho_Umolar_advective_only_residual_l1_relative=float(np.abs(div(adv_mass)-vol*src_mass)[gas].sum()/scale),
        normalization_absolute_source_kg_s=float(scale))
    for path in [case/'case.json', *(latest/name for name in names), latest/'U',
                 latest/'phiGas', latest/'phiReact', latest/'phiVapor',
                 *(case/'constant/polyMesh'/name for name in ('points','faces','owner','neighbour','boundary'))]:
        result['input_hashes'][str(path.resolve())] = sha(path)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cases', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = dict(scope='Read-only velocity-frame conversion; not a new momentum/CFD solution.',
               formula='u_mass = u_molar + sum_i(M_i J_i)/rho; J_i = N_i - x_i N_total.',
               sources=[
                   'https://goldbook.iupac.org/terms/view/M03711/plain',
                   'https://doc.comsol.com/6.4/doc/com.comsol.help.cfd/cfd_ug_chemsptrans.11.154.html',
                   'https://cantera.org/stable/python/transport.html'],
               cases=[audit(p) for p in args.cases])
    args.output.write_text(json.dumps(out, indent=2)+'\n')
    for r in out['cases']:
        print(r['case_directory'])
        for name, row in r['regions'].items():
            print(name, 'Umean', row['U_molar_norm_m_s']['mean'],
                  'delta_mean', row['delta_U_mass_minus_molar_norm_m_s']['mean'],
                  'ratio', row['ratio_volume_mean_norms'])
