import json,csv,hashlib
from pathlib import Path
import numpy as np
from flowfield.problems.level1_small_continuous.p011.metrics import values
root=Path('/Users/zhuang/FlowField/runs/p011-relaxation-pressure-fix-v7-20261204');rows=json.loads((root/'summary-with-failures.json').read_text());comparisons=[]
for base,other in [('coarse-alpha-0.25','coarse-alpha-0.35'),('coarse-alpha-0.25','coarse-alpha-0.5'),('fine-alpha-0.25','fine-alpha-0.5')]:
 a=next(x for x in rows if x['name']==base);b=next(x for x in rows if x['name']==other);nc=a['cells'];paths=[root/name/str(r['iterations']) for name,r in [(base,a),(other,b)]]
 p=[values((path/'p').read_text(),'internalField',nc) for path in paths];u=[values((path/'U').read_text(),'internalField',nc,3) for path in paths]
 q=[]
 for name in [base,other]:
  with (root/name/'hydraulics-faces.csv').open() as stream:faces=list(csv.DictReader(stream))
  q.append(np.array([float(f['gas_flux_mol_s']) for f in faces]))
 ref_flow=a['inlet_flow_m3_s']*101325/(8.314462618*343.14)
 metrics=dict(port_pressure_relative_difference=abs(a['end_to_end_dp_Pa']/b['end_to_end_dp_Pa']-1),bulk_pressure_gradient_relative_difference=abs(a['interior_gradient_Pa_m']/b['interior_gradient_Pa_m']-1),pressure_field_RMS_difference_normalized_by_analytic_dp=float(np.sqrt(np.mean((p[0]-p[1])**2))/a['analytic_fully_developed_dp_Pa']),velocity_field_relative_L2_difference=float(np.linalg.norm(u[0]-u[1])/np.linalg.norm(u[0])),maximum_face_flux_difference_normalized_by_inlet_flux=float(np.max(np.abs(q[0]-q[1]))/ref_flow))
 checks={key: value<1e-6 for key,value in metrics.items()};comparisons.append(dict(first=base,second=other,metrics=metrics,checks=checks,passed=all(checks.values())))
report=dict(scope='Independent saved-field test of converged invariance to momentum relaxation; no paper-fitting assertion.',tolerance=1e-6,comparisons=comparisons,passed=all(c['passed'] for c in comparisons),stability_limit='Candidate alpha .65 diverged; preserved log and failed result. Stable .25/.35/.5 cases only support those tested settings.',source_patch_sha256=hashlib.sha256((root/'test-only-pressure-interpolation.patch').read_bytes()).hexdigest())
(root/'independent-invariance-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
