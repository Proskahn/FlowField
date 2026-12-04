import json,shutil,re,sys,hashlib,difflib
from pathlib import Path
sys.path.insert(0,str(Path('/Users/zhuang/FlowField/tests/openfoam')))
import p011_hydraulics as h
out=Path('/Users/zhuang/FlowField/runs/p011-relaxation-pressure-fix-v7-20261204')
manifest=h.prepare(out,'opencfd/openfoam-default:2312',1800,'production-aspect')
source=out/'source/Gas.H';before=source.read_text()
old='forAll(mat,c)if(channel(c)){label a=node[c];rAU[c]=mesh.V()[c]*relax/diagonal[a];H[c][d]=(rhs[d][a]+(1/relax-1)*diagonal[a]*old[a]-off[a])*relax/diagonal[a];}}'
new='''// Physical unrelaxed diagonal in pressure interpolation: relaxation remains
  // only in the momentum predictor, so converged face fluxes and port pressure
  // cannot retain an artificial dependence on the iteration parameter.
  forAll(mat,c)if(channel(c)){label a=node[c];rAU[c]=mesh.V()[c]/diagonal[a];H[c][d]=(rhs[d][a]-off[a])/diagonal[a];}}'''
assert before.count(old)==1
source.write_text(before.replace(old,new));after=source.read_text()
(out/'test-only-pressure-interpolation.patch').write_text(''.join(difflib.unified_diff(before.splitlines(keepends=True),after.splitlines(keepends=True),fromfile='production/Gas.H',tofile='test-only/Gas.H')))
manifest['executed_header_sha256']['Gas.H']=hashlib.sha256(source.read_bytes()).hexdigest()
manifest['test_only_pressure_interpolation']='Unrelaxed physical rAU/H for pressure; relaxed momentum predictor retained. Production checkout unchanged.'
basecases={c['name']:c for c in manifest['cases']};cases=[]
for level,alpha in [('coarse',.25),('coarse',.5),('coarse',.65),('fine',.25),('fine',.5)]:
 original='production-'+level;name=level+'-alpha-'+str(alpha)
 shutil.copytree(out/original,out/name)
 config=dict(basecases[original]['config']);config['velocity_relaxation']=alpha
 prop=out/name/'constant/modelProperties';text=prop.read_text();text,n=re.subn(r'(?m)^velocity_relaxation\s+[^;]+;',f'velocity_relaxation {alpha};',text);assert n==1;prop.write_text(text)
 cases.append(dict(basecases[original],name=name,config=config))
manifest['cases']=cases
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
h.execute(out,manifest)
