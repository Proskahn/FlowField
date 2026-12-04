import json,hashlib,shutil,re,os,subprocess,time,uuid
from pathlib import Path
root=Path('/Users/zhuang/FlowField')
original=root/'runs/p011-reference-investigation-20261204/hydraulics/boundary-consistency'
coarse=root/'runs/p011-reference-investigation-20261204/hydraulics/production-aspect/production-coarse'
out=root/'runs/p011-relaxation-pressure-v7-20261204'
if out.exists():raise FileExistsError(out)
out.mkdir();(out/'source').mkdir()
old=json.loads((original/'manifest.json').read_text())
for src in (original/'source').iterdir():
 if src.is_file():shutil.copy2(src,out/'source'/src.name)
manifest={'source_run':str(original),'source_sha256':old['production_header_sha256'],'binary_sha256':hashlib.sha256((original/'bin/p011Hydraulics').read_bytes()).hexdigest(),'harness_sha256':hashlib.sha256((original/'source/p011_hydraulics.C').read_bytes()).hexdigest(),'image_id':old['image_id'],'cpu_limit':1,'purpose':'Test converged physical-observable invariance under momentum relaxation. Frozen unmodified production channel operator; no source changes or new build.','cases':[]}
for alpha in (.25,.5,.8):
 name=f'alpha-{alpha:g}';case=out/name
 shutil.copytree(coarse/'constant',case/'constant');shutil.copytree(coarse/'system',case/'system');(case/'0').mkdir()
 prop=case/'constant/modelProperties';text=prop.read_text();text,n=re.subn(r'(?m)^velocity_relaxation\s+[^;]+;',f'velocity_relaxation {alpha};',text);assert n==1;prop.write_text(text)
 manifest['cases'].append({'name':name,'velocity_relaxation':alpha,'model_properties_sha256':hashlib.sha256(prop.read_bytes()).hexdigest()})
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
for item in manifest['cases']:
 name=item['name'];container='flowfield-p011-relax-'+uuid.uuid4().hex;start=time.monotonic();print(name,'started',flush=True)
 args=['docker','run','--name',container,'--rm','--pull','never','--init','--cpus','1','--user',f'{os.getuid()}:{os.getgid()}','--env','HOME=/tmp','--env','USER=foam','--env','OMP_NUM_THREADS=1','--env','OPENBLAS_NUM_THREADS=1','--env','MKL_NUM_THREADS=1','--mount',f'type=bind,source={out},target=/work','--mount',f'type=bind,source={original}/bin,target=/solver-bin,readonly','--entrypoint','/bin/bash',manifest['image_id'],'-c',f'source /usr/lib/openfoam/openfoam2312/etc/bashrc || exit $?; /solver-bin/p011Hydraulics -case /work/{name}']
 try:
  with (out/f'log.{name}').open('x') as stream:r=subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,timeout=1800)
 except BaseException:
  subprocess.run(['docker','rm','-f',container],capture_output=True,timeout=30);raise
 print(name,'exit',r.returncode,'seconds',time.monotonic()-start,flush=True)
 if r.returncode:raise RuntimeError('case failed '+name)
results=[dict(**item,**json.loads((out/item['name']/'hydraulics-result.json').read_text())) for item in manifest['cases']]
(out/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results,indent=2),flush=True)
