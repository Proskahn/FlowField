import json,shutil,re,os,subprocess,time,uuid
from pathlib import Path
out=Path('/Users/zhuang/FlowField/runs/p011-relaxation-pressure-fix-v7-20261204');manifest=json.loads((out/'manifest.json').read_text())
name='coarse-alpha-0.35';case=out/name
for folder in ('constant','system'):shutil.copytree(out/'production-coarse'/folder,case/folder)
(case/'0').mkdir()
prop=case/'constant/modelProperties';text,n=re.subn(r'(?m)^velocity_relaxation\s+[^;]+;','velocity_relaxation 0.35;',prop.read_text());assert n==1;prop.write_text(text)
source=next(c for c in manifest['cases'] if c['name']=='coarse-alpha-0.25');cfg=dict(source['config']);cfg['velocity_relaxation']=.35;manifest['cases'].append(dict(source,name=name,config=cfg));(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
for name in ['coarse-alpha-0.35','fine-alpha-0.25','fine-alpha-0.5']:
 container='flowfield-p011-relax-'+uuid.uuid4().hex;start=time.monotonic();print(name,'started',flush=True)
 args=['docker','run','--name',container,'--rm','--pull','never','--init','--cpus','1','--user',f'{os.getuid()}:{os.getgid()}','--env','HOME=/tmp','--env','USER=foam','--env','OMP_NUM_THREADS=1','--env','OPENBLAS_NUM_THREADS=1','--env','MKL_NUM_THREADS=1','--mount',f'type=bind,source={out},target=/work','--entrypoint','/bin/bash',manifest['image_id'],'-c',f'source /usr/lib/openfoam/openfoam2312/etc/bashrc || exit $?; blockMesh -case /work/{name} > /work/{name}/log.blockMesh 2>&1 && /work/bin/p011Hydraulics -case /work/{name}']
 try:
  with (out/f'log.{name}').open('x') as stream:r=subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,timeout=600)
 except BaseException:
  subprocess.run(['docker','rm','-f',container],capture_output=True,timeout=30);raise
 print(name,'exit',r.returncode,'seconds',time.monotonic()-start,flush=True)
summary=[]
for item in manifest['cases']:
 result=out/item['name']/'hydraulics-result.json'
 summary.append(dict(name=item['name'],alpha=item['config']['velocity_relaxation'],mesh_cells=item['cells'],**json.loads(result.read_text())) if result.exists() else dict(name=item['name'],alpha=item['config']['velocity_relaxation'],converged=False,failure='diverged, SIGFPE; inspect retained log'))
(out/'summary-with-failures.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)
