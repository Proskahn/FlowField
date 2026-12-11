#!/usr/bin/env python3
"""Plot qualified P012 saved fields without running or modifying CFD cases."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flowfield.problems.level4_high_dimensional_topology.p012 import TopologyConfig,P012Problem
from flowfield.problems.level4_high_dimensional_topology.p012.mesh import mesh_description
from flowfield.problems.level4_high_dimensional_topology.p012.metrics import values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',nargs='+',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    fig,axes=plt.subplots(len(a.cases),3,figsize=(12,3.8*len(a.cases)),squeeze=False,layout='constrained')
    for row,case in enumerate(a.cases):
        manifest=json.loads((case/'case.json').read_text());c=TopologyConfig(**manifest['config'])
        r=P012Problem(config=c).extract_results(case);metrics=r['metrics'];step=case/str(metrics['iteration'])
        mesh=mesh_description(c);x,y=map(np.asarray,(mesh['x'],mesh['y']))
        temp=values((step/'T').read_text(),'internalField',len(mesh['cells']))
        pressure=c.density*values((step/'p').read_text(),'internalField',len(mesh['cells']))
        U=values((step/'U').read_text(),'internalField',len(mesh['cells']),3)
        fields=(temp,pressure,np.linalg.norm(U,axis=1)*1000)
        for ax,field,title,cmap in zip(axes[row],fields,('Temperature [K]','Pressure [Pa]','Speed [mm/s]'),('inferno','viridis','cividis')):
            data=np.full((len(y)-1,len(x)-1),np.nan)
            for v,(i,j,k) in zip(field,mesh['cells']):data[j,i]=v
            image=ax.pcolormesh(x*1000,y*1000,np.ma.masked_invalid(data),cmap=cmap,shading='flat')
            ax.plot([0,100,100,0,0],[0,0,100,100,0],color='gray',lw=.8,ls='--')
            ax.set_aspect('equal');ax.set_title(f'{c.geometry} | {title}'+(f'\nRe = {c.reynolds:g}; inlet = {c.inlet_speed*1000:.3f} mm/s' if title=='Temperature [K]' else ''),fontsize=11)
            ax.set_xlabel('x [mm]');ax.set_ylabel('y [mm]')
            fig.colorbar(image,ax=ax,shrink=.79,pad=.02)
    fig.suptitle('P012: qualified 2D cooling-topology baselines\nUniform design fraction 0.5; declared reconstruction inputs; not the published 3D layouts',fontsize=14)
    a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=160);plt.close(fig)


if __name__=='__main__':main()
