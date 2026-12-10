"""Versioned nodal mappings -> Eq. 40 projection -> porous properties."""
from bisect import bisect_left, bisect_right
from functools import lru_cache
import math


def project(value,beta):
    return -math.expm1(-beta*value)+value*math.exp(-beta)


def inverse_project(value,beta):
    if not 0<=value<=1:raise ValueError('Projection target must lie in [0,1]')
    if value in (0,1):return float(value)
    lo,hi=0.,1.
    for _ in range(70):
        mid=(lo+hi)/2
        if project(mid,beta)<value:lo=mid
        else:hi=mid
    return (lo+hi)/2


def grid(config):
    factor={'coarse':1,'medium':2,'fine':3}[config.mesh]
    # CFD resolution is independent of nodal design resolution.
    spacing=config.width_m/(32*factor)
    knots=sorted({0.,config.inlet_width_m,config.width_m-config.outlet_width_m,config.width_m})
    x=[0.]
    for a,b in zip(knots,knots[1:]):
        n=math.ceil((b-a)/spacing-1e-12)
        x.extend(a+(b-a)*i/n for i in range(1,n+1))
    y=[config.length_m*j/(64*factor) for j in range(64*factor+1)]
    return x,y


@lru_cache(maxsize=12)
def stencil(config):
    if config.design_mapping == 'bilinear_cell_filter_v1':
        return _bilinear_cell_stencil(config)
    x,y=grid(config);dx=config.width_m/config.design_nx;dy=config.length_m/config.design_ny
    r=config.filter_radius_m;rows=[];areas=[]
    for j in range(len(y)-1):
        cy=(y[j]+y[j+1])/2
        for i in range(len(x)-1):
            cx=(x[i]+x[i+1])/2;entries=[]
            for jj in range(max(0,math.ceil((cy-r)/dy)),min(config.design_ny,math.floor((cy+r)/dy))+1):
                for ii in range(max(0,math.ceil((cx-r)/dx)),min(config.design_nx,math.floor((cx+r)/dx))+1):
                    w=max(0.,1-math.hypot(ii*dx-cx,jj*dy-cy)/r)
                    if w>0:entries.append((jj*(config.design_nx+1)+ii,w))
            total=sum(v for _,v in entries)
            if total<=0:raise ValueError('Filter contains an empty neighborhood')
            rows.append(tuple((n,w/total) for n,w in entries));areas.append((x[i+1]-x[i])*(y[j+1]-y[j]))
    return tuple(rows),tuple(areas)


def _bilinear_cell_stencil(config):
    """Compose bilinear interpolation B and a physical-radius cell filter F.

    Each row of H=F B maps nodal controls to one CFD cell before projection.
    F uses cone weights times source-cell area, normalized at the boundaries.
    The cell itself is always in its filter, independent of control spacing.
    No CFD mesh, port, filter radius or projection setting depends on N.
    """
    x,y=grid(config)
    cx=[(a+b)/2 for a,b in zip(x,x[1:])]
    cy=[(a+b)/2 for a,b in zip(y,y[1:])]
    nx=len(cx);r=config.filter_radius_m
    areas=[(b-a)*(d-c) for c,d in zip(y,y[1:]) for a,b in zip(x,x[1:])]
    interpolation=[]
    for yy in cy:
        sy=yy/config.length_m*config.design_ny
        j=min(int(sy),config.design_ny-1);fy=sy-j
        for xx in cx:
            sx=xx/config.width_m*config.design_nx
            i=min(int(sx),config.design_nx-1);fx=sx-i
            base=j*(config.design_nx+1)+i
            interpolation.append(((base,(1-fx)*(1-fy)),(base+1,fx*(1-fy)),
                (base+config.design_nx+1,(1-fx)*fy),(base+config.design_nx+2,fx*fy)))
    rows=[]
    for yy in cy:
        for xx in cx:
            combined={}
            for j in range(bisect_left(cy,yy-r),bisect_right(cy,yy+r)):
                for i in range(bisect_left(cx,xx-r),bisect_right(cx,xx+r)):
                    weight=max(0.,1-math.hypot(cx[i]-xx,cy[j]-yy)/r)*areas[j*nx+i]
                    if weight <= 0:continue
                    for node,bilinear_weight in interpolation[j*nx+i]:
                        if bilinear_weight > 0:
                            combined[node]=combined.get(node,0.)+weight*bilinear_weight
            total=sum(combined.values())
            if total <= 0:raise ValueError('Scalable filter contains an empty neighborhood')
            rows.append(tuple((node,weight/total) for node,weight in sorted(combined.items())))
    return tuple(rows),tuple(areas)


def decode(values,config):
    rows,areas=stencil(config)
    filtered=[sum(values[n]*w for n,w in row) for row in rows]
    indicator=[project(v,config.projection_beta) for v in filtered]
    a=config.interpolation;p=a['simp_p'];q=a['ramp_q']
    return dict(normalized_design=list(values),node_shape=[config.design_ny+1,config.design_nx+1],
        flattening='C order: node iy*(nx+1)+ix; x varies fastest',
        filtered=filtered,indicator=indicator,cell_areas_m2=list(areas),
        porosity=[a['eps_rib']+(a['eps_channel']-a['eps_rib'])*s for s in indicator],
        diffusivity_factor=[a['diffusion_rib']+(a['diffusion_channel']-a['diffusion_rib'])*s**p for s in indicator],
        brinkman_pa_s_m2=[a['alpha_rib']*(1-s)/(1+q*s) for s in indicator],
        volume_fraction=sum(v*a for v,a in zip(indicator,areas))/sum(areas),
        area_m2=config.area_m2,depth_m=config.depth_m)


def volume_gradient(values,config):
    """Exact filter/projection chain rule for the volume constraint; no CFD adjoint."""
    rows,areas=stencil(config);gradient=[0.]*config.dimension;total=sum(areas);b=config.projection_beta
    for row,area in zip(rows,areas):
        f=sum(values[n]*w for n,w in row);deriv=b*math.exp(-b*f)+math.exp(-b)
        for n,w in row:gradient[n]+=area/total*deriv*w
    return gradient


def preset(name,config):
    if name=='uniform':
        return [inverse_project(config.volume_limit,config.projection_beta)]*config.dimension
    if name in ('all_rib','all_channel'):
        return [float(name=='all_channel')]*config.dimension
    if name!='parallel':raise ValueError('Unknown P003 seed')
    # Illustrative parallel seed, not digitized CAD from Figure 11.
    width=.0013;values=[]
    for j in range(config.design_ny+1):
        y=config.length_m*j/config.design_ny
        for i in range(config.design_nx+1):
            x=config.width_m*i/config.design_nx
            channel=(y<width or y>config.length_m-width or
                     min(abs(x-k*config.width_m/4) for k in range(5))<width/2)
            values.append(float(channel))
    rows,areas=stencil(config);filtered=[sum(values[n]*w for n,w in row) for row in rows]
    def fraction(scale):return sum(project(scale*v,config.projection_beta)*a for v,a in zip(filtered,areas))/sum(areas)
    if fraction(1)<config.volume_limit:raise ValueError('Seed cannot satisfy requested projected volume')
    lo,hi=0.,1.
    for _ in range(65):
        mid=(lo+hi)/2
        if fraction(mid)<config.volume_limit:lo=mid
        else:hi=mid
    return [v*(lo+hi)/2 for v in values]
