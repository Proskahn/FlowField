"""Immutable full-cell cases; generation is separate from qualification."""
import hashlib
import json
import math
from pathlib import Path
import shutil
from ....evaluation import write_json
from .config import DOI,MODEL_REVISION,decode,water_provenance
from .geometry import build_geometry,mesh,field,write,FLUID,PATCHES
from .kinetics import kinetic_provenance

SOLVER_INPUTS=('flowfieldP011Foam.C','Common.H','NonOrth.H','LiquidFlux.H','Darcy.H','Mixture.H','Charge.H','ChargeNewton.H','Gas.H','WaterHeat.H','Make/files','Make/options')
INITIAL=('material','p','T','s','lambda','yr','yw','phiS','phiE','U')
INPUTS=({'0/'+v for v in INITIAL}|{'solver/'+v for v in SOLVER_INPUTS}
 |{'constant/polyMesh/'+v for v in ('points','faces','owner','neighbour','boundary','cellZones','faceZones')}
 |{'system/'+v for v in ('controlDict','fvSchemes','fvSolution','meshQualityDict')}
 |{'constant/modelProperties','design.json'})

def saturation_pressure(t):
    c=t-273.15
    return 101325*10**(-2.1794+.02953*c-9.1837e-5*c*c+1.4454e-7*c**3)

def equilibrium_water(a):
    return .043+17.81*a-39.85*a*a+36*a**3 if a<=1 else 14.003+1.4*(a-1)

def generate_case(case,g,config):
    if g!=decode(g['normalized_design'],config):raise ValueError('Design must come from P011.decode')
    case=Path(case).resolve();case.mkdir(parents=True,exist_ok=False)
    m=build_geometry(g,config);mesh(case,m);mat=m['ids'];t=g['temperature_K']
    w=g['humidity_percent']*.01*saturation_pressure(t)/config.outlet_pressure
    r=[((1-w)*(1. if a>=5 else .21)) if a in FLUID else 0 for a in mat]
    generic={p:'type zeroGradient;' for p in PATCHES}
    vel={p:'type fixedValue; value uniform (0 0 0);' for p in PATCHES}
    pressure={p:'type calculated; value uniform 0;' for p in PATCHES}
    for p in PATCHES:
        if 'Outlet' in p:vel[p]='type zeroGradient;'
    field(case,'U','0 1 -1 0 0 0 0','(0 0 0)',vel,True)
    field(case,'p','1 -1 -2 0 0 0 0',0,pressure)
    field(case,'T','0 0 0 1 0 0 0',t,{p:f'type fixedValue; value uniform {t};' if 'Outlet' not in p else generic[p] for p in PATCHES})
    field(case,'material','0 0 0 0 0 0 0',mat,generic)
    field(case,'s','0 0 0 0 0 0 0',[0 for a in mat],generic)
    field(case,'yr','0 0 0 0 0 0 0',r,generic)
    field(case,'yw','0 0 0 0 0 0 0',[w if a in FLUID else 0 for a in mat],generic)
    initial_activity=1. if config.water_transport_model=='prescribed_wet_vapor' else g['humidity_percent']*.01
    field(case,'lambda','0 0 0 0 0 0 0',[equilibrium_water(initial_activity) if a in (3,4,5) else 0 for a in mat],generic)
    field(case,'phiS','1 2 -3 0 0 -1 0',[config.open_circuit_voltage if a in (0,2,3) else 0 for a in mat],
        dict(generic,cathodeTerminal=f'type fixedValue; value uniform {config.cell_voltage};',anodeTerminal='type fixedValue; value uniform 0;'))
    field(case,'phiE','1 2 -3 0 0 -1 0',[-.001 if a in (3,4,5) else 0 for a in mat],generic)
    properties={k:v for k,v in config.to_dict().items() if k not in ('mesh',)}
    properties.update({k:g[k] for k in ('temperature_K','humidity_percent','cathode_stoichiometry','gdl_porosity')});properties['reactionArea']=g['active_area_m2']
    write(case/'constant/modelProperties',''.join(f'{k} {v};\n' for k,v in properties.items()))
    write(case/'system/controlDict',f'''application flowfieldP011Foam;
startFrom startTime; startTime 0; stopAt endTime; endTime {config.iterations}; deltaT 1;
writeControl timeStep; writeInterval {config.write_interval}; purgeWrite 2;
writeFormat ascii; writePrecision 14; writeCompression off;
timeFormat general; timePrecision 10; runTimeModifiable false;
''')
    write(case/'system/fvSchemes','ddtSchemes { default steadyState; }\ngradSchemes { default leastSquares; }\ndivSchemes { default none; }\nlaplacianSchemes { default Gauss linear corrected; }\ninterpolationSchemes { default linear; }\nsnGradSchemes { default corrected; }\nfluxRequired { default no; }\n')
    write(case/'system/fvSolution','solvers {}\n')
    # The fitted mesh uses explicitly corrected non-orthogonal fluxes. The
    # old 10-degree cap belonged to the orthogonal staircase formulation;
    # 65 degrees is the bounded quality policy for this corrected method.
    # Skewness, face weights, positive volume and all physical gates remain.
    write(case/'system/meshQualityDict','maxNonOrtho 65; maxBoundarySkewness 1; maxInternalSkewness 1; maxConcave 80; minVol 1e-20; minTetQuality 1e-12; minArea 1e-20; minTwist 0.02; minDeterminant 0.0001; minFaceWeight 0.1; minVolRatio 0.01; minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75;\n')
    for name in SOLVER_INPUTS:
        dest=case/'solver'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(Path(__file__).parent/'solver'/name,dest)
    write_json(case/'design.json',g)
    manifest=dict(problem='P011',model_revision=MODEL_REVISION,paper_doi=DOI,paper_validated=False,
        design_geometry=g,config=config.to_dict(),config_sha256=config.fingerprint,cells=len(mat),
        kinetic_model=kinetic_provenance(config),
        water_model=water_provenance(config),
        gas_model=dict(velocity_frame=config.gas_velocity_frame,
            mass_transfer_momentum=config.momentum_mass_transfer_model,
            sensible_heat_model=config.sensible_heat_model,
            base_diffusion=('Mixture-averaged molar diffusion with zero sum; explicit transformation to the mass frame.'
                if config.gas_velocity_frame=='mass_average' else 'Historical mixture-averaged molar diffusion; no mass-frame transformation.'),
            face_composition=('Mass-flow donor for barycentric convection and its diffusion correction; inlet and outlet backflow use the feed state.'
                if config.gas_velocity_frame=='mass_average' else 'Historical total-molar-flow upwind transport.'),
            flux_units=dict(phiMass='kg/s',phiGas='mol/s',phiVolume='m3/s',phiReact='mol/s',phiVapor='mol/s',phiNitrogen='mol/s'),
            phase_momentum_convention='Comoving exchange uses the advective momentum form; zero_velocity retains the historical zero momentum-source assumption.',
            thermal_convention='Species sensible heat uses a common face temperature selected by signed heat-capacity flow; existing cp values and latent reference retained. Polymer-water sensible transport and sorption heat remain omitted.',
            outlet_backflow=('Convective reservoir uses feed composition/temperature and inward normal carrier velocity with zero tangential momentum. Saved zeroGradient U/T patches represent viscous/conductive continuation; convective boundary states are independently audited through face fluxes.'
                if config.gas_velocity_frame=='mass_average' else 'Historical molar-frame outlet treatment; retained only for comparison.')),
        porous_transport=dict(mobility_model=config.porous_mobility_model,
            velocity_convention='Superficial cell velocity; conservative face carrier flux is reconstructed with the pressure/mobility operator and declared face density.',
            legacy_warning='legacy_porosity_squared retains the historical extra 1/porosity^2 mobility for comparison'),
        momentum_interpolation=dict(model=config.momentum_interpolation_model,
            physical_diagonal='Pressure and face interpolation use V/physical momentum diagonal; '
                'velocity_relaxation remains in the predictor only.',
            legacy_warning='legacy_relaxed retains numerical relaxation in pressure and channel-liquid mobility'),
        mesh_description='Conformal 3D body-fitted tapered channels with fixed mesh topology at each resolution, reciprocal endpoint heights, and conservative non-orthogonal flux corrections. Mesh convergence remains a separate verification requirement.',
        geometry_source_sha256=hashlib.sha256((Path(__file__).parent/'geometry.py').read_bytes()).hexdigest(),
        inlet_areas_m2=m['inlet_areas'],geometry_diagnostics=m['approximation'],input_sha256={name:hashlib.sha256((case/name).read_bytes()).hexdigest() for name in sorted(INPUTS)})
    write_json(case/'case.json',manifest);(case/'P011.foam').touch();return case
