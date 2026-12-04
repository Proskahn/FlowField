// Isolated hydraulic verification: call the unmodified production flow block.
// No charge, species, liquid, membrane, or energy equations are advanced.
#ifdef P011_HYDRAULICS_DEVELOPED_INLET
#include "Common.H"
// Test-only inlet-control hook. Production source has no such hook and remains
// untouched. Its four inlet uses are modified only in an archived test copy.
static scalarField hydraulicInletWeights;
inline scalar hydraulicInletWeight(const Face& f,const fvMesh& mesh)
{
    return hydraulicInletWeights[mesh.boundary()[f.patch].start()+f.index];
}
#endif
#include "Gas.H"
#include <fstream>
#include <iomanip>

int main(int argc, char* argv[])
{
    #include "setRootCase.H"
    #include "createTime.H"
    #include "createMesh.H"
    IOdictionary props(IOobject("modelProperties",runTime.constant(),mesh,
        IOobject::MUST_READ,IOobject::NO_WRITE));
    auto scalarFieldFor=[&](const word& name,const dimensionSet& units,scalar value,
                            const word& patchType="zeroGradient"){
        return volScalarField(IOobject(name,runTime.timeName(),mesh,
            IOobject::NO_READ,IOobject::AUTO_WRITE),mesh,
            dimensionedScalar(name,units,value),patchType);};
    scalar temp=props.get<scalar>("temperature_K");
    scalar water=props.get<scalar>("humidity_percent")*.01*psat(temp)/props.get<scalar>("outlet_pressure");
    auto material=scalarFieldFor("material",dimless,1);
    auto p=scalarFieldFor("p",dimPressure,0,"calculated");
    auto T=scalarFieldFor("T",dimTemperature,temp);
    auto s=scalarFieldFor("s",dimless,0);
    auto lambda=scalarFieldFor("lambda",dimless,14.003);
    auto yr=scalarFieldFor("yr",dimless,.21*(1-water));
    auto yw=scalarFieldFor("yw",dimless,water);
    auto phiS=scalarFieldFor("phiS",dimless,0);
    auto phiE=scalarFieldFor("phiE",dimless,0);
    auto iv=scalarFieldFor("iVol",dimCurrent/dimVolume,0);
    auto heat=scalarFieldFor("heatSource",dimPower/dimVolume,0);
    // Match production field serialization as well as its explicit operator:
    // walls remain fixed at zero, inlet is assigned by flow(), outlet extrapolates.
    wordList velocityPatches(mesh.boundary().size(),"fixedValue");
    forAll(mesh.boundary(),patch)if(mesh.boundary()[patch].name().ends_with("Outlet"))
        velocityPatches[patch]="zeroGradient";
    volVectorField U(IOobject("U",runTime.timeName(),mesh,
        IOobject::NO_READ,IOobject::AUTO_WRITE),mesh,
        dimensionedVector("zero",dimVelocity,vector::zero),velocityPatches);
    Model model(mesh,props,material,p,T,s,lambda,yr,yw,phiS,phiE,iv,heat,U);
    // Multiplying rho by zero removes only the convective momentum term.
    // ct, molar flux, viscosity, and every production spatial operator remain.
    scalar inertia=props.get<scalar>("hydraulic_inertia_scale");
    model.rho*=inertia;
    const scalar L=props.get<scalar>("hydraulic_length");
    const scalar a=props.get<scalar>("hydraulic_side");
    const label nx=props.get<label>("hydraulic_nx");
    scalar ct=props.get<scalar>("outlet_pressure")/(RGAS*temp);
    scalar flow=model.feed(0)/ct,meanVelocity=flow/(a*a);
    scalar series=0;
    for(label n=1;n<10000;n+=2)series+=std::tanh(n*constant::mathematical::pi/2)/std::pow(scalar(n),5);
    scalar shape=12/(1-192/std::pow(constant::mathematical::pi,5)*series);
    scalar exactGradient=shape*props.get<scalar>("air_viscosity")*flow/std::pow(a,4);
    auto analyticVelocity=[&](const vector& position){
        const scalar pi=constant::mathematical::pi;
        scalar sum=0;
        for(label n=1;n<200;n+=2)
            sum+=(1-std::cosh(n*pi*(position.y()/a-.5))/std::cosh(n*pi/2))
                *std::sin(n*pi*position.z()/a)/std::pow(scalar(n),3);
        return 4*a*a*exactGradient/(std::pow(pi,3)*props.get<scalar>("air_viscosity"))*sum;
    };
#ifdef P011_HYDRAULICS_DEVELOPED_INLET
    hydraulicInletWeights.setSize(mesh.nFaces(),1.);
    forAll(mesh.boundary(),patch)if(mesh.boundary()[patch].name().ends_with("Inlet")){
        const auto& boundary=mesh.boundary()[patch];scalar weightedArea=0,area=0;
        forAll(boundary,i){label face=boundary.start()+i;
            hydraulicInletWeights[face]=analyticVelocity(boundary.Cf()[i])/meanVelocity;
            weightedArea+=hydraulicInletWeights[face]*boundary.magSf()[i];area+=boundary.magSf()[i];}
        forAll(boundary,i)hydraulicInletWeights[boundary.start()+i]*=area/weightedArea;
    }
#endif
    // Analytic initialization is only an initial guess. In the primary suites
    // the production inlet is uniform, so its entrance region must develop.
    forAll(U,c){U[c]=vector(analyticVelocity(mesh.C()[c]),0,0);p[c]=exactGradient*(L-mesh.C()[c].x());}
    std::ofstream history((runTime.path()/"hydraulics-history.csv").c_str());
    history<<std::setprecision(16)<<"iteration,velocity_change,momentum_residual,gas_residual\n";
    bool converged=false;label stable=0,iteration=0;scalar change=GREAT;
    while(runTime.loop()){
        iteration=runTime.timeIndex();vectorField previous(U.primitiveField());
        model.flow();change=0;
        forAll(U,c)change=max(change,mag(U[c]-previous[c])/meanVelocity);
        history<<iteration<<','<<change<<','<<model.momentumResidual<<','<<model.gasResidual<<'\n';history.flush();
        if(iteration%20==0)Info<<"HYDRAULICS iteration="<<iteration<<" change="<<change
            <<" momentum="<<model.momentumResidual<<" gas="<<model.gasResidual<<endl;
        if(change<1e-8&&model.momentumResidual<1e-8&&model.gasResidual<1e-9)++stable;else stable=0;
        if(stable>=5){converged=true;break;}
    }
    scalarField planeP(nx,0),planeX(nx,0),planeVolume(nx,0),planeU(nx,0);
    forAll(p,c){label ix=min(nx-1,max(0,label(mesh.C()[c].x()/L*nx)));
        scalar volume=mesh.V()[c];planeP[ix]+=p[c]*volume;planeX[ix]+=mesh.C()[c].x()*volume;
        planeU[ix]+=U[c].x()*volume;planeVolume[ix]+=volume;}
    scalar sx=0,sy=0,sxx=0,sxy=0,count=0,profileError=0,profileScale=0,crossVelocity=0;
    std::ofstream planes((runTime.path()/"hydraulics-planes.csv").c_str());
    planes<<std::setprecision(16)<<"x_m,mean_p_Pa,mean_axial_velocity_m_s\n";
    for(label ix=0;ix<nx;++ix){planeP[ix]/=planeVolume[ix];planeX[ix]/=planeVolume[ix];planeU[ix]/=planeVolume[ix];
        scalar x=planeX[ix],y=planeP[ix];planes<<x<<','<<y<<','<<planeU[ix]<<'\n';
        if(x>.3*L&&x<.7*L){sx+=x;sy+=y;sxx+=x*x;sxy+=x*y;++count;}}
    scalar gradient=-(count*sxy-sx*sy)/(count*sxx-sx*sx);
    forAll(U,c)if(mesh.C()[c].x()>.3*L&&mesh.C()[c].x()<.7*L){
        scalar exact=analyticVelocity(mesh.C()[c]);profileError+=sqr(U[c].x()-exact)*mesh.V()[c];
        profileScale+=sqr(exact)*mesh.V()[c];crossVelocity=max(crossVelocity,std::hypot(U[c].y(),U[c].z())/meanVelocity);}
    scalar pin=0,ain=0,pout=0,aout=0,inflow=0,outflow=0;
    scalarField divergence(mesh.nCells(),0);
    std::ofstream faces((runTime.path()/"hydraulics-faces.csv").c_str());
    faces<<std::setprecision(16)<<"owner,neighbour,patch,kind,area_m2,gas_flux_mol_s,boundary_pressure_Pa\n";
    for(label i=0;i<label(model.faces.size());++i){const auto& f=model.faces[i];
        divergence[f.o]+=model.gasQ[i];if(f.n>=0)divergence[f.n]-=model.gasQ[i];
        faces<<f.o<<','<<f.n<<','<<f.patch<<','<<f.kind<<','<<f.area<<','<<model.gasQ[i]<<',';
        if(f.patch>=0)faces<<p.boundaryField()[f.patch][f.index];
        faces<<'\n';
        if(f.kind==1){pin+=p.boundaryField()[f.patch][f.index]*f.area;ain+=f.area;inflow-=model.gasQ[i]/ct;}
        if(f.kind==2){pout+=p.boundaryField()[f.patch][f.index]*f.area;aout+=f.area;outflow+=model.gasQ[i]/ct;}}
    scalar dp=pin/ain-pout/aout,gasBalance=sum(mag(divergence))/(flow*ct);
    std::ofstream result((runTime.path()/"hydraulics-result.json").c_str());
    result<<std::setprecision(16)<<"{\n"
        <<"  \"converged\": "<<(converged?"true":"false")<<",\n"
        <<"  \"iterations\": "<<iteration<<",\n"
        <<"  \"cells\": "<<mesh.nCells()<<",\n"
        <<"  \"inertia_scale\": "<<inertia<<",\n"
        <<"  \"velocity_change\": "<<change<<",\n"
        <<"  \"momentum_residual\": "<<model.momentumResidual<<",\n"
        <<"  \"gas_residual\": "<<model.gasResidual<<",\n"
        <<"  \"gas_cell_balance\": "<<gasBalance<<",\n"
        <<"  \"inlet_flow_m3_s\": "<<inflow<<",\n"
        <<"  \"outlet_flow_m3_s\": "<<outflow<<",\n"
        <<"  \"analytic_shape_factor\": "<<shape<<",\n"
        <<"  \"analytic_fully_developed_dp_Pa\": "<<exactGradient*L<<",\n"
        <<"  \"end_to_end_dp_Pa\": "<<dp<<",\n"
        <<"  \"interior_gradient_Pa_m\": "<<gradient<<",\n"
        <<"  \"analytic_gradient_Pa_m\": "<<exactGradient<<",\n"
        <<"  \"interior_gradient_relative_error\": "<<gradient/exactGradient-1<<",\n"
        <<"  \"interior_velocity_profile_relative_L2_error\": "<<std::sqrt(profileError/profileScale)<<",\n"
        <<"  \"interior_cross_velocity_relative_max\": "<<crossVelocity<<",\n"
        <<"  \"end_effect_pressure_Pa\": "<<dp-gradient*L<<"\n}\n";
    Info<<"HYDRAULICS result dp="<<dp<<" interior gradient="<<gradient
        <<" exact gradient="<<exactGradient<<" converged="<<converged<<endl;
    runTime.writeNow();return converged?0:2;
}
