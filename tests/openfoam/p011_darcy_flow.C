// Production Model::flow() verification in a porous slab with channel ends.
// Only the material/initial fields are prescribed here; no production header
// or spatial operator is modified. Charge, species, water and heat are frozen.
#include "Gas.H"
#include <fstream>
#include <iomanip>

int main(int argc,char* argv[])
{
 #include "setRootCase.H"
 #include "createTime.H"
 #include "createMesh.H"
 IOdictionary props(IOobject("modelProperties",runTime.constant(),mesh,IOobject::MUST_READ,IOobject::NO_WRITE));
 auto field=[&](const word& name,const dimensionSet& units,scalar value,const word& patch="zeroGradient"){
  return volScalarField(IOobject(name,runTime.timeName(),mesh,IOobject::NO_READ,IOobject::AUTO_WRITE),
   mesh,dimensionedScalar(name,units,value),patch);};
 scalar temp=props.get<scalar>("temperature_K"),ct=props.get<scalar>("outlet_pressure")/(RGAS*temp);
 scalar water=props.get<scalar>("humidity_percent")*.01*psat(temp)/props.get<scalar>("outlet_pressure");
 scalar L=props.get<scalar>("darcy_length"),side=props.get<scalar>("darcy_side"),sat=props.get<scalar>("darcy_saturation");
 label nx=props.get<label>("darcy_nx");
 auto material=field("material",dimless,1);auto p=field("p",dimPressure,0,"calculated");
 auto T=field("T",dimTemperature,temp);auto s=field("s",dimless,0);auto lambda=field("lambda",dimless,14.003);
 auto yr=field("yr",dimless,.21*(1-water));auto yw=field("yw",dimless,water);
 auto phiS=field("phiS",dimless,0);auto phiE=field("phiE",dimless,0);
 auto iv=field("iVol",dimCurrent/dimVolume,0);auto heat=field("heatSource",dimPower/dimVolume,0);
 wordList patches(mesh.boundary().size(),"fixedValue");
 forAll(mesh.boundary(),patch)if(mesh.boundary()[patch].name().ends_with("Outlet"))patches[patch]="zeroGradient";
 volVectorField U(IOobject("U",runTime.timeName(),mesh,IOobject::NO_READ,IOobject::AUTO_WRITE),mesh,
  dimensionedVector("zero",dimVelocity,vector::zero),patches);
 forAll(material,c)if(mesh.C()[c].x()>.2*L&&mesh.C()[c].x()<.8*L){material[c]=2;s[c]=sat;}
 Model model(mesh,props,material,p,T,s,lambda,yr,yw,phiS,phiE,iv,heat,U);
 model.rho*=0; // Isolated creeping-flow/Darcy verification; gas concentration unchanged.
 scalar Q=model.feed(0)/ct,velocity=Q/(side*side);
 scalar exactGradient=props.get<scalar>("air_viscosity")*velocity/
  (props.get<scalar>("permeability_gdl")*std::pow(1-sat,3));
 forAll(U,c){U[c]=vector(velocity,0,0);p[c]=exactGradient*(L-mesh.C()[c].x());}
 std::ofstream history((runTime.path()/"darcy-history.csv").c_str());
 history<<std::setprecision(16)<<"iteration,velocity_change,momentum_residual,gas_residual\n";
 bool converged=false;label stable=0,iteration=0;scalar change=GREAT;
 while(runTime.loop()){
  iteration=runTime.timeIndex();vectorField previous(U.primitiveField());model.flow();change=0;
  forAll(U,c)change=max(change,mag(U[c]-previous[c])/velocity);
  history<<iteration<<','<<change<<','<<model.momentumResidual<<','<<model.gasResidual<<'\n';history.flush();
  if(iteration%20==0)Info<<"DARCY iteration="<<iteration<<" change="<<change<<" momentum="<<model.momentumResidual<<" gas="<<model.gasResidual<<endl;
  if(change<1e-8&&model.momentumResidual<1e-8&&model.gasResidual<1e-9)++stable;else stable=0;
  if(stable>=5){converged=true;break;}
 }
 scalarField planeP(nx,0),planeX(nx,0),planeU(nx,0),planeV(nx,0);
 forAll(p,c){label ix=min(nx-1,max(0,label(mesh.C()[c].x()/L*nx)));scalar v=mesh.V()[c];
  planeP[ix]+=p[c]*v;planeX[ix]+=mesh.C()[c].x()*v;planeU[ix]+=U[c].x()*v;planeV[ix]+=v;}
 std::ofstream planes((runTime.path()/"darcy-planes.csv").c_str());
 planes<<std::setprecision(16)<<"x_m,mean_p_Pa,mean_axial_velocity_m_s\n";
 scalar sx=0,sp=0,sxx=0,sxp=0,count=0,maxVelocityError=0;
 for(label ix=0;ix<nx;++ix){planeP[ix]/=planeV[ix];planeX[ix]/=planeV[ix];planeU[ix]/=planeV[ix];
  scalar x=planeX[ix],pressure=planeP[ix];planes<<x<<','<<pressure<<','<<planeU[ix]<<'\n';
  if(x>.35*L&&x<.65*L){sx+=x;sp+=pressure;sxx+=x*x;sxp+=x*pressure;++count;maxVelocityError=max(maxVelocityError,mag(planeU[ix]/velocity-1));}}
 scalar gradient=-(count*sxp-sx*sp)/(count*sxx-sx*sx),inflow=0,outflow=0;
 scalarField divergence(mesh.nCells(),0);std::ofstream faces((runTime.path()/"darcy-faces.csv").c_str());
 faces<<std::setprecision(16)<<"owner,neighbour,kind,area_m2,gas_flux_mol_s\n";
 for(label i=0;i<label(model.faces.size());++i){const auto& f=model.faces[i];
  divergence[f.o]+=model.gasQ[i];if(f.n>=0)divergence[f.n]-=model.gasQ[i];
  if(f.kind==1)inflow-=model.gasQ[i]/ct;if(f.kind==2)outflow+=model.gasQ[i]/ct;
  faces<<f.o<<','<<f.n<<','<<f.kind<<','<<f.area<<','<<model.gasQ[i]<<'\n';}
 std::ofstream result((runTime.path()/"darcy-result.json").c_str());
 result<<std::setprecision(16)<<"{\n"
  <<"\"converged\":"<<(converged?"true":"false")<<",\n\"iterations\":"<<iteration<<",\n\"cells\":"<<mesh.nCells()<<",\n"
  <<"\"velocity_change\":"<<change<<",\n\"momentum_residual\":"<<model.momentumResidual<<",\n\"gas_residual\":"<<model.gasResidual<<",\n"
  <<"\"gas_cell_balance\":"<<sum(mag(divergence))/(Q*ct)<<",\n\"inlet_flow_m3_s\":"<<inflow<<",\n\"outlet_flow_m3_s\":"<<outflow<<",\n"
  <<"\"interior_gradient_Pa_m\":"<<gradient<<",\n\"analytic_superficial_gradient_Pa_m\":"<<exactGradient<<",\n"
  <<"\"gradient_ratio_to_superficial_darcy\":"<<gradient/exactGradient<<",\n\"interior_mean_velocity_relative_error\":"<<maxVelocityError<<"\n}\n";
 Info<<"DARCY gradient="<<gradient<<" physical exact="<<exactGradient<<" ratio="<<gradient/exactGradient<<" converged="<<converged<<endl;
 runTime.writeNow();return converged?0:2;
}
