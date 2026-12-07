// Isolated manufactured checks of the unmodified production Model::flow().
// Frozen composition, temperature, reaction and phase rates are test inputs;
// this harness does not claim a solution of species, water, charge or heat.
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
 const scalar temp=props.get<scalar>("temperature_K"),L=props.get<scalar>("mass_test_length");
 const scalar side=props.get<scalar>("mass_test_side"),loading=props.get<scalar>("mass_test_loading");
 const bool anode=props.get<label>("mass_test_anode")!=0;
 const word layout=props.get<word>("mass_test_layout"),profile=props.get<word>("mass_test_profile");
 const scalar inletWater=props.get<scalar>("humidity_percent")*.01*psat(temp)/props.get<scalar>("outlet_pressure");
 auto material=field("material",dimless,anode?7:1);auto p=field("p",dimPressure,0,"calculated");
 auto T=field("T",dimTemperature,temp);auto s=field("s",dimless,0);auto lambda=field("lambda",dimless,14.003);
 auto yr=field("yr",dimless,(anode?1:.21)*(1-inletWater));auto yw=field("yw",dimless,inletWater);
 auto phiS=field("phiS",dimless,0);auto phiE=field("phiE",dimless,0);
 auto iv=field("iVol",dimCurrent/dimVolume,0);auto heat=field("heatSource",dimPower/dimVolume,0);
 wordList patches(mesh.boundary().size(),"fixedValue");
 forAll(mesh.boundary(),patch)if(mesh.boundary()[patch].name().ends_with("Outlet"))patches[patch]="zeroGradient";
 volVectorField U(IOobject("U",runTime.timeName(),mesh,IOobject::NO_READ,IOobject::AUTO_WRITE),mesh,
  dimensionedVector("zero",dimVelocity,vector::zero),patches);
 forAll(material,c){
  scalar x=mesh.C()[c].x(),z=min(1.,max(0.,(x/L-.2)/.6));
  bool middle=x>.2*L&&x<.8*L;
  if(layout=="slab"&&middle)material[c]=anode?5:3;
  scalar variation=profile=="layered"?(z>=.5?1:0):profile=="smooth"?z:0;
  T[c]=temp*(1+.1*variation);yw[c]=inletWater+(.65-inletWater)*variation;
  yr[c]=(anode?1:.21)*(1-yw[c]);
 }
 Model model(mesh,props,material,p,T,s,lambda,yr,yw,phiS,phiE,iv,heat,U);
 const scalar feed=model.feed(0),feedMass=feed*((anode?.002:.032)*(anode?1:.21)*(1-inletWater)
   +MW*inletWater+(anode?0:.028*.79*(1-inletWater)));
 const scalar meanVelocity=feed/(model.feedC()*side*side),sourceMass=loading*feedMass/(side*side*.6*L);
 scalarField source(mesh.nCells(),0);
 forAll(material,c){
  scalar x=mesh.C()[c].x(),z=min(1.,max(0.,(x/L-.2)/.6));
  if(x>.2*L&&x<.8*L){
   source[c]=sourceMass;
   scalar reaction=model.cl(c)?-.2*mag(sourceMass)/(anode?.002:.032):0;
   iv[c]=-reaction*(anode?2:4)*FARADAY;
   model.sorbRate[c]=.1*mag(sourceMass)/MW;
   model.phaseRate[c]=-(sourceMass-(anode?.002:.032)*reaction)/MW-model.sorbRate[c];
  }
  scalar velocity=feedMass*(1+loading*z)/(side*side*model.rho[c]);
  U[c]=vector(velocity,0,0);
  p[c]=layout=="slab"?model.mu[c]*velocity*(L-x)/model.K[c]:0;
 }
 std::ofstream history((runTime.path()/"mass-frame-history.csv").c_str());
 history<<std::setprecision(16)<<"iteration,velocity_change,momentum_residual,continuity_residual\n";
 bool converged=false;label stable=0,iteration=0;scalar change=GREAT;
 while(runTime.loop()){
  iteration=runTime.timeIndex();vectorField previous(U.primitiveField());model.flow();change=0;
  forAll(U,c)change=max(change,mag(U[c]-previous[c])/meanVelocity);
  history<<iteration<<','<<change<<','<<model.momentumResidual<<','<<model.gasResidual<<'\n';history.flush();
  if(iteration%20==0)Info<<"MASS_FRAME iteration="<<iteration<<" change="<<change
   <<" momentum="<<model.momentumResidual<<" continuity="<<model.gasResidual<<endl;
  if(change<1e-8&&model.momentumResidual<1e-8&&model.gasResidual<1e-9)++stable;else stable=0;
  if(stable>=5){converged=true;break;}
 }
 // Legacy controls are uniform and source-free, so the exact scalar state is
 // constant. Populate its species fluxes without advancing a scalar equation.
 if(!model.massAverage()){
  for(label i=0;i<label(model.faces.size());++i){model.reactQ[i]=model.gasQ[i]*(anode?1:.21)*(1-inletWater);
   model.vaporQ[i]=model.gasQ[i]*inletWater;}
  model.refreshGasFluxes();
 }
 std::ofstream cells((runTime.path()/"mass-frame-cells.csv").c_str());
 cells<<std::setprecision(16)<<"cell,x_m,y_m,z_m,volume_m3,material,T_K,yr,yw,rho_kg_m3,p_Pa,Ux_m_s,Uy_m_s,Uz_m_s,gradpx_Pa_m,rAU,phase_mol_m3_s,sorption_mol_m3_s,iVol_A_m3,expected_mass_source_kg_m3_s\n";
 forAll(p,c)cells<<c<<','<<mesh.C()[c].x()<<','<<mesh.C()[c].y()<<','<<mesh.C()[c].z()<<','<<mesh.V()[c]<<','
  <<model.mat[c]<<','<<T[c]<<','<<yr[c]<<','<<yw[c]<<','<<model.rho[c]<<','<<p[c]<<','
  <<U[c].x()<<','<<U[c].y()<<','<<U[c].z()<<','<<model.gradP[c].x()<<','<<model.rAU[c]<<','
  <<model.phaseRate[c]<<','<<model.sorbRate[c]<<','<<iv[c]<<','<<source[c]<<'\n';
 std::ofstream faces((runTime.path()/"mass-frame-faces.csv").c_str());
 faces<<std::setprecision(16)<<"owner,neighbour,kind,x_m,area_m2,nx,ny,nz,mass_kg_s,volume_m3_s,total_mol_s,reactant_mol_s,water_mol_s,inert_mol_s,reactant_base_diffusion_mol_s,water_base_diffusion_mol_s,boundary_Ux_m_s,boundary_Uy_m_s,boundary_Uz_m_s\n";
 for(label i=0;i<label(model.faces.size());++i){const auto& f=model.faces[i];vector centre=mesh.C()[f.o]+f.dO*f.normal+f.tO;
  vector boundaryU=f.patch>=0?U.boundaryField()[f.patch][f.index]:vector::zero;
  faces<<f.o<<','<<f.n<<','<<f.kind<<','<<centre.x()<<','<<f.area<<','<<f.normal.x()<<','<<f.normal.y()<<','<<f.normal.z()<<','
   <<model.massQ[i]<<','<<model.volumeQ[i]<<','<<model.gasQ[i]<<','<<model.reactQ[i]<<','<<model.vaporQ[i]<<','<<model.nitrogenQ[i]<<','
   <<model.reactDiff[i]<<','<<model.vaporDiff[i]<<','<<boundaryU.x()<<','<<boundaryU.y()<<','<<boundaryU.z()<<'\n';}
 std::ofstream result((runTime.path()/"mass-frame-result.json").c_str());
 result<<std::setprecision(16)<<"{\n\"converged\":"<<(converged?"true":"false")
  <<",\n\"iterations\":"<<iteration<<",\n\"cells\":"<<mesh.nCells()<<",\n\"velocity_change\":"<<change
  <<",\n\"momentum_residual\":"<<model.momentumResidual<<",\n\"continuity_residual\":"<<model.gasResidual
  <<",\n\"feed_mass_kg_s\":"<<feedMass<<",\n\"feed_molar_mol_s\":"<<feed
  <<",\n\"expected_source_kg_m3_s\":"<<sourceMass<<"\n}\n";
 Info<<"MASS_FRAME converged="<<converged<<" iterations="<<iteration<<endl;
 runTime.writeNow();return converged?0:2;
}
