#pragma once
// Conservative corrected finite-volume operators. Serial Eigen linear algebra;
// OpenFOAM owns the mesh, fields, boundary data and ParaView output.
#include "fvCFD.H"
#include <Eigen/Sparse>
#include <Eigen/SparseLU>
#include <vector>
#include <array>
#include <cmath>
#include <cfenv>
#include <map>
#include <memory>
#include "NonOrth.H"
#include "Darcy.H"
#include "Mixture.H"
using namespace Foam;
using SparseMatrix=Eigen::SparseMatrix<double>;
using Vec=Eigen::VectorXd;
using Triplet=Eigen::Triplet<double>;

// Krylov breakdown can produce an IEEE NaN before Eigen reports failure.
// Hold traps only inside the algebra package, restore them immediately, then
// require finite values and a verified residual or use checked direct fallback.
struct AlgebraEnvironment{fenv_t saved;AlgebraEnvironment(){std::feholdexcept(&saved);}~AlgebraEnvironment(){std::fesetenv(&saved);}};

// Equilibrated Krylov solves avoid repeated 3D sparse-direct fill-in. Each
// solution is checked against its scaled algebraic residual; direct LU is a
// bounded fallback, not an alternative physical model or relaxed criterion.
class LinearBlock
{
 SparseMatrix matrix_,scaled_;Vec scale_;
 Eigen::BiCGSTAB<SparseMatrix,Eigen::IncompleteLUT<double>> iterative_;
 Eigen::SparseLU<SparseMatrix> direct_;
 bool useDirect_;
public:
 LinearBlock(const SparseMatrix& A,bool direct=false):matrix_(A),scaled_(A),scale_(Vec::Zero(A.rows())),useDirect_(direct)
 {
  if(useDirect_){AlgebraEnvironment guard;direct_.compute(matrix_);return;}
  for(int j=0;j<A.outerSize();j++)for(SparseMatrix::InnerIterator e(A,j);e;++e)scale_[e.row()]=max(scale_[e.row()],mag(e.value()));
  for(int i=0;i<scale_.size();i++)scale_[i]=max(scale_[i],1e-30);
  for(int j=0;j<scaled_.outerSize();j++)for(SparseMatrix::InnerIterator e(scaled_,j);e;++e)e.valueRef()/=scale_[e.row()];
  iterative_.preconditioner().setDroptol(1e-4);iterative_.preconditioner().setFillfactor(12);
  iterative_.setTolerance(1e-11);iterative_.setMaxIterations(3000);
  {AlgebraEnvironment guard;iterative_.compute(scaled_);}
 }
 Vec solve(const Vec& rhs)
 {
  AlgebraEnvironment checkedAlgebra;
  if(rhs.norm()<1e-280)return Vec::Zero(rhs.size());
  if(!rhs.allFinite())FatalErrorInFunction<<"Nonfinite linear right-hand side"<<exit(FatalError);
  if(!useDirect_){Vec b=rhs.cwiseQuotient(scale_);Vec x;
   {AlgebraEnvironment guard;x=iterative_.solve(b);}
   if(iterative_.info()==Eigen::Success&&x.allFinite()&&(scaled_*x-b).norm()<1e-9*b.norm())return x;
   Info<<"P011 linear algebra: using direct fallback for "<<rhs.size()<<" unknowns"<<endl;
   {AlgebraEnvironment guard;direct_.compute(matrix_);}useDirect_=true;}
  if(direct_.info()!=Eigen::Success)FatalErrorInFunction<<"P011 linear factorization failed"<<exit(FatalError);
  Vec x;{AlgebraEnvironment guard;x=direct_.solve(rhs);}
  if(direct_.info()!=Eigen::Success||!x.allFinite()||(matrix_*x-rhs).norm()>1e-8*rhs.norm())FatalErrorInFunction<<"P011 linear solve failed"<<exit(FatalError);
  return x;
 }
};

constexpr scalar FARADAY=96485.33212, RGAS=8.314462618, MW=.018;
inline scalar psat(scalar T){scalar t=T-273.15;return 101325*std::pow(10.,-2.1794+.02953*t-9.1837e-5*t*t+1.4454e-7*t*t*t);}
inline scalar waterEq(scalar activity){scalar a=max(activity,0.);return a<=1?.043+17.81*a-39.85*a*a+36*a*a*a:14.003+1.4*(a-1);}
struct Face{label o,n,patch,index;scalar area,dO,dN;vector normal;int kind;vector tO,tN;};
struct BlockResult{scalar residual;scalarField flux;};

class Model
{
public:
 const fvMesh& mesh;const dictionary& props;labelList mat,gasNode,ionNode;
 label ng=0,nion=0;std::vector<Face> faces;
 volScalarField &p,&T,&s,&lambda,&yr,&yw,&phiS,&phiE,&iv,&heat;
 volVectorField& U;
 scalarField eps,K,mu,rho,ct,rAU,pc,pcSlope,gasQ,massQ,volumeQ,nitrogenQ,reactDiff,vaporDiff,liquidQ,reactQ,vaporQ,waterQ,heatQ,ionicQ,phaseRate,sorbRate;
 vectorField H,gradP;
 std::map<std::string,std::unique_ptr<p011NonOrth::Stencil>> gradientStencils;
 std::map<std::string,scalarField> gradientDiffusion;
 std::map<std::string,vectorField> gradientDriving;
 scalar chargeResidual=GREAT,momentumResidual=GREAT,gasResidual=GREAT,speciesResidual=GREAT;
 scalar liquidResidual=GREAT,membraneResidual=GREAT,energyResidual=GREAT;
 Model(const fvMesh& mesh_,const dictionary& d,volScalarField& material,
       volScalarField& p_,volScalarField& t_,volScalarField& s_,volScalarField& l_,
       volScalarField& r_,volScalarField& w_,volScalarField& ps_,volScalarField& pe_,
       volScalarField& i_,volScalarField& h_,volVectorField& u_)
 :mesh(mesh_),props(d),mat(mesh.nCells()),gasNode(mesh.nCells(),-1),ionNode(mesh.nCells(),-1),
 p(p_),T(t_),s(s_),lambda(l_),yr(r_),yw(w_),phiS(ps_),phiE(pe_),iv(i_),heat(h_),U(u_),
 eps(mesh.nCells(),0),K(mesh.nCells(),0),mu(mesh.nCells(),0),rho(mesh.nCells(),0),ct(mesh.nCells(),0),
 rAU(mesh.nCells(),0),pc(mesh.nCells(),0),pcSlope(mesh.nCells(),0),
 phaseRate(mesh.nCells(),0),sorbRate(mesh.nCells(),0),H(mesh.nCells(),vector::zero),gradP(mesh.nCells(),vector::zero)
 {
  forAll(mat,c){mat[c]=label(material[c]+.5);if(gas(c))gasNode[c]=ng++;if(ionic(c))ionNode[c]=nion++;
   eps[c]=channel(c)?1:(mat[c]==2||mat[c]==6)?par("gdl_porosity"):cl(c)?par("cl_porosity"):0;
   K[c]=mat[c]==2||mat[c]==6?par("permeability_gdl"):par("permeability_cl");
   mu[c]=par(anode(c)?"hydrogen_viscosity":"air_viscosity");}
  forAll(mesh.neighbour(),f){label o=mesh.owner()[f],n=mesh.neighbour()[f];scalar a=mesh.magSf()[f];
   vector normal=mesh.Sf()[f]/a,vo=mesh.Cf()[f]-mesh.C()[o],vn=mesh.Cf()[f]-mesh.C()[n];
   scalar dO=vo&normal,dN=-(vn&normal);
   if(dO<=0||dN<=0)FatalErrorInFunction<<"Nonpositive face-normal distance"<<exit(FatalError);
   faces.push_back({o,n,-1,f,a,dO,dN,normal,0,vo-dO*normal,vn+dN*normal});}
  forAll(mesh.boundary(),b){const auto& patch=mesh.boundary()[b];
   int kind=patch.name().ends_with("Inlet")?1:patch.name().ends_with("Outlet")?2:3;
   forAll(patch,f){scalar a=patch.magSf()[f];label o=patch.faceCells()[f];vector normal=patch.Sf()[f]/a,vo=patch.Cf()[f]-mesh.C()[o];scalar dO=vo&normal;
    if(dO<=0)FatalErrorInFunction<<"Nonpositive boundary-normal distance"<<exit(FatalError);
    faces.push_back({o,-1,b,f,a,dO,0,normal,kind,vo-dO*normal,vector::zero});}}
  label nf=faces.size();for(auto* v:{&gasQ,&massQ,&volumeQ,&nitrogenQ,&reactDiff,&vaporDiff,&liquidQ,&reactQ,&vaporQ,&waterQ,&heatQ,&ionicQ})v->setSize(nf,0);
  properties();for(label i=0;i<nf;i++)if(faces[i].kind==1){const auto& f=faces[i];
   gasQ[i]=-feed(f.o)*f.area/inletArea(f.patch);auto x=feedFractions(f.o);
   massQ[i]=gasQ[i]*p011Mixture::meanMolarMass(x,p011Mixture::molarMasses(anode(f.o)));
   volumeQ[i]=gasQ[i]/feedC();reactQ[i]=gasQ[i]*x[0];vaporQ[i]=gasQ[i]*x[1];nitrogenQ[i]=gasQ[i]*x[2];}
 }
 scalar par(const word& k)const{return props.get<scalar>(k);}
 scalar porousMobility(label c,scalar viscosity)const{
  const word mode=props.getOrDefault<word>("porous_mobility_model","legacy_porosity_squared");
  if(mode!="darcy_superficial"&&mode!="legacy_porosity_squared")
   FatalErrorInFunction<<"Unknown porous mobility model: "<<mode<<exit(FatalError);
  // gasQ/ct and liquidQ/molLiquid are superficial volume fluxes through
  // the total face area. Their Darcy coefficient is K/mu, not K/(eps^2*mu).
  return p011Darcy::baseMobility(K[c],viscosity,eps[c],mode=="legacy_porosity_squared");
 }
 bool gas(label c)const{return mat[c]==1||mat[c]==2||mat[c]==3||mat[c]==5||mat[c]==6||mat[c]==7;}
 bool channel(label c)const{return mat[c]==1||mat[c]==7;}
 bool massAverage()const{
  const word mode=props.getOrDefault<word>("gas_velocity_frame","molar_average");
  if(mode!="mass_average"&&mode!="molar_average")FatalErrorInFunction<<"Unknown gas velocity frame"<<exit(FatalError);
  return mode=="mass_average";
 }
 bool comovingTransfer()const{
  const word mode=props.getOrDefault<word>("momentum_mass_transfer_model","zero_velocity");
  if(mode!="comoving"&&mode!="zero_velocity")FatalErrorInFunction<<"Unknown momentum mass-transfer model"<<exit(FatalError);
  return mode=="comoving";
 }
 bool speciesHeat()const{
  const word mode=props.getOrDefault<word>("sensible_heat_model","legacy_bulk");
  if(mode!="species_total_flux"&&mode!="legacy_bulk")FatalErrorInFunction<<"Unknown sensible heat model"<<exit(FatalError);
  return mode=="species_total_flux";
 }
 bool cl(label c)const{return mat[c]==3||mat[c]==5;}
 bool ionic(label c)const{return mat[c]>=3&&mat[c]<=5;}
 bool prescribedWetVapor()const{
  const word mode=props.getOrDefault<word>("water_transport_model","conservative_multiphase");
  if(mode!="conservative_multiphase"&&mode!="prescribed_wet_vapor")
   FatalErrorInFunction<<"Unknown water transport model: "<<mode<<exit(FatalError);
  return mode=="prescribed_wet_vapor";
 }
 bool electronic(label c)const{return mat[c]!=1&&mat[c]!=4&&mat[c]!=7;}
 bool anode(label c)const{return mat[c]>=5;}
 // Mixture-averaged binary diffusivities from Table 2, before Bruggeman scaling.
 scalar diffusivity(label c,bool vapor)const{
  if(anode(c))return par("hydrogen_diffusivity");
  scalar oxygen=max(yr[c],0.),water=max(yw[c],0.),nitrogen=max(1-oxygen-water,0.);
  scalar numerator=vapor?oxygen+nitrogen:water+nitrogen;
  scalar denominator=vapor?oxygen/par("oxygen_water_diffusivity")+nitrogen/par("nitrogen_water_diffusivity"):
      water/par("oxygen_water_diffusivity")+nitrogen/par("oxygen_nitrogen_diffusivity");
  return denominator>1e-20?numerator/denominator:par("oxygen_water_diffusivity");
 }
 scalar inletWater()const{return par("humidity_percent")*.01*psat(par("temperature_K"))/par("outlet_pressure");}
 scalar inletReact(label c)const{return (1-inletWater())*(anode(c)?1:.21);}
 scalar feed(label c)const{return par("reference_current_density")*par("reactionArea")*par(anode(c)?"anode_stoichiometry":"cathode_stoichiometry")/((anode(c)?2:4)*FARADAY*inletReact(c));}
 scalar inletArea(label patch)const{return sum(mesh.magSf().boundaryField()[patch]);}
 scalar faceC(const Face& f)const{return f.n<0?ct[f.o]:2/(1/ct[f.o]+1/ct[f.n]);}
 scalar feedC()const{return par("outlet_pressure")/(RGAS*par("temperature_K"));}
 p011Mixture::Species feedFractions(label c)const{
  return p011Mixture::moleFractions(inletReact(c),inletWater(),anode(c));
 }
 p011Mixture::Species faceFractions(const Face& f,scalar massFlow)const{
  if(f.n<0&&(f.kind==1||(f.kind==2&&massFlow<0)))return feedFractions(f.o);
  label donor=massFlow>=0||f.n<0?f.o:f.n;
  return p011Mixture::moleFractions(yr[donor],yw[donor],anode(donor));
 }
 scalar faceMeanMass(const Face& f,scalar massFlow)const{
  return p011Mixture::meanMolarMass(faceFractions(f,massFlow),p011Mixture::molarMasses(anode(f.o)));
 }
 scalar carrierC(const Face& f,scalar massFlow)const{
  return f.n<0&&(f.kind==1||(f.kind==2&&massFlow<0))?feedC():faceC(f);
 }
 scalar faceDensity(const Face& f,scalar massFlow)const{return carrierC(f,massFlow)*faceMeanMass(f,massFlow);}
 scalar cap(label c)const{return par("membrane_dry_density")/par("membrane_equivalent_weight")*(mat[c]==4?1:par("ionomer_fraction"));}
 void properties(){forAll(mat,c){ct[c]=par("outlet_pressure")/(RGAS*T[c]);
   scalar molar=anode(c)?yr[c]*.002+yw[c]*MW:yr[c]*.032+yw[c]*MW+(1-yr[c]-yw[c])*.028;
   rho[c]=ct[c]*max(molar,.002);
   scalar b=gas(c)&&!channel(c)?-par("surface_tension")*std::cos(par("contact_angle_deg")*constant::mathematical::pi/180)*std::sqrt(eps[c]/K[c]):0;
   scalar v=s[c];pc[c]=b*(1.417*v-2.120*v*v+1.263*v*v*v);pcSlope[c]=b*(1.417-4.240*v+3.789*v*v);
  }}
 bool direct()const{return props.get<word>("linear_solver")=="direct";}
 static p011NonOrth::Vector eigenVector(const vector& v){return {v.x(),v.y(),v.z()};}
 vectorField gradient(const std::string& key,const scalarField& value,const labelList& node,
     const scalarField& bc,const boolList& fixed,const scalarField* normal=nullptr,
     const scalarField* diffusion=nullptr,const vectorField* drivingFlux=nullptr)
 {
  auto& stencil=gradientStencils[key];
  bool changed=false;
  if(diffusion){auto& previous=gradientDiffusion[key];changed=previous.size()!=diffusion->size();
   if(!changed)forAll(previous,c)if(previous[c]!=(*diffusion)[c]){changed=true;break;}
   if(changed)previous=*diffusion;}
  if(drivingFlux){auto& previous=gradientDriving[key];bool driveChanged=previous.size()!=drivingFlux->size();
   if(!driveChanged)forAll(previous,c)if(previous[c]!=(*drivingFlux)[c]){driveChanged=true;break;}
   if(driveChanged){previous=*drivingFlux;changed=true;}}
  if(changed)stencil.reset();
  if(!stencil){stencil.reset(new p011NonOrth::Stencil(mesh.nCells()));
   for(label i=0;i<label(faces.size());i++){const auto& f=faces[i];bool ao=node[f.o]>=0,an=f.n>=0&&node[f.n]>=0;
    if(ao&&an){vector d=(f.dO+f.dN)*f.normal+f.tO-f.tN;
     vector owner=d,neighbour=-d;scalar ownerOffset=0,neighbourOffset=0;
     if(diffusion){scalar ko=(*diffusion)[f.o],kn=(*diffusion)[f.n];
      if(ko<=0||kn<=0)FatalErrorInFunction<<"Gradient requires positive active diffusivity"<<exit(FatalError);
      // Continuity of tangential gradient and normal diffusive flux gives
      // a different virtual displacement on each side of a material jump.
      // Using raw centre differences here is inconsistent on skew interfaces.
      owner+=f.dN*(ko/kn-1)*f.normal;neighbour-=f.dO*(kn/ko-1)*f.normal;
      if(drivingFlux){scalar jump=((*drivingFlux)[f.o]-(*drivingFlux)[f.n])&f.normal;
       ownerOffset=f.dN*jump/kn;neighbourOffset=f.dO*jump/ko;}}
     stencil->addDifference(f.o,f.n,eigenVector(owner),ownerOffset);stencil->addDifference(f.n,f.o,eigenVector(neighbour),neighbourOffset);}
    else for(int side=0;side<2;side++){label c=side?f.n:f.o;if(c<0||node[c]<0)continue;scalar sign=side?-1:1;
     if(fixed[i])stencil->addFixed(c,i,eigenVector(side?f.tN-f.dN*f.normal:f.tO+f.dO*f.normal));
     else stencil->addNormal(c,i,eigenVector(sign*f.normal),sign);}
   }stencil->finalize();}
  scalarField zero;if(!normal)zero.setSize(faces.size(),0);
  auto reconstructed=stencil->gradients(value,bc,normal?*normal:zero);vectorField result(mesh.nCells(),vector::zero);
  forAll(result,c)result[c]=vector(reconstructed[c][0],reconstructed[c][1],reconstructed[c][2]);return result;
 }
 scalar tangentJump(const Face& f,const vectorField& grad)const{return (grad[f.o]&f.tO)-(f.n>=0?(grad[f.n]&f.tN):0.);}
 // Conservative scalar diffusion+upwind advection. Inactive cells are sealed.
 // Danckwerts inlet: prescribed total species flux, zero diffusive contribution.
 BlockResult transport(const labelList& node,label count,volScalarField& value,
   const scalarField& diff,const scalarField& adv,const scalarField& source,const scalarField& sink,
   const scalarField& bc,scalar relaxation,bool wallFixed=false,bool outletFixed=false,
   const scalarField* extra=nullptr,const scalarField* faceScale=nullptr)
 {
  std::vector<Triplet> trip;Vec diag=Vec::Zero(count),rhs=Vec::Zero(count);
  boolList fixed(faces.size(),false);for(label i=0;i<label(faces.size());i++)fixed[i]=faces[i].n<0&&((wallFixed&&faces[i].kind==3)||(outletFixed&&faces[i].kind==2));
  auto grad=gradient("transport-"+std::string(value.name()),value.primitiveField(),node,bc,fixed,nullptr,&diff);
  scalarField correction(faces.size(),0);
  forAll(node,c)if(node[c]>=0){rhs[node[c]]=source[c]*mesh.V()[c];diag[node[c]]=sink[c]*mesh.V()[c];}
  for(label i=0;i<label(faces.size());i++){const auto& f=faces[i];label a=node[f.o],b=f.n>=0?node[f.n]:-1;if(a<0)continue;
   scalar q=adv[i],e=extra?(*extra)[i]:0;
   if(b>=0){scalar k=diff[f.o]>0&&diff[f.n]>0?f.area/(f.dO/diff[f.o]+f.dN/diff[f.n]):0;
    if(faceScale)k*=(*faceScale)[i];
    correction[i]=k*tangentJump(f,grad);e+=correction[i];
    diag[a]+=k+max(q,0.);diag[b]+=k+max(-q,0.);trip.emplace_back(a,b,-k+min(q,0.));trip.emplace_back(b,a,-k-max(q,0.));rhs[a]-=e;rhs[b]+=e;
   }else if(f.n<0){
    if(f.kind==1){rhs[a]-=q*bc[i];}
    else if(f.kind==2){if(q<0)rhs[a]-=q*bc[i];else diag[a]+=q;}
    if((wallFixed&&f.kind==3)||(outletFixed&&f.kind==2)){
     scalar k=diff[f.o]*f.area/f.dO*(faceScale?(*faceScale)[i]:1);correction[i]=k*(grad[f.o]&f.tO);diag[a]+=k;rhs[a]+=k*bc[i]-correction[i];}
   }
  }
  for(label i=0;i<count;i++)trip.emplace_back(i,i,diag[i]);SparseMatrix A(count,count);A.setFromTriplets(trip.begin(),trip.end());
  LinearBlock solve(A,direct());Vec answer=solve.solve(rhs),v(count);
  forAll(node,c)if(node[c]>=0){value[c]+=relaxation*(answer[node[c]]-value[c]);v[node[c]]=value[c];}
  Vec residual=A*v-rhs;scalarField flux(faces.size(),0);
  grad=gradient("transport-"+std::string(value.name()),value.primitiveField(),node,bc,fixed,nullptr,&diff);
  for(label i=0;i<label(faces.size());i++){const auto& f=faces[i];if(node[f.o]<0)continue;scalar q=adv[i];
   if(f.n>=0&&node[f.n]>=0){scalar k=diff[f.o]>0&&diff[f.n]>0?f.area/(f.dO/diff[f.o]+f.dN/diff[f.n]):0;
    if(faceScale)k*=(*faceScale)[i];
    scalar fresh=k*tangentJump(f,grad);residual[node[f.o]]+=fresh-correction[i];residual[node[f.n]]-=fresh-correction[i];
    flux[i]=q*(q>=0?value[f.o]:value[f.n])+k*(value[f.o]-value[f.n])+fresh+(extra?(*extra)[i]:0);}
   else if(f.n<0){if(f.kind==1)flux[i]=q*bc[i];else if(f.kind==2)flux[i]=q*(q>=0?value[f.o]:bc[i]);
    if((wallFixed&&f.kind==3)||(outletFixed&&f.kind==2)){scalar k=diff[f.o]*f.area/f.dO*(faceScale?(*faceScale)[i]:1),fresh=k*(grad[f.o]&f.tO);
     residual[node[f.o]]+=fresh-correction[i];flux[i]+=k*(value[f.o]-bc[i])+fresh;}}
  }
  scalar norm=residual.lpNorm<1>()/max(rhs.lpNorm<1>(),1e-14);value.correctBoundaryConditions();return {norm,flux};
 }
 void charge(scalar voltage);
 void flow();
 void water();
 void species();
 void refreshMolarDiffusion();
 void refreshGasFluxes();
 void thermal();
 void writeFlux(surfaceScalarField& field,const scalarField& flux){for(label i=0;i<label(faces.size());i++){const auto& f=faces[i];
  if(f.patch<0)field[f.index]=flux[i];else field.boundaryFieldRef()[f.patch][f.index]=flux[i];}}
};

