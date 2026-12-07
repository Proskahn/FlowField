#pragma once
#include "Common.H"
#include "LiquidFlux.H"
inline void Model::water()
{
 if(prescribedWetVapor()){
  // Paper-style ideal wet material. The net crossover is a declared model
  // input; intrinsic drag and back diffusion are not separately resolved.
  // div(ionicQ)=iv*V, so the SAME charge-linked flux gives conservative
  // donor/receiver water sources, without a hidden hydration reservoir.
  const scalar net=par("net_water_transport_coefficient");
  if(net<0||!std::isfinite(net))FatalErrorInFunction<<"Invalid net water coefficient"<<exit(FatalError);
  forAll(mat,c){lambda[c]=ionic(c)?waterEq(1.):0;s[c]=0;phaseRate[c]=0;
   scalar production=mat[c]==3?-iv[c]/(2*FARADAY):0;
   // Existing source accounting uses vapor=-sorbRate and
   // membrane=production+sorbRate. Here sorbRate is a conservative exchange,
   // NOT the finite-rate sorption closure used by the multiphase model.
   sorbRate[c]=cl(c)?net*iv[c]/FARADAY-production:0;
  }
  forAll(waterQ,i){waterQ[i]=net*ionicQ[i]/FARADAY;liquidQ[i]=0;}
  lambda.correctBoundaryConditions();s.correctBoundaryConditions();
  membraneResidual=chargeResidual;liquidResidual=0;return;
 }
 label n=mesh.nCells();scalarField diff(n,0),source(n,0),sink(n,0),bc(faces.size(),0),zero(faces.size(),0),drag(faces.size(),0),target(n,0);
 forAll(mat,c)if(ionic(c)){
  diff[c]=cap(c)*par("membrane_diffusivity")*std::exp(2416*(1/303.-1/T[c]));
  if(cl(c)){scalar a=ct[c]*yw[c]/(psat(T[c])/(RGAS*T[c]));target[c]=waterEq(a+2*s[c]);
   sink[c]=cap(c)*par("sorption_rate");source[c]=sink[c]*target[c]+(mat[c]==3?-iv[c]/(2*FARADAY):0);}}
 for(label i=0;i<label(faces.size());i++){const auto& f=faces[i];if(f.n>=0&&ionic(f.o)&&ionic(f.n))
  drag[i]=2.5*(lambda[f.o]+lambda[f.n])/(2*22)*ionicQ[i]/FARADAY;}
 auto membrane=transport(ionNode,nion,lambda,diff,zero,source,sink,bc,par("scalar_relaxation"),false,false,&drag);
 membraneResidual=membrane.residual;waterQ=membrane.flux;
 forAll(mat,c)sorbRate[c]=cl(c)?sink[c]*(target[c]-lambda[c]):0;
 // Liquid Darcy pressure is p+pc in hydrophobic pores; channel water follows
 // the carrier velocity with a declared dispersion coefficient (paper Eq. 13).
 scalar molLiquid=par("liquid_density")/MW;
 scalarField carrier(volumeQ);if(!massAverage())forAll(carrier,i)carrier[i]=gasQ[i]/faceC(faces[i]);
 scalarField evap(n,0),cond(n,0),baseMobility(n,0),potential(n,0);
 labelList channelNode(n,-1);boolList sealed(faces.size(),false);
 forAll(mat,c)if(gas(c)){
  if(channel(c))channelNode[c]=gasNode[c];
  baseMobility[c]=channel(c)?rAU[c]*mu[c]/par("liquid_viscosity"):porousMobility(c,par("liquid_viscosity"));
  potential[c]=p[c]+pc[c];
 }
 label limitedCells=0;
 auto saturationGradient=[&]()
 {
  // Saturation is discontinuous between free channels and porous media.
  // Channel dispersion must not reconstruct through that material jump.
  auto grad=gradient("channel-liquid-saturation",s.primitiveField(),channelNode,zero,sealed);
  scalarField factor(n,1);
  for(label i=0;i<label(faces.size());i++){const auto& f=faces[i];
   for(int side=0;side<2;side++){label c=side?f.n:f.o;if(c<0||!channel(c))continue;
    vector tangent=side?f.tN:f.tO;
    vector delta=tangent+(side?-f.dN:f.dO)*f.normal;
    factor[c]=min(factor[c],p011Liquid::boundFactor(s[c],grad[c]&delta));
    factor[c]=min(factor[c],p011Liquid::boundFactor(s[c],grad[c]&tangent));
   }}
  limitedCells=0;forAll(mat,c)if(channel(c)){
   if(factor[c]<1-1e-12)limitedCells++;
   grad[c]*=max(0.,factor[c]);
  }
  return grad;
 };
 auto gradS=saturationGradient();
 auto gradPotential=gradient("liquid-potential",potential,gasNode,zero,sealed,nullptr,&baseMobility);
 scalarField kO(faces.size(),0),kN(faces.size(),0),darcyScale(faces.size(),0);
 std::vector<Triplet> trip;Vec diagonal=Vec::Zero(ng),rhs=Vec::Zero(ng);
 forAll(mat,c)if(gas(c)){scalar excess=ct[c]*yw[c]-psat(T[c])/(RGAS*T[c]);
  scalar rate=par("phase_change_rate")*eps[c];cond[c]=rate*max(excess,0.);
  evap[c]=rate*max(-excess,0.)/(s[c]+1e-4);scalar storage=eps[c]*molLiquid/par("liquid_pseudo_time");
  diagonal[gasNode[c]]+=(evap[c]+storage)*mesh.V()[c];rhs[gasNode[c]]+=(cond[c]+storage*s[c])*mesh.V()[c];}
 for(label i=0;i<label(faces.size());i++){const auto& f=faces[i];if(!gas(f.o)||(f.n>=0&&!gas(f.n))||f.kind==3||f.kind==1)continue;
  label a=gasNode[f.o];if(f.n<0){kO[i]=max(carrier[i],0.)*molLiquid/(1-s[f.o]);diagonal[a]+=kO[i];continue;}
  label b=gasNode[f.n];
  if(channel(f.o)&&channel(f.n)){
   scalar q=carrier[i]*molLiquid/(1-(carrier[i]>=0?s[f.o]:s[f.n]));
   scalar k=par("channel_liquid_dispersion")*molLiquid*f.area/(f.dO+f.dN);
   kO[i]=p011Liquid::dispersionCoefficient(k,s[f.o],gradS[f.o]&f.tO)+max(q,0.);
   kN[i]=p011Liquid::dispersionCoefficient(k,s[f.n],gradS[f.n]&f.tN)+max(-q,0.);
  }else{
   scalar drive=potential[f.o]-potential[f.n]+tangentJump(f,gradPotential);
   darcyScale[i]=molLiquid*f.area/(f.dO/baseMobility[f.o]+f.dN/baseMobility[f.n]);
   auto k=p011Liquid::darcyCoefficients(darcyScale[i],s[f.o],s[f.n],drive,pcSlope[f.o],pcSlope[f.n]);
   kO[i]=k.owner;kN[i]=k.neighbour;
  }
  // Positive coefficients make an M-matrix with a nonnegative source. The
  // same face flux enters its two cells with opposite signs, including all
  // limited nonorthogonal corrections. No cell inventory is clipped.
  diagonal[a]+=kO[i];diagonal[b]+=kN[i];
  trip.emplace_back(a,b,-kN[i]);trip.emplace_back(b,a,-kO[i]);
 }
 for(label a=0;a<ng;a++)trip.emplace_back(a,a,diagonal[a]);SparseMatrix A(ng,ng);A.setFromTriplets(trip.begin(),trip.end());
 LinearBlock solve(A,direct());Vec answer=solve.solve(rhs);
 if(answer.minCoeff()<0){
  // A roundoff-level negative from Krylov/direct algebra is repaired by a
  // positive Gauss-Seidel solve of the SAME conservative linear system.
  // This is a solve, not clipping or adding liquid to the field.
  Eigen::SparseMatrix<double,Eigen::RowMajor> rows=A;answer=Vec::Zero(ng);bool solved=false;
  for(label sweep=0;sweep<20000;sweep++){
   for(label a=0;a<ng;a++){scalar value=rhs[a];
    for(Eigen::SparseMatrix<double,Eigen::RowMajor>::InnerIterator e(rows,a);e;++e)if(e.col()!=a)value-=e.value()*answer[e.col()];
    answer[a]=value/diagonal[a];}
   if(sweep%10==0&&(A*answer-rhs).norm()<1e-9*max(rhs.norm(),1e-30)){solved=true;break;}}
  if(!solved||answer.minCoeff()<0)FatalErrorInFunction<<"Positive liquid linear solve failed"<<exit(FatalError);
 }
 scalar step=par("scalar_relaxation");
 forAll(mat,c)if(gas(c)){scalar ds=answer[gasNode[c]]-s[c];
  if(step*ds>.8*(.98-s[c]))step=.8*(.98-s[c])/ds;}
 forAll(mat,c)if(gas(c)){
  s[c]+=step*(answer[gasNode[c]]-s[c]);phaseRate[c]=cond[c]-evap[c]*s[c];
  scalar v=s[c],b=channel(c)?0:-par("surface_tension")*std::cos(par("contact_angle_deg")*constant::mathematical::pi/180)*std::sqrt(eps[c]/K[c]);
  potential[c]=p[c]+b*(1.417*v-2.120*v*v+1.263*v*v*v);
 }
 gradS=saturationGradient();
 gradPotential=gradient("liquid-potential",potential,gasNode,zero,sealed,nullptr,&baseMobility);
 scalarField net(n,0);
 for(label i=0;i<label(faces.size());i++){const auto& f=faces[i];liquidQ[i]=0;
  if(!gas(f.o)||(f.n>=0&&!gas(f.n))||f.kind==3||f.kind==1)continue;
  if(f.n<0)liquidQ[i]=max(carrier[i],0.)*molLiquid*s[f.o]/(1-s[f.o]);
  else if(channel(f.o)&&channel(f.n)){
   scalar q=carrier[i]*molLiquid/(1-(carrier[i]>=0?s[f.o]:s[f.n]));
   scalar k=par("channel_liquid_dispersion")*molLiquid*f.area/(f.dO+f.dN);
   liquidQ[i]=q*(q>=0?s[f.o]:s[f.n])
    +p011Liquid::dispersionCoefficient(k,s[f.o],gradS[f.o]&f.tO)*s[f.o]
    -p011Liquid::dispersionCoefficient(k,s[f.n],gradS[f.n]&f.tN)*s[f.n];
  }else{
   scalar drive=potential[f.o]-potential[f.n]+tangentJump(f,gradPotential);
   scalar donor=s[drive>=0?f.o:f.n];
   liquidQ[i]=darcyScale[i]*std::pow(donor,3)*drive;
  }
  net[f.o]+=liquidQ[i];if(f.n>=0)net[f.n]-=liquidQ[i];
 }
 scalar residual=0;forAll(mat,c)if(gas(c))residual+=mag(net[c]-phaseRate[c]*mesh.V()[c]);
 liquidResidual=residual/max(par("reference_current_density")*par("reactionArea")/(2*FARADAY),1e-14);
 if(mesh.time().timeIndex()%100==0)Info<<"P011 liquid reconstruction: limited channel cells="<<limitedCells<<"; update="<<step<<endl;
 s.correctBoundaryConditions();
}

inline void Model::thermal()
{
 label n=mesh.nCells();labelList node(n);scalarField k(n,0),source(n,0),sink(n,0),adv(faces.size(),0),bc(faces.size(),par("temperature_K"));
 const scalar solidK[9]={100,0,1.5,1,.2,1,1.5,0,100};
 forAll(mat,c){node[c]=c;scalar kg=anode(c)?.19:.028;
  k[c]=gas(c)?(1-eps[c])*solidK[mat[c]]+eps[c]*((1-s[c])*kg+s[c]*par("liquid_conductivity")):solidK[mat[c]];
  source[c]=heat[c]+phaseRate[c]*MW*par("latent_heat");}
 for(label i=0;i<label(faces.size());i++){const auto& f=faces[i];label donor=gasQ[i]>=0||f.n<0?f.o:f.n;
  scalar cp=29.+5*yw[donor];adv[i]=speciesHeat()?p011Mixture::heatCapacityFlow(gasQ[i],vaporQ[i],liquidQ[i]):gasQ[i]*cp+liquidQ[i]*MW*4180.;
  // Sensible enthalpy reference at imposed feed/wall temperature.
  source[f.o]+=adv[i]*par("temperature_K")/mesh.V()[f.o];if(f.n>=0)source[f.n]-=adv[i]*par("temperature_K")/mesh.V()[f.n];}
 auto result=transport(node,n,T,k,adv,source,sink,bc,par("scalar_relaxation"),true);
 heatQ=result.flux;scalarField net(n,0);
 for(label i=0;i<label(faces.size());i++){const auto& f=faces[i];heatQ[i]-=adv[i]*par("temperature_K");net[f.o]+=heatQ[i];if(f.n>=0)net[f.n]-=heatQ[i];}
 scalar numerator=0,scale=0;forAll(mat,c){scalar q=(heat[c]+phaseRate[c]*MW*par("latent_heat"))*mesh.V()[c];numerator+=mag(net[c]-q);scale+=mag(q);}
 energyResidual=numerator/max(scale,1e-12);
 if(massAverage())for(label i=0;i<label(faces.size());i++){const auto& f=faces[i];
  if(f.kind==2&&massQ[i]<0)T.boundaryFieldRef()[f.patch][f.index]=par("temperature_K");}
}
