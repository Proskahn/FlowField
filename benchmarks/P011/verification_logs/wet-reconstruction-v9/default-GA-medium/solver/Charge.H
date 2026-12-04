#pragma once
#include "Common.H"
#include "ChargeNewton.H"
inline void Model::charge(scalar voltage)
{
 label nc=mesh.nCells(),nn=0;labelList sn(nc,-1),en(nc,-1);scalarField sigmaS(nc,0),sigmaE(nc,0),pref(nc,0),betaOx(nc,0),betaRed(nc,0);
 // Electrode overrides are explicit in new cases; old property dictionaries
 // retain their shared concentration normalization and reaction order.
 auto concentrationParameter=[&](const word& key,const word& legacy){return props.found(key)?par(key):par(legacy);};
 const scalar anCref=concentrationParameter("anode_reference_concentration","reference_concentration"),caCref=concentrationParameter("cathode_reference_concentration","reference_concentration");
 const scalar anGamma=concentrationParameter("anode_concentration_exponent","concentration_exponent"),caGamma=concentrationParameter("cathode_concentration_exponent","concentration_exponent");
 const word conductivityModel=props.found("membrane_conductivity_model")?props.get<word>("membrane_conductivity_model"):word("local_hydration");
 if(conductivityModel!="local_hydration"&&conductivityModel!="saturated_vapor"&&conductivityModel!="saturated_vapor_all_ionomer")FatalErrorInFunction<<"Unknown membrane conductivity model"<<exit(FatalError);
 forAll(mat,c){if(electronic(c))sn[c]=nn++;if(ionic(c))en[c]=nn++;
  sigmaS[c]=par(mat[c]==0||mat[c]==8?"electronic_conductivity_bp":cl(c)?"electronic_conductivity_cl":"electronic_conductivity_gdl");
  if(ionic(c)){
   // This optional constitutive approximation does not overwrite lambda or
   // change the membrane-water equation. The all-ionomer mode extends the
   // same material assumption to CL ionomer, retaining its volume correction.
   scalar conductiveHydration=((mat[c]==4&&conductivityModel=="saturated_vapor")||conductivityModel=="saturated_vapor_all_ionomer")?waterEq(1.):lambda[c];
   sigmaE[c]=(.5139*conductiveHydration-.326)*std::exp(1268*(1/303.-1/T[c]))*(mat[c]==4?1:std::pow(par("ionomer_fraction"),1.5));
   if(sigmaE[c]<=0)FatalErrorInFunction<<"Nonpositive proton conductivity; membrane hydration out of range"<<exit(FatalError);}
  if(cl(c)){scalar cref=anode(c)?anCref:caCref,gamma=anode(c)?anGamma:caGamma;
   scalar base=par(anode(c)?"exchange_current_anode":"exchange_current_cathode")*std::exp(par(anode(c)?"activation_energy_anode":"activation_energy_cathode")/RGAS*(1/par("kinetic_reference_temperature")-1/T[c]));
   pref[c]=base*std::pow(max(1-s[c],1e-12),1.5)*std::pow(max(ct[c]*yr[c]/cref,1e-16),gamma);
   betaOx[c]=par(anode(c)?"anode_oxidation_transfer_coefficient":"cathode_oxidation_transfer_coefficient")*FARADAY/(RGAS*T[c]);
   betaRed[c]=par(anode(c)?"anode_reduction_transfer_coefficient":"cathode_reduction_transfer_coefficient")*FARADAY/(RGAS*T[c]);}
 }
 struct Edge{label a,b,o,n,f,type;scalar k;};std::vector<Edge> edges;
 Vec diag=Vec::Zero(nn),x(nn);
 forAll(mat,c){if(sn[c]>=0)x[sn[c]]=phiS[c];if(en[c]>=0)x[en[c]]=phiE[c];}
 for(label i=0;i<label(faces.size());i++){const auto& f=faces[i];label o=f.o,n=f.n;
  if(n>=0){for(int type=0;type<2;type++){const auto& node=type?en:sn;const auto& k=type?sigmaE:sigmaS;
   if(node[o]>=0&&node[n]>=0)edges.push_back({node[o],node[n],o,n,i,type,f.area/(f.dO/k[o]+f.dN/k[n])});}}
  else if(f.kind==3&&sn[o]>=0){word name=mesh.boundary()[f.patch].name();
   if(name=="anodeTerminal"||name=="cathodeTerminal"){scalar k=sigmaS[o]*f.area/f.dO;diag[sn[o]]+=k;}}
 }
 boolList terminal(faces.size(),false),sealed(faces.size(),false);scalarField terminalValue(faces.size(),0),zero(faces.size(),0);
 for(label i=0;i<label(faces.size());i++){const auto& f=faces[i];if(f.n<0&&f.kind==3){word name=mesh.boundary()[f.patch].name();
  terminal[i]=name=="anodeTerminal"||name=="cathodeTerminal";terminalValue[i]=name=="cathodeTerminal"?voltage:0;}}
 scalarField edgeCorrection(edges.size(),0),terminalCorrection(faces.size(),0);Vec correction=Vec::Zero(nn);
 auto updateCorrections=[&](const Vec& v){scalarField vs(nc,0),ve(nc,0);forAll(mat,c){if(sn[c]>=0)vs[c]=v[sn[c]];if(en[c]>=0)ve[c]=v[en[c]];}
  auto gs=gradient("charge-electronic",vs,sn,terminalValue,terminal,nullptr,&sigmaS),ge=gradient("charge-ionic",ve,en,zero,sealed,nullptr,&sigmaE);correction.setZero();
  for(label j=0;j<label(edges.size());j++){const auto& e=edges[j];edgeCorrection[j]=e.k*tangentJump(faces[e.f],e.type?ge:gs);
   correction[e.a]+=edgeCorrection[j];correction[e.b]-=edgeCorrection[j];}
  for(label j=0;j<label(faces.size());j++){const auto& f=faces[j];terminalCorrection[j]=0;if(terminal[j]&&sn[f.o]>=0){
   terminalCorrection[j]=sigmaS[f.o]*f.area/f.dO*(gs[f.o]&f.tO);correction[sn[f.o]]+=terminalCorrection[j];}}
 };
 // Least-squares reconstruction is a linear operator on cell potentials.
 // Differentiate its complete stencil exactly, so Newton solves the actual
 // corrected charge equations in one block rather than repeatedly converging
 // a frozen two-point approximation in an inner defect-correction loop.
 updateCorrections(x);std::vector<Triplet> diffusionJacobian;
 for(label i=0;i<nn;i++)diffusionJacobian.emplace_back(i,i,diag[i]);
 for(const auto& e:edges){diffusionJacobian.emplace_back(e.a,e.a,e.k);diffusionJacobian.emplace_back(e.b,e.b,e.k);
  diffusionJacobian.emplace_back(e.a,e.b,-e.k);diffusionJacobian.emplace_back(e.b,e.a,-e.k);
  const auto& stencil=*gradientStencils[e.type?"charge-ionic":"charge-electronic"];const auto& node=e.type?en:sn;
  auto add=[&](int cell,double coefficient){diffusionJacobian.emplace_back(e.a,node[cell],coefficient);diffusionJacobian.emplace_back(e.b,node[cell],-coefficient);};
  stencil.projectedDerivative(e.o,eigenVector(e.k*faces[e.f].tO),add);
  stencil.projectedDerivative(e.n,eigenVector(-e.k*faces[e.f].tN),add);
 }
 const auto& electronicStencil=*gradientStencils["charge-electronic"];
 for(label j=0;j<label(faces.size());j++){const auto& f=faces[j];if(terminal[j]&&sn[f.o]>=0){
  scalar k=sigmaS[f.o]*f.area/f.dO;
  electronicStencil.projectedDerivative(f.o,eigenVector(k*f.tO),[&](int cell,double coefficient){diffusionJacobian.emplace_back(sn[f.o],sn[cell],coefficient);});}}
 // Merge repeated extended-stencil entries once per coupled iteration.
 // Subsequent Newton assemblies only copy this compact linear block.
 {SparseMatrix compact(nn,nn);compact.setFromTriplets(diffusionJacobian.begin(),diffusionJacobian.end());
  std::vector<Triplet> unique;unique.reserve(compact.nonZeros());
  for(int j=0;j<compact.outerSize();j++)for(SparseMatrix::InnerIterator entry(compact,j);entry;++entry)
   if(entry.value()!=0.)unique.emplace_back(entry.row(),entry.col(),entry.value());
  diffusionJacobian.swap(unique);}
 auto assemble=[&](const Vec& v,Vec& residual,std::vector<Triplet>* jac){
  updateCorrections(v);
  residual=correction;
  // Form small voltage differences before multiplying by the large plate
  // conductance, avoiding cancellation between two large terminal currents.
  for(label j=0;j<label(faces.size());j++){const auto& f=faces[j];if(terminal[j]&&sn[f.o]>=0)
   residual[sn[f.o]]+=sigmaS[f.o]*f.area/f.dO*(v[sn[f.o]]-terminalValue[j]);}
  if(jac)*jac=diffusionJacobian;
  auto link=[&](label a,label b,scalar q,scalar d){residual[a]+=q;residual[b]-=q;
   if(jac){jac->emplace_back(a,a,d);jac->emplace_back(b,b,d);jac->emplace_back(a,b,-d);jac->emplace_back(b,a,-d);}};
  for(const auto& e:edges){scalar q=e.k*(v[e.a]-v[e.b]);residual[e.a]+=q;residual[e.b]-=q;}
  forAll(mat,c)if(cl(c)){scalar eta=v[sn[c]]-v[en[c]]-(anode(c)?0:par("open_circuit_voltage"));
   const auto kinetic=p011Charge::kinetics(pref[c],betaOx[c],betaRed[c],eta);
   link(sn[c],en[c],kinetic.rate*mesh.V()[c],kinetic.slope*mesh.V()[c]);}
 };
 const scalar currentScale=par("reference_current_density")*par("reactionArea");
 try{
  auto result=p011Charge::solve(x,currentScale,assemble,[&](const SparseMatrix& A,const Vec& rhs)->Vec{
   LinearBlock lu(A,direct());return lu.solve(rhs);
  });
  chargeResidual=result.residual;
  if(result.stagnated)Info<<"P011: charge Newton stagnated within acceptance; residual="<<chargeResidual<<endl;
 }catch(const std::exception& error){
  FatalErrorInFunction<<error.what()<<exit(FatalError);
 }
 // thermoneutral_voltage is liquid-product HHV. Reaction water uses the
 // vapor enthalpy reference; condensation latent heat is added in thermal().
 iv.primitiveFieldRef()=0;heat.primitiveFieldRef()=0;ionicQ=0;
 forAll(mat,c){if(sn[c]>=0)phiS[c]=x[sn[c]];if(en[c]>=0)phiE[c]=x[en[c]];
  if(cl(c)){scalar eta=phiS[c]-phiE[c]-(anode(c)?0:par("open_circuit_voltage"));
   iv[c]=p011Charge::kinetics(pref[c],betaOx[c],betaRed[c],eta).rate;heat[c]=iv[c]*eta+mag(iv[c])*.5*(par("thermoneutral_voltage")-par("open_circuit_voltage")-MW*par("latent_heat")/(2*FARADAY));}}
 for(label j=0;j<label(edges.size());j++){const auto& e=edges[j];scalar d=x[e.a]-x[e.b],q=e.k*d+edgeCorrection[j],power=q*d;
  heat[e.o]+=.5*power/mesh.V()[e.o];heat[e.n]+=.5*power/mesh.V()[e.n];if(e.type)ionicQ[e.f]=q;}
 for(label j=0;j<label(faces.size());j++){const auto& f=faces[j];if(f.n<0&&f.kind==3&&sn[f.o]>=0){word name=mesh.boundary()[f.patch].name();
  if(name=="anodeTerminal"||name=="cathodeTerminal"){scalar v=name=="cathodeTerminal"?voltage:0;
   heat[f.o]+=(sigmaS[f.o]*f.area/f.dO*(phiS[f.o]-v)+terminalCorrection[j])*(phiS[f.o]-v)/mesh.V()[f.o];phiS.boundaryFieldRef()[f.patch][f.index]=v;}}}
 phiS.correctBoundaryConditions();phiE.correctBoundaryConditions();iv.correctBoundaryConditions();heat.correctBoundaryConditions();
}
