#include "Mixture.H"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using Species=std::array<double,3>;
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
void close(double a,double b,double scale=1.){
 require(std::isfinite(a)&&std::isfinite(b)&&std::abs(a-b)<=3e-13*std::max(scale,std::max(std::abs(a),std::abs(b))),
         "Mixture independent identity failed");
}
double dot(const Species&a,const Species&b){double sum=0;for(unsigned i=0;i<3;i++)sum+=a[i]*b[i];return sum;}
double sum(const Species&a){return a[0]+a[1]+a[2];}

void weightedClosure(bool anode)
{
 const Species mass=anode?Species{{.002,.018,.028}}:Species{{.032,.018,.028}};
 for(double water:{.01,.3,.8})for(double F:{-2e-7,0.,1e-10,3e-7})
  for(double reactDiff:{-7e-6,0.,4e-6})for(double waterDiff:{-2e-6,0.,5e-6}){
   const auto x=p011Mixture::moleFractions(.15*(1-water),water,anode);
   const auto J=p011Mixture::closeMolarDiffusion(reactDiff,waterDiff,anode);
   const auto got=p011Mixture::decompose(F,x,J,mass);
   const double D=dot(mass,J),M=dot(mass,x),N=(F-D)/M;
   close(got.meanMass,M,.001);close(got.diffusiveMass,D,1e-8);
   close(dot(mass,got.frameDiffusive),0.,1e-7);
   close(dot(mass,got.total),F,1e-7);close(sum(got.total),N,1e-5);
   close(got.totalMolar,N,1e-5);
   for(unsigned i=0;i<3;i++){
    close(got.total[i],x[i]*F/M+got.frameDiffusive[i],1e-5);
    close(got.total[i],x[i]*N+J[i],1e-5);
   }
   if(anode){close(got.total[2],0.,1e-10);close(J[0],-J[1],1e-5);}
  }
}

void comoving()
{
 // Independent conservative upwind momentum assembly on a 3-cell line with
 // prescribed end velocities. F values deliberately include opposing flows,
 // expansion, and contraction. The correction removes discrete div(F)*U.
 for(const auto& F:{std::array<double,4>{{1.2e-7,.8e-7,-.2e-7,.4e-7}},
                    std::array<double,4>{{2e-7,2.4e-7,2.2e-7,2.8e-7}},
                    std::array<double,4>{{-.7e-7,-1e-7,-.3e-7,-.9e-7}}}){
  double A[3][3]={{0}},rhs[3]={0};const double u=3.25;
  for(unsigned f=1;f<3;f++){
   const unsigned o=f-1,n=f;const double q=F[f];
   A[o][o]+=std::max(q,0.);A[n][n]+=std::max(-q,0.);
   A[o][n]+=std::min(q,0.);A[n][o]-=std::max(q,0.);
  }
  const double left=-F[0],right=F[3];
  if(left>=0)A[0][0]+=left;else rhs[0]-=left*u;
  if(right>=0)A[2][2]+=right;else rhs[2]-=right*u;
  double oldResidual=0;
  for(unsigned c=0;c<3;c++){
   double value=-rhs[c];for(unsigned j=0;j<3;j++)value+=A[c][j]*u;
   oldResidual+=std::abs(value);
   A[c][c]-=F[c+1]-F[c];
   value=-rhs[c];for(unsigned j=0;j<3;j++)value+=A[c][j]*u;
   close(value,0.,1e-7);require(A[c][c]>=-1e-20,"Negative co-moving advective diagonal");
   for(unsigned j=0;j<3;j++)if(c!=j)require(A[c][j]<=0,"Positive off-diagonal");
  }
  require(oldResidual>1e-8,"Negative control must detect omission of co-moving source");
 }
}

int main(int argc,char**argv){try{
 require(argc==2,"provide scenario");const std::string name=argv[1];
 if(name=="binary"||name=="ternary")weightedClosure(name=="binary");
 else if(name=="counterdiffusion"){
  const Species x{{.7,.3,0}},J{{-1e-6,1e-6,0}},m{{.002,.018,.028}};
  const auto still=p011Mixture::decompose(0.,x,J,m);
  close(dot(m,still.total),0.,1e-8);require(still.totalMolar<0,"Mass-stationary mixture can have molar flow");
  const auto reversal=p011Mixture::decompose(1e-9,x,J,m);
  require(reversal.totalMolar<0,"Mass and molar flows must be allowed opposite signs");
  close(dot(m,reversal.total),1e-9,1e-8);
  // A mass-upwind composition remains conservative only when the SAME x is
  // used in advection, correction and conversion. Swapping the molar donor
  // after decomposition is a deliberately failing alternative.
  const Species wrong{{.2,.8,0}};double bad=0;
  for(unsigned i=0;i<3;i++)bad+=m[i]*(wrong[i]*reversal.totalMolar+J[i]);
  require(std::abs(bad-1e-9)>1e-8,"Mixed-donor negative control should violate mass identity");
 }else if(name=="uniform"){
  for(bool anode:{false,true})for(double N:{-3e-6,0.,7e-6}){
   const auto x=p011Mixture::moleFractions(.2,.3,anode),m=p011Mixture::molarMasses(anode);
   const double F=dot(x,m)*N;const auto got=p011Mixture::decompose(F,x,{{0,0,0}},m);
   close(got.totalMolar,N,1e-5);close(got.correctionMolar,0.,1e-5);
   for(unsigned i=0;i<3;i++)close(got.total[i],x[i]*N,1e-5);
  }
 }else if(name=="sources"){
  // Paired charge-linked water crossover cancels from the combined cell mass
  // balance. Hydrogen + oxygen -> water uses independently stated masses.
  const double faraday=96485.33212,current=13750.;
  for(double net:{0.,.2,.35}){
   const double h=-current/(2*faraday),o=-current/(4*faraday);
   const double wa=-net*current/faraday,wc=(net+.5)*current/faraday;
   close(p011Mixture::massSource(h,wa,true),.002*h+.018*wa,.001);
   close(p011Mixture::massSource(o,wc,false),.032*o+.018*wc,.001);
   close(p011Mixture::massSource(h,wa,true)+p011Mixture::massSource(o,wc,false),0.,.001);
  }
 }else if(name=="comoving")comoving();
 else if(name=="enthalpy"){
  // Equal and opposite species molar diffusion carries sensible enthalpy
  // when their molar heat capacities differ, despite zero total molar flow.
  const Species Ni{{-1e-6,1e-6,0}},cp{{29,34,29}};
  const double liquid=2e-8,T=349.2,reference=343.14,shift=7.;
  const double coefficient=p011Mixture::heatCapacityFlow(sum(Ni),Ni[1],liquid);
  close(coefficient,dot(Ni,cp)+.018*4180*liquid,1e-5);
  require(p011Mixture::heatCapacityFlow(0,1e-6,0)>0,"Diffusive heat incorrectly discarded");
  close(coefficient*(T-(reference+shift)),coefficient*(T-reference)-shift*coefficient,1e-4);
  // Cellwise reference shift: divergence changes by -shift*sum(cp_i*R_i V),
  // including liquid. No extra phase sensible source may be added a second time.
  const double phase=3e-7,Cin=p011Mixture::heatCapacityFlow(4e-6,1e-6,1e-8);
  const double Cout=p011Mixture::heatCapacityFlow(4e-6-phase,1e-6-phase,1e-8+phase);
  close(Cout-Cin,phase*(.018*4180-34),1e-5);
  close((Cout-Cin)*((T-reference)-shift)-(Cout-Cin)*(T-reference),
        -shift*phase*(.018*4180-34),1e-4);
 }else if(name=="legacy"){
  for(double N:{-3e-6,0.,7e-6})for(double x:{.01,.3,.9}){
   close(p011Mixture::legacyAdvectiveMass(N,36.2,.91),N/36.2*.91,1e-7);
   close(p011Mixture::legacyHeatCapacityFlow(N,x,2e-8),N*(29+5*x)+2e-8*.018*4180,1e-4);
  }
 }else if(name=="invalid"){
  for(double mass:{0.,-1.,std::numeric_limits<double>::quiet_NaN()}){
   bool rejected=false;try{p011Mixture::meanMolarMass({{1,0,0}},{{mass,.018,.028}});}
   catch(const std::invalid_argument&){rejected=true;}require(rejected,"Invalid mixture mass accepted");
  }
  bool rejected=false;try{p011Mixture::decompose(0,{{.7,.3,0}},{{0,1e-6,0}},{{.002,.018,.028}});}
  catch(const std::invalid_argument&){rejected=true;}require(rejected,"Unclosed molar diffusion accepted");
 }else throw std::runtime_error("unknown scenario");
 std::cout<<name<<": passed\n";return 0;
 }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}}
