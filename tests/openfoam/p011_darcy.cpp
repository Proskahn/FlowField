#include "Darcy.H"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
void relative(double got,double expected,double tolerance=2e-11){
 require(std::isfinite(got)&&std::abs(got/expected-1)<tolerance,"Darcy analytic comparison failed");
}

struct Slab {double length,permeability,porosity,saturation;};
// Independent cell-centred 1D pressure solve. Production contributes only its
// constitutive mobility; the analytic reference below is the series-resistance
// law for measured K and never calls that production helper.
double solve(const std::vector<Slab>& slabs,double viscosity,bool liquid,bool legacy)
{
 const int perSlab=7,n=perSlab*slabs.size();const double area=2e-6,pin=17.,pout=2.;
 std::vector<double> dx(n),mobility(n),lower(n),diag(n),upper(n),rhs(n),pressure(n),face(n+1);
 for(int i=0;i<n;++i){const auto& s=slabs[i/perSlab];dx[i]=s.length/perSlab;
  double relativePermeability=std::pow(liquid?s.saturation:1-s.saturation,3);
  mobility[i]=p011Darcy::baseMobility(s.permeability,viscosity,s.porosity,legacy)*relativePermeability;}
 face[0]=2*area*mobility[0]/dx[0];face[n]=2*area*mobility[n-1]/dx[n-1];
 for(int i=1;i<n;++i)face[i]=area/(dx[i-1]/(2*mobility[i-1])+dx[i]/(2*mobility[i]));
 for(int i=0;i<n;++i){diag[i]=face[i]+face[i+1];if(i)lower[i]=-face[i];if(i+1<n)upper[i]=-face[i+1];}
 rhs[0]=face[0]*pin;rhs[n-1]=face[n]*pout;
 for(int i=1;i<n;++i){double factor=lower[i]/diag[i-1];diag[i]-=factor*upper[i-1];rhs[i]-=factor*rhs[i-1];}
 pressure[n-1]=rhs[n-1]/diag[n-1];for(int i=n-2;i>=0;--i)pressure[i]=(rhs[i]-upper[i]*pressure[i+1])/diag[i];
 double inlet=face[0]*(pin-pressure[0]),outlet=face[n]*(pressure[n-1]-pout);relative(inlet,outlet);
 for(int i=1;i<n;++i)relative(face[i]*(pressure[i-1]-pressure[i]),inlet);
 return inlet;
}
double analytic(const std::vector<Slab>& slabs,double viscosity,bool liquid)
{
 double resistance=0;for(const auto& s:slabs)
  resistance+=s.length*viscosity/(s.permeability*std::pow(liquid?s.saturation:1-s.saturation,3));
 return 2e-6*(17.-2.)/resistance;
}
int main(int argc,char**argv){try{
 require(argc==2,"provide scenario");std::string name=argv[1];
 if(name=="gas"||name=="liquid"){
  bool liquid=name=="liquid";double mu=liquid?4.04e-4:2e-5;
  for(double eps:{.2,.4,.7,1.})for(double saturation:{.05,.2,.6}){
   std::vector<Slab> layers{{.01,1.76e-11,eps,saturation}};
   relative(solve(layers,mu,liquid,false),analytic(layers,mu,liquid));
  }
 }else if(name=="layered"){
  // Different porosities at fixed material K must not alter throughflow.
  std::vector<Slab> layers{{.003,1e-11,.2,.2},{.005,4e-12,.4,.1},{.002,7e-11,.7,.3}};
  for(bool liquid:{false,true}){
   double mu=liquid?4.04e-4:2e-5;
   relative(solve(layers,mu,liquid,false),analytic(layers,mu,liquid));
   double previous=solve(layers,mu,liquid,false);
   for(auto& s:layers)s.porosity=.65;
   relative(solve(layers,mu,liquid,false),previous);
  }
 }else if(name=="legacy"){
  for(bool liquid:{false,true}){
   double mu=liquid?4.04e-4:2e-5;
   std::vector<Slab> layers{{.01,1.76e-11,.4,.2}};
   double correct=analytic(layers,mu,liquid),old=solve(layers,mu,liquid,true);
   relative(old/correct,6.25);require(std::abs(old/correct-1)>5.,"negative control must expose the old convention");
  }
 }else if(name=="invalid"){
  for(double eps:{0.,-1.,1.1}){bool rejected=false;try{p011Darcy::baseMobility(1e-11,2e-5,eps,false);}catch(const std::invalid_argument&){rejected=true;}require(rejected,"invalid porosity accepted");}
 }else throw std::runtime_error("unknown scenario");
 std::cout<<name<<": passed\n";return 0;
 }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}}
