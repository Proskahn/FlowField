#include "LiquidFlux.H"
#include <iostream>
#include <stdexcept>
#include <string>
#include <cmath>
#include <algorithm>

void require(bool value,const char* message){if(!value)throw std::runtime_error(message);}
void near(double a,double b,double tolerance=1e-12){require(std::abs(a-b)<=tolerance*std::max({1.,std::abs(a),std::abs(b)}),"unexpected numerical value");}
int main(int argc,char**argv){try{
 require(argc==2,"provide scenario");std::string name=argv[1];
 if(name=="dry"){
  double dry=0.,wet=.02,k=3.;
  // Raw skew reconstruction tries to drain a zero-inventory cell. Opposing
  // geometric face offsets force the positivity limiter to zero its slope.
  double alpha=std::min(p011Liquid::boundFactor(dry,.01),p011Liquid::boundFactor(dry,-.01));
  near(alpha,0.);double ao=p011Liquid::dispersionCoefficient(k,dry,alpha*.01);
  double an=p011Liquid::dispersionCoefficient(k,wet,-.005);
  require(ao>=0&&an>=0,"negative face coefficient");
  // Solve the two-cell conservative implicit step, including new water in
  // the wet cell. Both cells advance, with no globally vanishing step size.
  double storage=.7,r0=storage*dry,r1=storage*wet+.01;
  double det=(storage+ao)*(storage+an)-ao*an;
  double so=((storage+an)*r0+an*r1)/det;
  double sn=(ao*r0+(storage+ao)*r1)/det;
  require(so>0&&sn>0,"dry-cell stall or negative inventory");
  double flux=ao*so-an*sn;
  near(storage*so+flux,r0);near(storage*sn-flux,r1);
  near(storage*(so+sn),r0+r1);
  near(p011Liquid::darcyCoefficient(5.,0.,1000.),0.);
 }else if(name=="affine"){
  // For a smooth positive field the limiter is inactive and implicit face
  // coefficients recover the full corrected affine face flux exactly.
  double so=.23,sn=.26,jo=.015,jn=-.005,k=2.4;
  near(p011Liquid::boundFactor(so,jo),1.);near(p011Liquid::boundFactor(sn,jn),1.);
  double q=p011Liquid::dispersionCoefficient(k,so,jo)*so-p011Liquid::dispersionCoefficient(k,sn,jn)*sn;
  near(q,k*(so-sn+jo-jn));
  near(p011Liquid::dispersionCoefficient(k,so,0.),k);
 }else if(name=="bounds"){
  for(double s:{0.,1e-200,1e-14,.01,.5,.979999})for(double change:{-2.,-.01,0.,.01,2.}){
   double factor=p011Liquid::boundFactor(s,change),face=s+factor*change;
   require(factor>=0&&factor<=1,"invalid limiter");require(face>=-1e-16&&face<=.98+1e-16,"unbounded face value");
   double coeff=p011Liquid::dispersionCoefficient(1.,s,factor*change);
   require(std::isfinite(coeff)&&coeff>=0,"nonfinite coefficient");
  }
  // No arbitrary concentration floor: proportional fields at tiny positive
  // saturation retain exactly the same dimensionless reconstruction.
  near(p011Liquid::dispersionCoefficient(2.,1e-200,-.5e-200),1.);
 }else if(name=="darcy"){
  for(double s:{0.,1e-12,.001,.02,.5})for(double drive:{-1e4,-1.,0.,1.,1e4}){
   double coefficient=p011Liquid::darcyCoefficient(7.,s,drive);
   require(coefficient>=0,"Darcy coefficient must be nonnegative");
   double flux=(drive<0?-1.:1.)*coefficient*s;
   near(flux,7.*std::pow(s,3)*drive);
  }
  for(double so:{0.,.001,.03})for(double sn:{0.,.002,.04})for(double drive:{-100.,0.,100.}){
   auto k=p011Liquid::darcyCoefficients(7.,so,sn,drive,1200.,300.);
   require(k.owner>=0&&k.neighbour>=0,"negative coupled Darcy coefficient");
   near(k.owner*so-k.neighbour*sn,7.*std::pow(drive>=0?so:sn,3)*drive);
  }
 }else if(name=="stiff"){
  // A closed pair with nonlinear capillary pressure and very small pseudo
  // storage exposes the two-cycle of pure donor Picard transport. The
  // receiving derivative must converge without a reduced global step.
  auto pressure=[](double s){return 1e4*(1.417*s-2.120*s*s+1.263*s*s*s);};
  auto slope=[](double s){return 1e4*(1.417-4.240*s+3.789*s*s);};
  auto iterate=[&](bool coupled){double so=.02,sn=0.,largestLastChange=0.;
   const double scale=1e8,storage=.1,relaxation=.3;
   for(int iteration=0;iteration<160;iteration++){
    double drive=pressure(so)-pressure(sn),a=0.,b=0.;
    if(coupled){auto k=p011Liquid::darcyCoefficients(scale,so,sn,drive,slope(so),slope(sn));a=k.owner;b=k.neighbour;}
    else if(drive>=0)a=p011Liquid::darcyCoefficient(scale,so,drive);
    else b=p011Liquid::darcyCoefficient(scale,sn,drive);
    // Analytically reduced two-cell solve avoids determinant cancellation
    // at extreme stiffness while retaining the exact conservative system.
    double total=so+sn;
    double nextO=(storage*so+b*total)/(storage+a+b),nextN=total-nextO;
    double newO=so+relaxation*(nextO-so),newN=sn+relaxation*(nextN-sn);
    require(newO>=0&&newN>=0,"stiff pair lost positivity");near(newO+newN,.02,1e-14);
    if(iteration>=150)largestLastChange=std::max(largestLastChange,std::abs(newO-so));
    so=newO;sn=newN;
   }
   if(coupled){near(so,.01,1e-12);near(sn,.01,1e-12);require(largestLastChange<1e-12,"capillary pair did not converge");}
   return largestLastChange;
  };
  require(iterate(false)>1e-3,"fixture did not reproduce the donor-Picard cycle");
  iterate(true);
 }else throw std::runtime_error("unknown scenario");
 std::cout<<name<<": passed\n";return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
