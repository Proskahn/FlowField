// Manufactured finite-volume solution on a skew, anisotropic hexahedral grid.
// Uses the production reconstruction, with an independent mesh and dense solve.
#include "NonOrth.H"
#include <Eigen/Dense>
#include <iostream>
#include <string>
#include <algorithm>

using namespace p011NonOrth;
struct Face { int o,n; Vector center,normal,to,tn; double area,dO,dN; };

void require(bool condition,const char* message) {
    if(!condition)throw std::runtime_error(message);
}

void manufactured(double shear,bool constant,bool exactJacobian=false) {
    const int nx=4,ny=5,nz=3,n=nx*ny*nz;
    Matrix map; map << 1.,shear,.15*shear, 0.,1.,.25*shear, 0.,0.,1.;
    Vector step(1./nx,.7/ny,.4/nz),gradient=constant?Vector::Zero():Vector(2.,-3.,4.);
    auto id=[&](int i,int j,int k){return (k*ny+j)*nx+i;};
    auto exact=[&](const Vector& x){return 1.2+gradient.dot(x);};
    std::vector<Vector> centers(n);
    for(int k=0;k<nz;k++)for(int j=0;j<ny;j++)for(int i=0;i<nx;i++)
        centers[id(i,j,k)]=map*Vector((i+.5)*step[0],(j+.5)*step[1],(k+.5)*step[2]);
    std::vector<Face> faces;
    for(int k=0;k<nz;k++)for(int j=0;j<ny;j++)for(int i=0;i<nx;i++) {
        int counts[3]={nx,ny,nz},owner=id(i,j,k);
        for(int axis=0;axis<3;axis++)for(int sign:{-1,1}) {
            int next[3]={i,j,k}; next[axis]+=sign;
            bool inside=next[axis]>=0&&next[axis]<counts[axis];
            int neighbour=inside?id(next[0],next[1],next[2]):-1;
            if(neighbour>=0&&neighbour<owner)continue;
            Vector sf=map.col((axis+1)%3).cross(map.col((axis+2)%3));
            sf*=sign*step[(axis+1)%3]*step[(axis+2)%3];
            Face f;f.o=owner;f.n=neighbour;f.area=sf.norm();f.normal=sf/f.area;
            f.center=centers[owner]+.5*sign*step[axis]*map.col(axis);
            Vector delta=f.center-centers[owner];f.dO=delta.dot(f.normal);f.to=delta-f.dO*f.normal;
            f.dN=0.;f.tn=Vector::Zero();
            if(neighbour>=0){delta=f.center-centers[neighbour];f.dN=-delta.dot(f.normal);f.tn=delta+f.dN*f.normal;}
            require(f.dO>0&&f.dN>=0,"nonpositive projected distance");faces.push_back(f);
        }
    }
    Stencil stencil(n);std::vector<double> bc(faces.size()),normal(faces.size(),0.);
    for(size_t i=0;i<faces.size();i++){
        const auto& f=faces[i];bc[i]=exact(f.center);
        if(f.n>=0){stencil.addDifference(f.o,f.n,centers[f.n]-centers[f.o]);stencil.addDifference(f.n,f.o,centers[f.o]-centers[f.n]);}
        else stencil.addFixed(f.o,i,f.center-centers[f.o]);
    }
    stencil.finalize();
    Eigen::MatrixXd matrix=Eigen::MatrixXd::Zero(n,n);Eigen::VectorXd rhs=Eigen::VectorXd::Zero(n);
    for(size_t i=0;i<faces.size();i++){
        const auto& f=faces[i];double c=f.area/(f.dO+f.dN);matrix(f.o,f.o)+=c;
        if(f.n>=0){matrix(f.n,f.n)+=c;matrix(f.o,f.n)-=c;matrix(f.n,f.o)-=c;}else rhs[f.o]+=c*bc[i];
    }
    auto corrections=[&](const Eigen::VectorXd& value){
        auto grads=stencil.gradients(value,bc,normal);Eigen::VectorXd divergence=Eigen::VectorXd::Zero(n);
        for(size_t i=0;i<faces.size();i++){const auto& f=faces[i];double correction=f.area/(f.dO+f.dN)*
            (grads[f.o].dot(f.to)-(f.n>=0?grads[f.n].dot(f.tn):0.));
            divergence[f.o]+=correction;if(f.n>=0)divergence[f.n]-=correction;}
        return divergence;
    };
    Eigen::VectorXd value=Eigen::VectorXd::Zero(n);
    if(exactJacobian){
        Eigen::MatrixXd jacobian=matrix;
        for(const auto& f:faces){double conductance=f.area/(f.dO+f.dN);
            auto add=[&](int cell,double coefficient){jacobian(f.o,cell)+=coefficient;if(f.n>=0)jacobian(f.n,cell)-=coefficient;};
            stencil.projectedDerivative(f.o,conductance*f.to,add);
            if(f.n>=0)stencil.projectedDerivative(f.n,-conductance*f.tn,add);
        }
        Eigen::VectorXd trial(n),direction(n);
        for(int c=0;c<n;c++){trial[c]=std::sin(.71*c)+.013*c;direction[c]=std::cos(.37*c);}
        const double epsilon=1e-5;
        Eigen::VectorXd fd=matrix*direction+(corrections(trial+epsilon*direction)-corrections(trial-epsilon*direction))/(2*epsilon);
        require((fd-jacobian*direction).lpNorm<Eigen::Infinity>()<1e-9,"corrected Jacobian does not match independent finite differences");
        value=jacobian.fullPivLu().solve(rhs-corrections(Eigen::VectorXd::Zero(n)));
    }else{
    auto lu=matrix.fullPivLu();
    for(int iter=0;iter<1000;iter++){
        const auto grads=stencil.gradients(value,bc,normal);Eigen::VectorXd corrected=rhs;
        for(size_t i=0;i<faces.size();i++){
            const auto& f=faces[i];double correction=f.area/(f.dO+f.dN)*
                (grads[f.o].dot(f.to)-(f.n>=0?grads[f.n].dot(f.tn):0.));
            corrected[f.o]-=correction;if(f.n>=0)corrected[f.n]+=correction;
        }
        Eigen::VectorXd next=lu.solve(corrected);
        double change=(next-value).lpNorm<Eigen::Infinity>();value=.8*next+.2*value;
        if(change<1e-13)break;
    }
    }
    double error=0.,fluxError=0.;const auto grads=stencil.gradients(value,bc,normal);
    Eigen::VectorXd divergence=Eigen::VectorXd::Zero(n);
    for(int c=0;c<n;c++){error=std::max(error,std::abs(value[c]-exact(centers[c])));require((grads[c]-gradient).norm()<1e-9,"affine gradient is not recovered");}
    for(size_t i=0;i<faces.size();i++){
        const auto& f=faces[i];double jump=correctedJump(value[f.o],f.n>=0?value[f.n]:bc[i],grads[f.o],f.n>=0?grads[f.n]:Vector::Zero(),f.to,f.tn);
        double flux=f.area/(f.dO+f.dN)*jump,expected=-f.area*gradient.dot(f.normal);
        fluxError=std::max(fluxError,std::abs(flux-expected));divergence[f.o]+=flux;if(f.n>=0)divergence[f.n]-=flux;
    }
    require(error<1e-10,"manufactured skew solution is inaccurate");
    require(fluxError<1e-10,"manufactured normal flux is inaccurate");
    require(divergence.lpNorm<Eigen::Infinity>()<1e-10,"manufactured local balance failed");
    std::cout<<"max solution error="<<error<<" max flux error="<<fluxError<<'\n';
}

// A mapping kink coincides with a material interface. The exact potential is
// continuous, has a discontinuous normal derivative, and carries equal normal
// flux on both sides. Raw-coordinate LS has a refinement-independent error.
void heterogeneous() {
    double legacyError=0.,correctedError=0.;
    for(int nz:{2,4,8,16}){
        const int nx=4,ny=3,n=nx*ny*nz;const double shear=.6;
        auto id=[&](int i,int j,int k){return (k*ny+j)*nx+i;};
        auto mapped=[&](const Vector& x){return Vector(x[0]+shear*std::max(x[2]-.5,0.),x[1],x[2]);};
        auto exact=[&](const Vector& x){return x[2]<=.5?x[2]-.5:(x[2]-.5)/10.;};
        Vector step(1./nx,1./ny,1./nz);std::vector<Vector> centers(n);std::vector<double> coefficient(n),value(n);
        for(int k=0;k<nz;k++)for(int j=0;j<ny;j++)for(int i=0;i<nx;i++){
            int c=id(i,j,k);centers[c]=mapped(Vector((i+.5)*step[0],(j+.5)*step[1],(k+.5)*step[2]));
            coefficient[c]=k<nz/2?1.:10.;value[c]=exact(centers[c]);}
        std::vector<Face> faces;
        for(int k=0;k<nz;k++)for(int j=0;j<ny;j++)for(int i=0;i<nx;i++){
            const int counts[3]={nx,ny,nz},owner=id(i,j,k);Matrix map=Matrix::Identity();if(k>=nz/2)map(0,2)=shear;
            for(int axis=0;axis<3;axis++)for(int sign:{-1,1}){
                int next[3]={i,j,k};next[axis]+=sign;bool inside=next[axis]>=0&&next[axis]<counts[axis];
                int neighbour=inside?id(next[0],next[1],next[2]):-1;if(neighbour>=0&&neighbour<owner)continue;
                Vector logical((i+.5)*step[0],(j+.5)*step[1],(k+.5)*step[2]);logical[axis]+=.5*sign*step[axis];
                Vector sf=map.col((axis+1)%3).cross(map.col((axis+2)%3))*sign*step[(axis+1)%3]*step[(axis+2)%3];
                Face f;f.o=owner;f.n=neighbour;f.center=mapped(logical);f.area=sf.norm();f.normal=sf/f.area;
                Vector delta=f.center-centers[owner];f.dO=delta.dot(f.normal);f.to=delta-f.dO*f.normal;f.dN=0;f.tn=Vector::Zero();
                if(neighbour>=0){delta=f.center-centers[neighbour];f.dN=-delta.dot(f.normal);f.tn=delta+f.dN*f.normal;}faces.push_back(f);
            }
        }
        for(bool legacy:{true,false}){
            Stencil stencil(n);std::vector<double> bc(faces.size()),normal(faces.size(),0.);
            for(size_t i=0;i<faces.size();i++){const auto& f=faces[i];bc[i]=exact(f.center);
                if(f.n>=0){Vector d=centers[f.n]-centers[f.o],od=d,nd=-d;
                    if(!legacy){od+=f.dN*(coefficient[f.o]/coefficient[f.n]-1)*f.normal;nd-=f.dO*(coefficient[f.n]/coefficient[f.o]-1)*f.normal;}
                    stencil.addDifference(f.o,f.n,od);stencil.addDifference(f.n,f.o,nd);
                }else stencil.addFixed(f.o,i,f.center-centers[f.o]);}
            stencil.finalize();auto grad=stencil.gradients(value,bc,normal);
            for(const auto& f:faces)if(f.n>=0&&coefficient[f.o]!=coefficient[f.n]){
                double conductance=f.area/(f.dO/coefficient[f.o]+f.dN/coefficient[f.n]);
                double flux=conductance*correctedJump(value[f.o],value[f.n],grad[f.o],grad[f.n],f.to,f.tn);
                double error=std::abs(flux/f.area+1.);if(legacy)legacyError=std::max(legacyError,error);else correctedError=std::max(correctedError,error);
            }
            if(!legacy)for(int c=0;c<n;c++)require((grad[c]-Vector(0.,0.,1./coefficient[c])).norm()<1e-11,"piecewise affine gradient was not recovered");
        }
    }
    require(legacyError>1e-3,"heterogeneous regression did not expose the old inconsistent gradient");
    require(correctedError<1e-11,"heterogeneous normal flux is not exact");
    std::cout<<"legacy interface error="<<legacyError<<" corrected error="<<correctedError<<'\n';
}

int main(int argc,char** argv) {
    try {
        std::string name=argc>1?argv[1]:"";
        if(name=="skew")manufactured(.8,false);
        else if(name=="constant")manufactured(.8,true);
        else if(name=="orthogonal")manufactured(0.,false);
        else if(name=="jacobian")manufactured(.8,false,true);
        else if(name=="heterogeneous")heterogeneous();
        else throw std::runtime_error("Unknown test scenario");
        std::cout<<name<<": passed\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
