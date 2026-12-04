#pragma once
// Geometry-only least-squares reconstruction, shared by the production
// finite-volume operators. No OpenFOAM dependency: manufactured solutions can
// exercise this exact reconstruction with an independent mesh/linear solve.
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <vector>
#include <stdexcept>
#include <cmath>
#include <algorithm>

namespace p011NonOrth {
using Vector = Eigen::Vector3d;
using Matrix = Eigen::Matrix3d;
struct Row { int cell, other, face, kind; Vector coefficient; double sign, offset; };
class Stencil {
    std::vector<Matrix> moment_;
    std::vector<Row> rows_;
    std::vector<std::size_t> offset_;
    bool finalized_ = false;
    void add(int cell,int other,int face,int kind,const Vector& displacement,double sign,double offset=0.) {
        const double norm2=displacement.squaredNorm();
        if (!(norm2>0.) || !std::isfinite(norm2)) throw std::runtime_error("Invalid gradient displacement");
        const double weight=1./norm2;
        moment_[cell]+=weight*displacement*displacement.transpose();
        rows_.push_back({cell,other,face,kind,weight*displacement,sign,offset});
    }
public:
    explicit Stencil(int cells):moment_(cells,Matrix::Zero()) {}
    void addDifference(int cell,int other,const Vector& displacement,double offset=0.) { add(cell,other,-1,0,displacement,1.,offset); }
    void addFixed(int cell,int face,const Vector& displacement) { add(cell,-1,face,1,displacement,1.); }
    // faceNormalDerivative is expressed in the globally owner-oriented normal.
    void addNormal(int cell,int face,const Vector& outwardNormal,double sign) { add(cell,-1,face,2,outwardNormal,sign); }
    void finalize() {
        for (auto& matrix:moment_) {
            Eigen::SelfAdjointEigenSolver<Matrix> eig(matrix);
            if(eig.info()!=Eigen::Success)throw std::runtime_error("Gradient geometry factorization failed");
            const double largest=eig.eigenvalues().maxCoeff();
            Vector inverse=Vector::Zero();
            for(int i=0;i<3;++i)if(eig.eigenvalues()[i]>1e-12*largest)inverse[i]=1./eig.eigenvalues()[i];
            matrix=eig.eigenvectors()*inverse.asDiagonal()*eig.eigenvectors().transpose();
        }
        for(auto& row:rows_)row.coefficient=moment_[row.cell]*row.coefficient;
        std::stable_sort(rows_.begin(),rows_.end(),[](const Row& a,const Row& b){return a.cell<b.cell;});
        offset_.assign(moment_.size()+1,0);
        for(const auto& row:rows_)++offset_[row.cell+1];
        for(std::size_t i=1;i<offset_.size();++i)offset_[i]+=offset_[i-1];
        finalized_=true;
    }
    template<class Values,class Boundary,class Normal>
    std::vector<Vector> gradients(const Values& value,const Boundary& bc,const Normal& normal)const {
        if(!finalized_)throw std::runtime_error("Gradient stencil has not been finalized");
        std::vector<Vector> result(moment_.size(),Vector::Zero());
        for(const auto& row:rows_) {
            const double delta=row.kind==0?value[row.other]-value[row.cell]+row.offset:
                row.kind==1?bc[row.face]-value[row.cell]:row.sign*normal[row.face];
            result[row.cell]+=row.coefficient*delta;
        }
        return result;
    }
    // Exact derivative of projection dot reconstructedGradient[cell].
    // Boundary values and prescribed normal derivatives are held fixed.
    template<class Add>
    void projectedDerivative(int cell,const Vector& projection,Add add)const {
        if(!finalized_)throw std::runtime_error("Gradient stencil has not been finalized");
        for(std::size_t i=offset_[cell];i<offset_[cell+1];++i){const auto& row=rows_[i];
            const double coefficient=projection.dot(row.coefficient);
            if(coefficient==0.)continue;
            if(row.kind==0){add(row.other,coefficient);add(cell,-coefficient);}
            else if(row.kind==1)add(cell,-coefficient);
        }
    }
};
inline double correctedJump(double owner,double neighbour,const Vector& ownerGradient,
    const Vector& neighbourGradient,const Vector& ownerTangent,const Vector& neighbourTangent) {
    return owner-neighbour+ownerGradient.dot(ownerTangent)-neighbourGradient.dot(neighbourTangent);
}
}
