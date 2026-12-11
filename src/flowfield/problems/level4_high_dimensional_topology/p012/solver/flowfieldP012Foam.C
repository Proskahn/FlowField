/* Liu et al., Applied Thermal Engineering 251 (2024) 123633.
 * Dimensional 2D NS-Brinkman and gamma-weighted thermal advection.
 * Conservative div(k grad T) is an explicitly declared reconstruction of
 * the printed k*laplacian(T). p is kinematic, brinkman is alpha/rho.
 * Integrals and volume flow are reported per metre of out-of-plane depth.
 */
#include "fvCFD.H"
#include "constrainHbyA.H"
#include "adjustPhi.H"
#include "constrainPressure.H"
#include <fstream>
#include <iomanip>
#include <cmath>
using namespace Foam;

int main(int argc,char* argv[])
{
    #include "setRootCase.H"
    #include "createTime.H"
    #include "createMesh.H"
    if(Pstream::parRun()) FatalErrorInFunction << "P012 is serial; parallelize independent designs" << exit(FatalError);
    IOdictionary props(IOobject("topologyProperties",runTime.constant(),mesh,IOobject::MUST_READ,IOobject::NO_WRITE));
    volVectorField U(IOobject("U",runTime.timeName(),mesh,IOobject::MUST_READ,IOobject::AUTO_WRITE),mesh);
    volScalarField p(IOobject("p",runTime.timeName(),mesh,IOobject::MUST_READ,IOobject::AUTO_WRITE),mesh);
    volScalarField T(IOobject("T",runTime.timeName(),mesh,IOobject::MUST_READ,IOobject::AUTO_WRITE),mesh);
    volScalarField gamma(IOobject("gamma",runTime.timeName(),mesh,IOobject::MUST_READ,IOobject::AUTO_WRITE),mesh);
    volScalarField alpha(IOobject("brinkman",runTime.timeName(),mesh,IOobject::MUST_READ,IOobject::AUTO_WRITE),mesh);
    volScalarField conductivity(IOobject("conductivity",runTime.timeName(),mesh,IOobject::MUST_READ,IOobject::AUTO_WRITE),mesh);
    volScalarField designMask(IOobject("designMask",runTime.timeName(),mesh,IOobject::MUST_READ,IOobject::AUTO_WRITE),mesh);
    surfaceScalarField phi(IOobject("phi",runTime.timeName(),mesh,IOobject::NO_READ,IOobject::AUTO_WRITE),fvc::flux(U));
    const scalar rho=props.get<scalar>("density"),cp=props.get<scalar>("specificHeat");
    const scalar mu=props.get<scalar>("dynamicViscosity"),theta=props.get<scalar>("heatCoefficient");
    const scalar Tin=props.get<scalar>("inletTemperature"),TQ=props.get<scalar>("sourceTemperature");
    const scalar depth=props.get<scalar>("depth"),speed=props.get<scalar>("inletSpeed");
    const scalar tol=props.get<scalar>("outerTolerance"),btol=props.get<scalar>("balanceTolerance");
    const dimensionedScalar nu("nu",dimViscosity,mu/rho);
    const dimensionedScalar rhoCp("rhoCp",dimensionSet(1,-1,-2,-1,0,0,0),rho*cp);
    const dimensionedScalar sourceT("sourceTemperature",dimTemperature,TQ);
    volScalarField kappa("thermalDiffusivity",conductivity/rhoCp);
    volScalarField source(dimensionedScalar("h",dimless/dimTime,theta/(rho*cp))*designMask*(1-gamma));
    const label inlet=mesh.boundaryMesh().findPatchID("inlet"),outlet=mesh.boundaryMesh().findPatchID("outlet");
    if(inlet<0 || outlet<0 || mesh.boundary()[inlet].size()==0 || mesh.boundary()[outlet].size()==0)
        FatalErrorInFunction << "P012 requires nonempty inlet and outlet patches" << exit(FatalError);
    const vectorField expectedInlet(-speed*mesh.boundary()[inlet].nf());
    if(gMax(mag(U.boundaryField()[inlet]-expectedInlet))>1e-10*speed)
        FatalErrorInFunction << "Inlet velocity differs from prescribed inward normal speed" << exit(FatalError);
    const scalar inletArea=gSum(mesh.magSf().boundaryField()[inlet]);
    const scalar outletArea=gSum(mesh.magSf().boundaryField()[outlet]);
    const scalar imposedFlow=speed*inletArea/depth;
    fileName folder=runTime.path()/"postProcessing"/"p012";mkDir(folder);
    std::ofstream history((folder/"history.csv").c_str());
    history<<"iteration,heat_transfer,dissipation,pumping_power,inlet_flow,outlet_flow,pressure_drop,volume_error,local_continuity,momentum_residual,energy_balance,field_change,min_T,max_T,volume_fraction\n"<<std::setprecision(16);
    label stable=0;bool converged=false;
    const scalarField& V=mesh.V();
    const scalar designVolume=gSum(designMask.primitiveField()*V);
    while(runTime.loop())
    {
        const label iteration=runTime.timeIndex();
        const vectorField oldU(U.primitiveField());
        const scalarField oldT(T.primitiveField()),oldP(p.primitiveField());
        p.storePrevIter();
        fvVectorMatrix UEqn(fvm::div(phi,U)-fvm::laplacian(nu,U)+fvm::Sp(alpha,U));
        UEqn.relax();solve(UEqn == -fvc::grad(p));
        volScalarField rAU(1/UEqn.A());
        volVectorField HbyA(constrainHbyA(rAU*UEqn.H(),U,p));
        surfaceScalarField phiHbyA(fvc::flux(HbyA));
        adjustPhi(phiHbyA,U,p);
        constrainPressure(p,U,phiHbyA,rAU);
        fvScalarMatrix pEqn(fvm::laplacian(rAU,p)==fvc::div(phiHbyA));
        pEqn.solve();phi=phiHbyA-pEqn.flux();
        p.relax();U=HbyA-rAU*fvc::grad(p);U.correctBoundaryConditions();
        // gamma stays outside advection; variable conductivity uses a
        // conservative face-flux discretization rather than k*laplacian(T).
        fvScalarMatrix TEqn(gamma*fvm::div(phi,T)-fvm::laplacian(kappa,T)
            +fvm::Sp(source,T)==source*sourceT);
        TEqn.solve();T.correctBoundaryConditions();
        const scalar qin=-gSum(phi.boundaryField()[inlet])/depth;
        const scalar qout=gSum(phi.boundaryField()[outlet])/depth;
        const scalar pin=gSum(p.boundaryField()[inlet]*mesh.magSf().boundaryField()[inlet])/inletArea;
        const scalar pout=gSum(p.boundaryField()[outlet]*mesh.magSf().boundaryField()[outlet])/outletArea;
        const scalar dp=rho*(pin-pout);
        const scalar power=rho*(-gSum(p.boundaryField()[inlet]*phi.boundaryField()[inlet])
            -gSum(p.boundaryField()[outlet]*phi.boundaryField()[outlet]))/depth;
        const scalar volumeErr=max(mag(qin-qout),mag(qin-imposedFlow))/max(imposedFlow,VSMALL);
        const scalar localErr=gSum(mag(fvc::div(phi)().primitiveField())*V)/(depth*max(imposedFlow,VSMALL));
        const scalar heat=gSum(theta*designMask.primitiveField()*(1-gamma.primitiveField())*(TQ-T.primitiveField())*V)/depth;
        volTensorField gradU(fvc::grad(U));
        volScalarField diss("dissipationDensity",nu*(gradU && (gradU+gradU.T()))+alpha*magSqr(U));
        const scalar dissip=rho*gSum(designMask.primitiveField()*diss.primitiveField()*V)/depth;
        // Reassemble the physical equations after correction and relaxation.
        fvVectorMatrix checkU(fvm::div(phi,U)-fvm::laplacian(nu,U)+fvm::Sp(alpha,U)==-fvc::grad(p));
        const scalar momScale=gSum((mag(fvc::grad(p)().primitiveField())+alpha.primitiveField()*mag(U.primitiveField()))*V);
        const scalar momErr=gSum(mag(checkU.residual()()))/max(momScale,VSMALL);
        fvScalarMatrix checkT(gamma*fvm::div(phi,T)-fvm::laplacian(kappa,T)
            +fvm::Sp(source,T)==source*sourceT);
        const scalar energyErr=gSum(mag(checkT.residual()()))/max(mag(heat)*depth/(rho*cp),VSMALL);
        const scalar change=max(max(gMax(mag(U.primitiveField()-oldU))/max(gMax(mag(U.primitiveField())),VSMALL),
            gMax(mag(p.primitiveField()-oldP))/max(gMax(mag(p.primitiveField())),VSMALL)),
            gMax(mag(T.primitiveField()-oldT))/(TQ-Tin));
        const scalar low=gMin(T.primitiveField()),high=gMax(T.primitiveField());
        const scalar fraction=gSum(designMask.primitiveField()*gamma.primitiveField()*V)/designVolume;
        if(!std::isfinite(heat+dissip+power+change+momErr+energyErr+localErr+volumeErr) || low<Tin-1e-6 || high>TQ+1e-6)
            FatalErrorInFunction << "Nonfinite or unbounded P012 state" << exit(FatalError);
        history<<iteration<<','<<heat<<','<<dissip<<','<<power<<','<<qin<<','<<qout<<','<<dp<<','
            <<volumeErr<<','<<localErr<<','<<momErr<<','<<energyErr<<','<<change<<','<<low<<','<<high<<','<<fraction<<'\n';
        history.flush();
        if(iteration==1 || iteration%props.get<label>("diagnosticInterval")==0)
            Info<<"Iteration = "<<iteration<<nl<<"P012: heat="<<heat<<"; dissipation="<<dissip<<"; change="<<change
                <<"; continuity="<<localErr<<"; momentum="<<momErr<<"; energy="<<energyErr<<endl;
        const bool ok=iteration>=30 && change<tol && qin>0 && qout>0 && heat>0 && dissip>0 && power>0 && dp>0
            && max(max(localErr,volumeErr),max(momErr,energyErr))<btol;
        stable=ok ? stable+1 : 0;
        runTime.write();
        if(stable>=5){converged=true;runTime.writeNow();break;}
    }
    runTime.writeNow();
    std::ofstream status((folder/"status.json").c_str());
    status<<"{\"converged\":"<<(converged?"true":"false")<<",\"iteration\":"<<runTime.timeIndex()
        <<",\"cells\":"<<mesh.nCells()<<",\"processes\":1}\n";
    if(runTime.timeIndex()!=1 && runTime.timeIndex()%props.get<label>("diagnosticInterval")!=0)
        Info<<"Iteration = "<<runTime.timeIndex()<<nl;
    Info<<(converged ? "CONVERGED: P012 flow and heat qualified." : "ITERATION LIMIT: P012 is not qualified.")<<nl<<"End"<<endl;
    return converged ? 0 : 2;
}
