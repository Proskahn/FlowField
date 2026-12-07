// Exercise the production Newton helper without an OpenFOAM installation.
#include "ChargeNewton.H"
#include <Eigen/Dense>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using Vec = Eigen::VectorXd;
using Matrix = Eigen::SparseMatrix<double>;
using Triplet = Eigen::Triplet<double>;

static void require(bool condition, const std::string& message)
{
    if (!condition) throw std::runtime_error(message);
}

template<class Action>
static void mustReject(Action action)
{
    bool rejected = false;
    try { action(); }
    catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "An invalid Newton state was accepted");
}

static Vec linearSolve(const Matrix& matrix, const Vec& rhs)
{
    return Eigen::MatrixXd(matrix).fullPivLu().solve(rhs);
}

static void cancellation(bool acceptable)
{
    Vec x = Vec::Zero(1);
    const double offset = 1.0029965198152e-5;
    auto assemble = [offset](const Vec& value, Vec& residual,
                             std::vector<Triplet>* jacobian)
    {
        // At 1e12 the ULP is about 1.22e-4. Every Newton/backtracking
        // correction here is smaller than half an ULP, so this residual
        // cannot improve in double precision, despite a nonzero correction.
        volatile double shifted = 1e12 + value[0];
        residual = Vec::Constant(1, (shifted - 1e12) - offset);
        if (jacobian) jacobian->emplace_back(0, 0, 1.);
    };
    if (!acceptable)
    {
        mustReject([&] { p011Charge::solve(x, 1., assemble, linearSolve); });
        return;
    }
    auto result = p011Charge::solve(x, 1e5, assemble, linearSolve);
    require(result.stagnated, "Cancellation plateau was not identified");
    require(x[0] == 0., "An unaccepted line-search trial replaced the iterate");
    require(result.residual > 1e-10 && result.residual < 1e-7,
            "Manufactured residual does not exercise the stopping gap");
    require(std::abs(result.residual - offset/1e5) < 1e-24,
            "Returned residual is not the residual at the retained iterate");
}

static void exactAcceptanceBoundary()
{
    Vec x = Vec::Zero(1);
    auto assemble = [](const Vec&, Vec& residual, std::vector<Triplet>* jacobian)
    {
        residual = Vec::Constant(1, 1e-7);
        if (jacobian) jacobian->emplace_back(0, 0, 1.);
    };
    mustReject([&] { p011Charge::solve(x, 1., assemble, linearSolve); });
}

static void nonlinearConvergence()
{
    Vec x(2); x << .5, .5;
    int assembled = 0;
    auto assemble = [&assembled](const Vec& value, Vec& residual,
                                 std::vector<Triplet>* jacobian)
    {
        ++assembled;
        residual.resize(2);
        residual << value[0]*value[0]-2., std::exp(value[1])-3.;
        if (jacobian)
        {
            jacobian->emplace_back(0, 0, 2.*value[0]);
            jacobian->emplace_back(1, 1, std::exp(value[1]));
        }
    };
    auto result = p011Charge::solve(x, 1., assemble, linearSolve);
    require(!result.stagnated, "A well-conditioned solve was labelled stagnant");
    require(result.residual < 1e-10, "Preferred accuracy was not reached");
    require(std::abs(x[0]-std::sqrt(2.)) < 1e-10, "Wrong quadratic root");
    require(std::abs(x[1]-std::log(3.)) < 1e-10, "Wrong exponential root");
    require(assembled > 2, "Test did not exercise iterative convergence");
    Vec residual;
    assemble(x, residual, nullptr);
    require(std::abs(result.residual-residual.lpNorm<1>()) < 1e-24,
            "Final residual was not recomputed at the returned state");
}

static void nonfiniteState(const std::string& where)
{
    const double invalid[] = {std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity()};
    for (double bad : invalid)
    {
        Vec x = Vec::Zero(1);
        if (where == "iterate") x[0] = bad;
        auto assemble = [where, bad](const Vec& value, Vec& residual,
                                     std::vector<Triplet>* jacobian)
        {
            residual = Vec::Constant(1, value[0]-.01);
            if (where == "residual" || (where == "trial" && value[0] != 0.))
                residual[0] = bad;
            if (jacobian) jacobian->emplace_back(0, 0, 1.);
        };
        auto linear = [where, bad](const Matrix& matrix, const Vec& rhs) -> Vec
        {
            if (where == "correction") return Vec::Constant(rhs.size(), bad);
            return linearSolve(matrix, rhs);
        };
        mustReject([&] { p011Charge::solve(x, 1., assemble, linear); });
    }
}

static void invalidScale()
{
    for (double scale : {0., -1., std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity()})
    {
        Vec x = Vec::Zero(1);
        auto assemble = [](const Vec&, Vec& residual, std::vector<Triplet>* jacobian)
        {
            residual = Vec::Zero(1);
            if (jacobian) jacobian->emplace_back(0, 0, 1.);
        };
        mustReject([&] { p011Charge::solve(x, scale, assemble, linearSolve); });
    }
}

static void butlerVolmer()
{
    const double pref = 1.05e10, beta = 16.9;
    const double tiny = p011Charge::rate(pref, 1e-20);
    require(tiny > 0. && std::abs(tiny/2.1e-10-1.) < 1e-14,
            "Small Butler-Volmer current was lost to cancellation");
    require(p011Charge::rate(pref, 0.) == 0., "Equilibrium rate is nonzero");
    for (double arg : {-40., -1., -1e-6, -1e-20, 0., 1e-20, 1e-6, 1., 40.})
    {
        const long double a = arg, p = pref;
        const double reference = static_cast<double>(p*(std::expm1(a)-std::expm1(-a)));
        const double rate = p011Charge::rate(pref, arg);
        const double slope = p011Charge::slope(pref, beta, arg);
        const double referenceSlope = static_cast<double>(p*beta*(std::exp(a)+std::exp(-a)));
        require(std::abs(rate-reference) <= 2e-14*std::max(std::abs(reference), 1e-300),
                "Butler-Volmer current disagrees with independent expm1 evaluation");
        require(rate == -p011Charge::rate(pref, -arg), "Rate lost odd symmetry");
        require(slope > 0. && std::abs(slope/referenceSlope-1.) < 2e-14,
                "Butler-Volmer derivative is inconsistent");
    }
}

static void asymmetricButlerVolmer()
{
    const double pref = 12.64372567338, fOverRT = 33.81861083338;
    const double betaOx = .3*fOverRT, betaRed = 1.*fOverRT;
    const auto equilibrium = p011Charge::kinetics(pref, betaOx, betaRed, 0.);
    require(equilibrium.rate == 0., "Asymmetric kinetics moved equilibrium");
    require(std::abs(equilibrium.slope/(pref*(betaOx+betaRed))-1.) < 1e-14,
            "Equilibrium differential conductance does not include both branches");
    for (double eta : {-1e-20, 1e-20})
    {
        const auto value = p011Charge::kinetics(pref, betaOx, betaRed, eta);
        require(std::abs(value.rate/(pref*(betaOx+betaRed)*eta)-1.) < 1e-14,
                "Asymmetric near-equilibrium current was lost to cancellation");
    }
    double previous = -std::numeric_limits<double>::infinity();
    for (double eta : {-.9, -.2, -1e-8, -1e-20, 0., 1e-20, 1e-8, .2, .9})
    {
        const auto value = p011Charge::kinetics(pref, betaOx, betaRed, eta);
        const long double e = eta, p = pref, ox = betaOx, red = betaRed;
        const double reference = static_cast<double>(p*(std::expm1(ox*e)-std::expm1(-red*e)));
        const double derivative = static_cast<double>(p*(ox*std::exp(ox*e)+red*std::exp(-red*e)));
        require(value.rate > previous, "Asymmetric rate is not strictly increasing");
        require(eta == 0. || value.rate*eta > 0., "Reaction direction disagrees with overpotential");
        require(std::abs(value.rate-reference) <= 5e-14*std::max(std::abs(reference), 1e-300),
                "Asymmetric current disagrees with independent long-double evaluation");
        require(value.slope > 0. && std::abs(value.slope/derivative-1.) < 5e-14,
                "Asymmetric derivative has the wrong branch coefficient");
        previous = value.rate;
    }
    for (double eta : {-.5, -.05, -1e-5, 0., .03, .5})
    {
        const double h = 1e-6;
        const double difference = (p011Charge::kinetics(pref, betaOx, betaRed, eta+h).rate
                                 -p011Charge::kinetics(pref, betaOx, betaRed, eta-h).rate)/(2*h);
        const double derivative = p011Charge::kinetics(pref, betaOx, betaRed, eta).slope;
        require(std::abs(difference/derivative-1.) < 5e-8,
                "Asymmetric Newton Jacobian disagrees with finite differences");
    }
    const auto reduction = p011Charge::kinetics(pref, .5*fOverRT, 1.*fOverRT, -.4);
    const auto oxidation = p011Charge::kinetics(pref, .5*fOverRT, 1.*fOverRT, .4);
    require(std::abs(reduction.rate) > 100*oxidation.rate,
            "Effective coefficient one was ignored or the branches were made symmetric");
}

static void symmetricLegacyKinetics()
{
    const double pref = 1.05e10, beta = 16.9;
    for (double arg : {-40., -1., -1e-6, -1e-20, 0., 1e-20, 1e-6, 1., 40.})
    {
        const auto value = p011Charge::kinetics(pref, beta, beta, arg/beta);
        const double oldRate = p011Charge::rate(pref, arg);
        const double oldSlope = p011Charge::slope(pref, beta, arg);
        require(std::abs(value.rate-oldRate) <= 2e-13*std::max(std::abs(oldRate), 1e-300),
                "Equal branch coefficients changed the legacy physical rate");
        require(std::abs(value.slope/oldSlope-1.) < 2e-13,
                "Equal branch coefficients changed the legacy physical derivative");
    }
}

static void clippedKineticDerivative()
{
    const double pref = 3.;
    // At a clipped dominant branch, the derivative must retain only the
    // unclipped branch. These are deliberately unphysical Newton trial states.
    for (const auto& value : {p011Charge::kinetics(pref, 100., 10., .6),
                              p011Charge::kinetics(pref, 10., 100., -.6)})
    {
        require(std::isfinite(value.rate), "Exponent cap failed to bound a Newton trial");
        require(std::abs(value.slope/(pref*10.*std::exp(-6.))-1.) < 1e-14,
                "A clipped branch incorrectly contributes to the Newton Jacobian");
    }
    for (double eta : {-.6, .6})
    {
        const auto value = p011Charge::kinetics(pref, 100., 100., eta);
        require(std::isfinite(value.rate) && value.slope == 0.,
                "Fully clipped trial is not finite and locally constant");
        require(value.rate == p011Charge::kinetics(pref, 100., 100., eta+1e-6).rate,
                "Fully clipped current unexpectedly changes with overpotential");
    }
}

static void asymmetricNewtonConvergence()
{
    for (double solution : {-.3, .3})
    {
        const double pref = 37., betaOx = 11., betaRed = 29.;
        const double targetRate = pref*(std::exp(betaOx*solution)-std::exp(-betaRed*solution));
        Vec x = Vec::Zero(1);
        auto assemble = [=](const Vec& value, Vec& residual, std::vector<Triplet>* jacobian)
        {
            const auto kinetic = p011Charge::kinetics(pref, betaOx, betaRed, value[0]);
            residual = Vec::Constant(1, kinetic.rate-targetRate);
            if (jacobian) jacobian->emplace_back(0, 0, kinetic.slope);
        };
        const auto result = p011Charge::solve(x, std::max(std::abs(targetRate), 1.), assemble, linearSolve);
        require(result.residual < p011Charge::target && !result.stagnated,
                "Asymmetric charge kinetics failed the existing Newton accuracy target");
        require(std::abs(x[0]-solution) < 1e-10,
                "Asymmetric Newton solve found the wrong overpotential");
    }
}

int main(int argc, char** argv)
{
    try
    {
        require(argc == 2, "Expected a scenario name");
        const std::string scenario = argv[1];
        if (scenario == "cancellation") cancellation(true);
        else if (scenario == "unacceptable") cancellation(false);
        else if (scenario == "boundary") exactAcceptanceBoundary();
        else if (scenario == "nonlinear") nonlinearConvergence();
        else if (scenario == "scale") invalidScale();
        else if (scenario == "bv") butlerVolmer();
        else if (scenario == "bv-asymmetric") asymmetricButlerVolmer();
        else if (scenario == "bv-legacy") symmetricLegacyKinetics();
        else if (scenario == "bv-clipped") clippedKineticDerivative();
        else if (scenario == "bv-newton") asymmetricNewtonConvergence();
        else if (scenario == "iterate" || scenario == "residual" ||
                 scenario == "correction" || scenario == "trial") nonfiniteState(scenario);
        else throw std::runtime_error("Unknown scenario: " + scenario);
        std::cout << scenario << ": passed\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
