#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

// OpenFOAM-independent face identities. Species order is reactant, water,
// inert; the anode has no inert species. All species flows below are molar.
namespace p011Mixture {
using Species = std::array<double,3>;
constexpr double hydrogenMass=.002, oxygenMass=.032, waterMass=.018, nitrogenMass=.028;
constexpr double dryMolarCp=29., vaporMolarCp=34., liquidSpecificCp=4180.;

inline Species molarMasses(bool anode)
{
 return {{anode?hydrogenMass:oxygenMass,waterMass,nitrogenMass}};
}
inline Species moleFractions(double reactant,double water,bool anode)
{
 // Preserve the binary anode closure, including when its independently
 // stored reactant field has not yet been refreshed in a segregated update.
 return {{anode?1-water:reactant,water,anode?0.:1-reactant-water}};
}
inline double weighted(const Species& values,const Species& weights)
{
 return values[0]*weights[0]+values[1]*weights[1]+values[2]*weights[2];
}
inline double meanMolarMass(const Species& fractions,const Species& masses)
{
 const double mean=weighted(fractions,masses);
 if(!std::isfinite(mean)||mean<=0)
  throw std::invalid_argument("Mixture molar mass must be finite and positive");
 return mean;
}
inline Species closeMolarDiffusion(double reactantDiff,double waterDiff,bool anode)
{
 // These are base molar-frame diffusive flows: their unweighted sum is zero.
 return {{anode?-waterDiff:reactantDiff,waterDiff,anode?0.:-reactantDiff-waterDiff}};
}
struct Decomposition {
 double meanMass;        // kg/mol
 double diffusiveMass;   // kg/s, relative to the molar frame
 double advectiveMolar;  // mol/s: F_mass / meanMass
 double correctionMolar;// mol/s: -diffusiveMass / meanMass
 double totalMolar;      // mol/s: sum of total species molar flows
 Species frameDiffusive;// mol/s: MASS-FRAME diffusive MOLAR flows
 Species total;         // mol/s: total species flows
};
inline Decomposition decompose(double massFlow,const Species& fractions,
                              const Species& baseDiffusive,const Species& masses)
{
 double fractionSum=0,diffusiveSum=0,diffusiveScale=0;
 for(unsigned i=0;i<3;i++){
  if(!std::isfinite(fractions[i])||!std::isfinite(baseDiffusive[i])||!std::isfinite(masses[i])||masses[i]<=0)
   throw std::invalid_argument("Mixture face inputs must be finite, with positive molar masses");
  fractionSum+=fractions[i];diffusiveSum+=baseDiffusive[i];diffusiveScale+=std::abs(baseDiffusive[i]);
 }
 if(!std::isfinite(massFlow)||std::abs(fractionSum-1)>1e-12)
  throw std::invalid_argument("Mixture mass flow must be finite and mole fractions must sum to one");
 if(std::abs(diffusiveSum)>128*std::numeric_limits<double>::epsilon()*std::max(diffusiveScale,1e-300))
  throw std::invalid_argument("Base molar-frame diffusive flows must sum to zero");
 Decomposition result;
 result.meanMass=meanMolarMass(fractions,masses);
 result.diffusiveMass=weighted(baseDiffusive,masses);
 result.advectiveMolar=massFlow/result.meanMass;
 result.correctionMolar=-result.diffusiveMass/result.meanMass;
 result.totalMolar=(massFlow-result.diffusiveMass)/result.meanMass;
 for(unsigned i=0;i<3;i++){
  result.frameDiffusive[i]=baseDiffusive[i]+fractions[i]*result.correctionMolar;
  // The algebraically combined coefficient avoids subtracting two separately
  // divided large flows when net molar flow is close to zero.
  result.total[i]=fractions[i]*result.totalMolar+baseDiffusive[i];
 }
 return result;
}
inline double massSource(double reactantSource,double vaporSource,bool anode)
{
 // mol/(m3 s) -> kg/(m3 s); the inert species has no source.
 return (anode?hydrogenMass:oxygenMass)*reactantSource+waterMass*vaporSource;
}
inline double heatCapacityFlow(double totalMolar,double waterMolar,double liquidMolar)
{
 // W/K at a common face temperature. Includes diffusive water enthalpy;
 // reaction/latent reference enthalpies remain separate volumetric sources.
 return dryMolarCp*totalMolar+(vaporMolarCp-dryMolarCp)*waterMolar
       +waterMass*liquidSpecificCp*liquidMolar;
}
inline double legacyAdvectiveMass(double totalMolar,double faceConcentration,double donorDensity)
{
 // Preserve the historical donor-density/face-concentration expression.
 return totalMolar/faceConcentration*donorDensity;
}
inline double legacyHeatCapacityFlow(double totalMolar,double donorWaterFraction,double liquidMolar)
{
 return totalMolar*(dryMolarCp+(vaporMolarCp-dryMolarCp)*donorWaterFraction)
       +liquidMolar*waterMass*liquidSpecificCp;
}
}
