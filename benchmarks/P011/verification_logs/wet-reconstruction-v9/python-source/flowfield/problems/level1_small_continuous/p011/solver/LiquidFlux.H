#pragma once
// Bounded face reconstruction and positive implicit coefficients. These
// helpers never clip cell inventories and introduce no saturation floor.
#include <algorithm>
#include <cmath>
namespace p011Liquid {
inline double boundFactor(double value,double change,double upper=.98)
{
 if(change<0 && value+change<0)return value/(-change);
 if(change>0 && value+change>upper)return (upper-value)/change;
 return 1.;
}
inline double dispersionCoefficient(double conductance,double saturation,double tangent)
{
 // A dry cell has zero reconstructed inventory. Its limiting gradient is
 // zero; retain the base coefficient so incoming water can leave next solve.
 if(saturation<=0)return conductance;
 return conductance*std::max(0.,1.+tangent/saturation);
}
inline double darcyCoefficient(double mobilityScale,double saturation,double drive)
{
 // Picard form s_old^2*s_new: at a fixed point this is exactly s^3.
 return mobilityScale*std::pow(std::max(saturation,0.),2)*std::abs(drive);
}
struct DarcyCoefficients{double owner,neighbour;};
inline DarcyCoefficients darcyCoefficients(double scale,double owner,double neighbour,
 double drive,double ownerSlope,double neighbourSlope)
{
 // Retain the receiving cell's capillary-pressure derivative implicitly.
 // Both coefficients are nonnegative and a*sO-b*sN is exactly the original
 // upwind-mobility Darcy flux at the current iterate. For linear capillary
 // pressure with no other driving force, this becomes ordinary implicit
 // diffusion; a purely one-way Picard update instead oscillates when stiff.
 if(drive>=0){double square=scale*owner*owner;
  return {square*(drive+neighbourSlope*neighbour),square*owner*neighbourSlope};}
 double square=scale*neighbour*neighbour;
 return {square*neighbour*ownerSlope,square*(-drive+ownerSlope*owner)};
}
}
