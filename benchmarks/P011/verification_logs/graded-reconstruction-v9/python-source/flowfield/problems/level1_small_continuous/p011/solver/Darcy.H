#pragma once
#include <cmath>
#include <stdexcept>

namespace p011Darcy {

// K is the absolute permeability measured with superficial volume flux.
// Porosity belongs in fluid inventory, not a second division of K/mu.
// The explicit legacy branch reproduces archived pre-v7 cases only.
inline double baseMobility(double permeability, double viscosity,
                           double porosity, bool legacyPorositySquared)
{
 if(!std::isfinite(permeability)||permeability<=0
    ||!std::isfinite(viscosity)||viscosity<=0
    ||!std::isfinite(porosity)||porosity<=0||porosity>1)
  throw std::invalid_argument("Darcy mobility requires positive K, mu and 0 < porosity <= 1");
 return permeability/viscosity/(legacyPorositySquared?porosity*porosity:1.);
}

}
