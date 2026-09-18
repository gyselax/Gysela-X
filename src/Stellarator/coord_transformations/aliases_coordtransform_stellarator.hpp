// SPDX-License-Identifier: MIT
#pragma once
#include "ddc_aliases.hpp"
#include "discrete_mapping.hpp"
#include "spline_definitions_stellarator.hpp"

using Tor3DToXYZ = DiscreteMapping<Coord<Tor1, Tor2, Tor3>, Coord<X, Y, Z>, SplineTor3DEvaluator>;
