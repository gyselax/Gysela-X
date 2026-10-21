// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/ddc.hpp>

#include "mpilayout.hpp"

//-----------------------------------------------------
// Additional 5D MPI Layouts
// (Tokamaxi already defines: Tor2DSplit, V2DSplit for 4D)
//-----------------------------------------------------
// 5D MPI layouts for stellarator
using Tor3DSplit = MPILayout<IdxRangeSpTor3DV2D, GridTor1, GridTor2, GridTor3>;
// Redefine V2DSplit for 5D compatibility (shadows tokamaxi's 4D version)
// The tokamaxi V2DSplit uses IdxRangeSpV2DTor2D, ours uses IdxRangeSpV2DTor3D
using V2DTor3DSplit = MPILayout<IdxRangeSpV2DTor3D, GridVpar, GridMu>;
