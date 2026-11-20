// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/ddc.hpp>

#include "mpilayout.hpp"

//-----------------------------------------------------
// --> MPI Layouts
//-----------------------------------------------------
using Tor2DSplit = MPILayout<IdxRangeSpTor3DV2D, GridTor1, GridTor2>;
using V2DSplit = MPILayout<IdxRangeSpV2DTor3D, GridMu, GridVpar>;

using Tor3Split = MPILayout<IdxRangeSpTor3D, GridTor3>;

using LayoutTor3DMu_Tor2DSplit = MPILayout<IdxRangeSpTor3DMu, GridTor2, GridTor1>;
using LayoutTor3DMu_MuTor3Split = MPILayout<IdxRangeSpMuTor3D, GridMu, GridTor3>;
using LayoutTor3DMu_MuSplit = MPILayout<IdxRangeSpMuTor3D, GridMu>;
