// SPDX-License-Identifier: MIT
#pragma once
#include "geometry_tokamaxi.hpp"
#include "mpilayout.hpp"

//-----------------------------------------------------
// --> MPI Layouts
//-----------------------------------------------------
using Tor2DSplit = MPILayout<IdxRangeSpTor2DV2D, GridTor2, GridTor1>;
using V2DSplit = MPILayout<IdxRangeSpV2DTor2D, GridMu, GridVpar>;

using LayoutTor2DMu_Tor2DSplit = MPILayout<IdxRangeSpTor2DMu, GridTor2, GridTor1>;
using LayoutTor2DMu_MuSplit = MPILayout<IdxRangeSpMuTor2D, GridMu>;
