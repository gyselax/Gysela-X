// SPDX-License-Identifier: MIT
#pragma once
#include "geometry_tokamaxi.hpp"
#include "mpilayout.hpp"

//-----------------------------------------------------
// --> MPI Layouts
//-----------------------------------------------------
// Global layouts for transposes between space and velocities
using Tor2DSplit = MPILayout<IdxRangeSpTor2DV2D, GridTor2, GridTor1>;
using V2DSplit = MPILayout<IdxRangeSpV2DTor2D, GridMu, GridVpar>;

using Layout_Mublock_Tor2DSplit = MPILayout<IdxRangeSpTor2DV2D, GridTor2, GridTor1>;
using Layout_Mublock_V2DSplit = MPILayout<IdxRangeSpV2DTor2D, GridMu, GridVpar>;

// Layouts for data that has been integrated in vpar (used by the QN RHS and gyroaverage operator)
using Layout_Mublock_noVpar_Tor2DSplit = MPILayout<IdxRangeSpTor2DMu, GridTor2, GridTor1>;
using Layout_Mublock_noVpar_MuSplit = MPILayout<IdxRangeSpMuTor2D, GridMu>;
