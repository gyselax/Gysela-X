// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/ddc.hpp>

#include "ddc_alias_inline_functions.hpp"
#include "ddc_aliases.hpp"
#include "ddc_aliases_species.hpp"
#include "ddc_helper.hpp"
#include "geometry_torus.hpp"
#include "geometry_velocity.hpp"
#include "mpilayout.hpp"
#include "species_info.hpp"

/*
 * @file geometry_stellarator.hpp
 *   5D geometry extending tokamaxi 4D geometry:
 *   - Extends 2D space (Tor2D) to 3D space (Tor3D) $(\rho,\theta,\varphi)$
 *   - Keeps 2D velocity space $(v_\parallel,\mu)$
 * 
 * This file adds only the additional 5D-specific types not present in geometry_tokamaxi.hpp
 */

//-----------------------------------------------------
// Additional 5D IdxRange types for stellarator
// (Tokamaxi already defines: IdxRangeTor1, Tor2, Tor3, Vpar, Mu, Tor2D, Tor3D, SpTor2D, V2D, etc.)
//-----------------------------------------------------
// ---> Two main domain decompositions for 5D distribution functions
using IdxRangeSpV2DTor3D = IdxRange<Species, GridVpar, GridMu, GridTor1, GridTor2, GridTor3>;
using IdxRangeSpTor3DV2D = IdxRange<Species, GridTor1, GridTor2, GridTor3, GridVpar, GridMu>;
// ---> Useful domain decompositions derived from 5D
using IdxRangeV2DTor3D = ddc::remove_dims_of_t<IdxRangeSpV2DTor3D, Species>;
using IdxRangeTor3DV2D = ddc::remove_dims_of_t<IdxRangeSpTor3DV2D, Species>;
using IdxRangeSpTor3D = ddc::remove_dims_of_t<IdxRangeSpV2DTor3D, GridVpar, GridMu>;
using IdxRangeTor3D = ddc::remove_dims_of_t<IdxRangeSpTor3D, Species>;
using IdxRangeSpTor3DVpar = ddc::remove_dims_of_t<IdxRangeSpTor3DV2D, GridMu>;
using IdxRangeTor3DVpar = ddc::remove_dims_of_t<IdxRangeSpTor3DVpar, Species>;

//-----------------------------------------------------
// Additional 5D MPI Layouts
// (Tokamaxi already defines: Tor2DSplit, V2DSplit for 4D)
//-----------------------------------------------------
// 5D MPI layouts for stellarator
using Tor3DSplit = MPILayout<IdxRangeSpTor3DV2D, GridTor1, GridTor2, GridTor3>;
// Redefine V2DSplit for 5D compatibility (shadows tokamaxi's 4D version)
// The tokamaxi V2DSplit uses IdxRangeSpV2DTor2D, ours uses IdxRangeSpV2DTor3D
using V2DTor3DSplit = MPILayout<IdxRangeSpV2DTor3D, GridVpar, GridMu>;

//-----------------------------------------------------
// Include the auto-generated file containing all
// DDC aliases derived from previous IdxRange definition
//  - Idx = index of the point in the point sampling
//  - IdxStep = number of grid points between points in a sampling
//  - FieldMem
//  - Field
//  - ConstField
//  - FieldMem on host
//  - Field on host
//  - ConstField on host
//
// To generate the file use the script bin/generate_ddc_shortcuts.py
//-----------------------------------------------------
#include "ddc_aliases_stellarator.hpp"
