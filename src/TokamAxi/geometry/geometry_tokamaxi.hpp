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
 * @file geometry_tokamaxi.hpp
 *   4D geometry where : 
 *   - 2D in space defined either in the toroidal system Tor2D $(\rho,\theta)$, 
 *     or in the cylindrical system $(R,Z)$
 *   Attention: for physicist $\theta$ is not the geometrical angle
 *   - 2D in velocity space $(v_\parallel,\mu)$
 */
using Rho = Tor1;
using Theta = Tor2;
using Phi = Tor3;
using Rho_cov = Tor1_cov;
using Theta_cov = Tor2_cov;
using Phi_cov = Tor3_cov;

//-----------------------------------------------------
// Define useful IdxRange
//  to describe the wole index range (or a sub-index range)
//-----------------------------------------------------
// --- Define the two domain decomposition used for distribution functions
// ---  and deduce all the others are from them
// ---> Two main domain decompositions
using IdxRangeSpV2DTor2D = IdxRange<Species, GridMu, GridVpar, GridTor1, GridTor2>;
using IdxRangeSpTor2DV2D = IdxRange<Species, GridTor1, GridTor2, GridVpar, GridMu>;
// ---> Useful domain decompositions
using IdxRangeV2DTor2D = ddc::remove_dims_of_t<IdxRangeSpV2DTor2D, Species>;
using IdxRangeSpMuTor2D = ddc::remove_dims_of_t<IdxRangeSpV2DTor2D, GridVpar>;
using IdxRangeTor2DV2D = ddc::remove_dims_of_t<IdxRangeSpTor2DV2D, Species>;
using IdxRangeSpTor2DVpar = ddc::remove_dims_of_t<IdxRangeSpTor2DV2D, GridMu>;
using IdxRangeSpTor2DMu = ddc::remove_dims_of_t<IdxRangeSpTor2DV2D, GridVpar>;
using IdxRangeTor2DVpar = ddc::remove_dims_of_t<IdxRangeSpTor2DVpar, Species>;
using IdxRangeMuTor2D = ddc::remove_dims_of_t<IdxRangeSpMuTor2D, Species>;
using IdxRangeTor2DMu = ddc::remove_dims_of_t<IdxRangeSpTor2DMu, Species>;
using IdxRangeSpTor2D = ddc::remove_dims_of_t<IdxRangeSpV2DTor2D, GridVpar, GridMu>;
using IdxRangeTor2D = ddc::remove_dims_of_t<IdxRangeSpTor2D, Species>;
using IdxRangeV2D = ddc::remove_dims_of_t<IdxRangeTor2DV2D, GridTor1, GridTor2>;

//-----------------------------------------------------
// --> MPI Layouts
//-----------------------------------------------------
using Tor2DSplit = MPILayout<IdxRangeSpTor2DV2D, GridTor2, GridTor1>;
using V2DSplit = MPILayout<IdxRangeSpV2DTor2D, GridMu, GridVpar>;

using LayoutTor2DMu_Tor2DSplit = MPILayout<IdxRangeSpTor2DMu, GridTor2, GridTor1>;
using LayoutTor2DMu_MuSplit = MPILayout<IdxRangeSpMuTor2D, GridMu>;

//-----------------------------------------------------
// Include the generated file containing all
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
#include "ddc_aliases_tokamaxi.hpp"
