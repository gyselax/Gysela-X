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
 * @file geometry_tokamak.hpp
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
using IdxRangeSpTor3DV2D = IdxRange<Species, GridTor3, GridTor1, GridTor2, GridVpar, GridMu>;
using IdxRangeSpV2DTor3D = IdxRange<Species, GridMu, GridVpar, GridTor3, GridTor1, GridTor2>;
// ---> Useful domain decompositions
using IdxRangeV2DTor3D = ddc::remove_dims_of_t<IdxRangeSpV2DTor3D, Species>;
using IdxRangeSpMuTor3D = ddc::remove_dims_of_t<IdxRangeSpV2DTor3D, GridVpar>;
using IdxRangeTor3DV2D = ddc::remove_dims_of_t<IdxRangeSpTor3DV2D, Species>;
using IdxRangeSpTor3DVpar = ddc::remove_dims_of_t<IdxRangeSpTor3DV2D, GridMu>;
using IdxRangeSpTor3DMu = ddc::remove_dims_of_t<IdxRangeSpTor3DV2D, GridVpar>;
using IdxRangeTor3DVpar = ddc::remove_dims_of_t<IdxRangeSpTor3DVpar, Species>;
using IdxRangeMuTor3D = ddc::remove_dims_of_t<IdxRangeSpMuTor3D, Species>;
using IdxRangeTor3DMu = ddc::remove_dims_of_t<IdxRangeSpTor3DMu, Species>;
using IdxRangeSpTor3D = ddc::remove_dims_of_t<IdxRangeSpV2DTor3D, GridVpar, GridMu>;
using IdxRangeTor3D = ddc::remove_dims_of_t<IdxRangeSpTor3D, Species>;
using IdxRangeTor2D = ddc::remove_dims_of_t<IdxRangeTor3D, GridTor3>;
using IdxRangeV2D = ddc::remove_dims_of_t<IdxRangeTor3DV2D, GridTor1, GridTor2, GridTor3>;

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
#include "ddc_aliases_tokamak.hpp"
