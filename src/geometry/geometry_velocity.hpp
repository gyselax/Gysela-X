// SPDX-License-Identifier: MIT
#pragma once

#include "coordinates_velocity.hpp"
#include "ddc_aliases.hpp"

struct GridVpar : UniformGridBase<Vpar>
{
};
struct GridMu : UniformGridBase<Mu>
{
};

//-----------------------------------------------------
// Define useful IdxRange
//-----------------------------------------------------

using IdxRangeVpar = IdxRange<GridVpar>;
using IdxRangeMu = IdxRange<GridMu>;
using IdxRangeVparMu = IdxRange<GridVpar, GridMu>;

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
#include "ddc_aliases_velocity.hpp"
