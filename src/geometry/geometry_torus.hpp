// SPDX-License-Identifier: MIT
#pragma once

#include "coordinates_torus.hpp"
#include "non_uniform_interpolation_points.hpp"

struct GridTor1 : NonUniformGridBase<Tor1>
{
};
struct GridTor2 : NonUniformGridBase<Tor2>
{
};
struct GridTor3 : NonUniformGridBase<Tor3>
{
};

//-----------------------------------------------------
// Define useful IdxRange
//-----------------------------------------------------

using IdxRangeTor1 = IdxRange<GridTor1>;
using IdxRangeTor2 = IdxRange<GridTor2>;
using IdxRangeTor3 = IdxRange<GridTor3>;
using IdxRangeTor12 = IdxRange<GridTor1, GridTor2>;
using IdxRangeTor123 = IdxRange<GridTor1, GridTor2, GridTor3>;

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
#include "ddc_aliases_torus.hpp"
