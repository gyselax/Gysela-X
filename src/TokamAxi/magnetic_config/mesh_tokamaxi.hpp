// SPDX-License-Identifier: MIT
#pragma once

#include "geometry_tokamaxi.hpp"
#include "io_helpers.hpp"

IdxRangeTor2D read_initialise_mesh_tor2d(PC_tree_t conf_gyselax);

IdxRangeV2D read_initialise_mesh_v2d(PC_tree_t conf_gyselax);

IdxRangeSpTor2DV2D read_initialise_mesh(PC_tree_t conf_gyselax);

void check_mesh_consistency(IdxRangeSpTor2DV2D const& idxrange_glob_sptor2Dv2D);

void expose_mesh_to_pdi(IdxRangeSpTor2DV2D const& idxrange_glob_sptor2Dv2D);
