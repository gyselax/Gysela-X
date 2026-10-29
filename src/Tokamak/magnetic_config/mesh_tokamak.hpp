// SPDX-License-Identifier: MIT
#pragma once

#include "geometry_tokamak.hpp"
#include "io_helpers.hpp"

IdxRangeSpTor3DV2D read_initialise_mesh_tokamak(PC_tree_t conf_gyselax);

void check_mesh_consistency(IdxRangeSpTor3DV2D const& idxrange_glob_sptor3Dv2D);

void expose_mesh_to_pdi(IdxRangeSpTor3DV2D const& idxrange_glob_sptor3Dv2D);
