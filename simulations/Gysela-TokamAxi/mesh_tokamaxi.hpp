// SPDX-License-Identifier: MIT
#pragma once

#include "geometry_tokamaxi.hpp"
#include "io_helpers.hpp"

struct MeshData
{
    IdxRangeSp const idxrange_glob_kinsp;
    IdxRangeTor1 const idxrange_glob_tor1;
    IdxRangeTor2 const idxrange_glob_tor2;
    IdxRangeTor2D const idxrange_glob_tor2d;
    IdxRangeSpTor2D const idxrange_glob_sptor2d;
    IdxRangeVpar const idxrange_glob_vpar;
    IdxRangeMu const idxrange_glob_mu;
    IdxRangeV2D const idxrange_glob_v2d;
    IdxRangeSpTor2DV2D const idxrange_glob_sptor2Dv2D;
};

MeshData read_initialise_mesh(PC_tree_t conf_gyselax);

void check_mesh_consistency(MeshData const& mesh_data);

void expose_mesh_to_pdi(MeshData const& mesh);
