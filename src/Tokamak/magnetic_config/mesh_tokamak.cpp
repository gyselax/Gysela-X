// SPDX-License-Identifier: MIT
#include <cmath>

#include <ddc/ddc.hpp>

#include "geometry_tokamak.hpp"
#include "mesh_tokamak.hpp"
#include "mesh_tokamaxi.hpp"
#include "output.hpp"
#include "species_init.hpp"
#include "spline_definitions_tokamak.hpp"


IdxRangeSpTor3DV2D read_initialise_mesh_tokamak(PC_tree_t conf_gyselax)
{
    IdxRangeSp const idxrange_glob_kinsp = init_kinetic_species();
    IdxRangeTor2D const idxrange_glob_tor2d = read_initialise_mesh_tor2d(conf_gyselax);
    IdxRangeTor3 const idxrange_glob_tor3 = init_bsplines_and_mesh<
            GridTor3,
            BSplinesTor3,
            SplineInterpPointsTor3>(conf_gyselax, "tor3");
    IdxRangeV2D const idxrange_glob_v2d = read_initialise_mesh_v2d(conf_gyselax);

    IdxRangeSpTor3DV2D const idxrange_glob_sptor3Dv2D(
            idxrange_glob_kinsp,
            idxrange_glob_tor2d,
            idxrange_glob_tor3,
            idxrange_glob_v2d);

    return idxrange_glob_sptor3Dv2D;
}


//----------------------------------------------
// Check the mesh consistency
//----------------------------------------------
void check_mesh_consistency(IdxRangeSpTor3DV2D const& idxrange_glob_sptor3Dv2D)
{
    check_mesh_consistency(IdxRangeSpTor2DV2D(idxrange_glob_sptor3Dv2D));
}


//----------------------------------------------
// Mesh saving (grid and breakpoints in all directions)
//----------------------------------------------
void expose_mesh_to_pdi(IdxRangeSpTor3DV2D const& idxrange_glob_sptor3Dv2D)
{
    expose_mesh_to_pdi(IdxRangeSpTor2DV2D(idxrange_glob_sptor3Dv2D));
    expose_mesh_to_pdi(
            "breakpoints_tor3",
            ddc::discrete_space<BSplinesTor3>().break_point_domain());
    expose_mesh_to_pdi("grid_tor3", IdxRangeTor3(idxrange_glob_sptor3Dv2D));
}
