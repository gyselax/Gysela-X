// SPDX-License-Identifier: MIT
#include <cmath>

#include <ddc/ddc.hpp>

#include "geometry_tokamaxi.hpp"
#include "mesh_tokamaxi.hpp"
#include "output.hpp"
#include "species_init.hpp"
#include "spline_definitions_tokamaxi.hpp"


//--------------------------------------------------------------------------------------
// Initialisation of the IdxRange for the 2D toroidal mesh (tor1, tor2)
//--------------------------------------------------------------------------------------
IdxRangeTor2D read_initialise_mesh_tor2d(PC_tree_t conf_gyselax)
{
    IdxRangeTor1 const idxrange_glob_tor1 = init_bsplines_and_mesh<
            GridTor1,
            BSplinesTor1,
            SplineInterpPointsTor1>(conf_gyselax, "tor1");
    IdxRangeTor2 const idxrange_glob_tor2 = init_bsplines_and_mesh<
            GridTor2,
            BSplinesTor2,
            SplineInterpPointsTor2>(conf_gyselax, "tor2");
    if (ddc::coordinate(idxrange_glob_tor1.front()) < 1e-12) {
        std::cout << "The simulation is assumed to have no grid point at r=0." << std::endl;
        std::cout << "Currently r_min = " << ddc::coordinate(idxrange_glob_tor1.front()) << "."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }

    return IdxRangeTor2D(idxrange_glob_tor1, idxrange_glob_tor2);
}


//--------------------------------------------------------------------------------------
// Initialisation of the IdxRange for the 2D velocity space mesh (vpar, mu)
//--------------------------------------------------------------------------------------
IdxRangeV2D read_initialise_mesh_v2d(PC_tree_t conf_gyselax)
{
    IdxRangeVpar const idxrange_glob_vpar = init_bsplines_and_mesh<
            GridVpar,
            BSplinesVpar,
            SplineInterpPointsVpar>(conf_gyselax, "vpar");
    IdxRangeMu const idxrange_glob_mu = init_mesh_idx_range<GridMu>(conf_gyselax, "mu");

    return IdxRangeV2D(idxrange_glob_vpar, idxrange_glob_mu);
}


IdxRangeSpTor2DV2D read_initialise_mesh(PC_tree_t conf_gyselax)
{
    IdxRangeSp const idxrange_glob_kinsp = init_kinetic_species();
    IdxRangeTor2D const idxrange_glob_tor2d = read_initialise_mesh_tor2d(conf_gyselax);
    IdxRangeV2D const idxrange_glob_v2d = read_initialise_mesh_v2d(conf_gyselax);

    IdxRangeSpTor2DV2D const
            idxrange_glob_sptor2Dv2D(idxrange_glob_kinsp, idxrange_glob_tor2d, idxrange_glob_v2d);

    return idxrange_glob_sptor2Dv2D;
}


//----------------------------------------------
// Check the mesh consistency
//----------------------------------------------
void check_mesh_consistency(IdxRangeSpTor2DV2D const& idxrange_glob_sptor2Dv2D)
{
    IdxRangeTor1 idxrange_glob_tor1(idxrange_glob_sptor2Dv2D);
    double coord_tor1_min = ddc::coordinate(idxrange_glob_tor1.front());
    if (coord_tor1_min < 1e-12) {
        std::cout << "The simulation is assumed to have no grid point at r=0." << std::endl;
        std::cout << "Currently r_min = " << coord_tor1_min << "." << std::endl;
        std::exit(EXIT_FAILURE);
    }
}


//----------------------------------------------
// Mesh saving (grid and breakpoints in all directions)
//----------------------------------------------
void expose_mesh_to_pdi(IdxRangeSpTor2DV2D const& idxrange_glob_sptor2Dv2D)
{
    expose_mesh_to_pdi(
            "breakpoints_tor1",
            ddc::discrete_space<BSplinesTor1>().break_point_domain());
    expose_mesh_to_pdi("grid_tor1", IdxRangeTor1(idxrange_glob_sptor2Dv2D));
    expose_mesh_to_pdi(
            "breakpoints_tor2",
            ddc::discrete_space<BSplinesTor2>().break_point_domain());
    expose_mesh_to_pdi("grid_tor2", IdxRangeTor2(idxrange_glob_sptor2Dv2D));
    expose_mesh_to_pdi(
            "breakpoints_vpar",
            ddc::discrete_space<BSplinesVpar>().break_point_domain());
    expose_mesh_to_pdi("grid_vpar", IdxRangeVpar(idxrange_glob_sptor2Dv2D));
    expose_mesh_to_pdi("grid_mu", IdxRangeMu(idxrange_glob_sptor2Dv2D));
}
