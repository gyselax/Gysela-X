// SPDX-License-Identifier: MIT
#include <cmath>

#include <ddc/ddc.hpp>

#include "mesh_tokamaxi.hpp"
#include "output.hpp"
#include "species_init.hpp"
#include "spline_definitions_tokamaxi.hpp"

MeshData read_initialise_mesh(PC_tree_t conf_gyselax)
{
    IdxRangeSp const idxrange_glob_kinsp = init_kinetic_species();

    //----------------------------------------------
    // Initialisation of the IdxRange
    //----------------------------------------------
    // -- Read breakpoints and grid via PDI and deduce the IdxRange of each directions
    IdxRangeTor1 const idxrange_glob_tor1 = init_bsplines_and_mesh<
            GridTor1,
            BSplinesTor1,
            SplineInterpPointsR>(conf_gyselax, "tor1");
    IdxRangeTor2 const idxrange_glob_tor2 = init_bsplines_and_mesh<
            GridTor2,
            BSplinesTor2,
            SplineInterpPointsTor2>(conf_gyselax, "tor2");
    IdxRangeVpar const idxrange_glob_vpar = init_bsplines_and_mesh<
            GridVpar,
            BSplinesVpar,
            SplineInterpPointsVpar>(conf_gyselax, "vpar");
    IdxRangeMu const idxrange_glob_mu = init_mesh_idx_range<GridMu>(conf_gyselax, "mu");
    if (ddc::coordinate(idxrange_glob_tor1.front()) < 1e-12) {
        std::cout << "The simulation is assumed to have no grid point at r=0." << std::endl;
        std::cout << "Currently r_min = " << ddc::coordinate(idxrange_glob_tor1.front()) << "."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }

    IdxRangeTor2D const idxrange_glob_tor2d(idxrange_glob_tor1, idxrange_glob_tor2);
    IdxRangeSpTor2D const
            idxrange_glob_sptor2d(idxrange_glob_kinsp, idxrange_glob_tor1, idxrange_glob_tor2);
    IdxRangeV2D const idxrange_glob_v2d(idxrange_glob_vpar, idxrange_glob_mu);
    IdxRangeSpTor2DV2D const idxrange_glob_sptor2Dv2D(
            idxrange_glob_kinsp,
            idxrange_glob_tor1,
            idxrange_glob_tor2,
            idxrange_glob_vpar,
            idxrange_glob_mu);

    return MeshData {
            idxrange_glob_kinsp,
            idxrange_glob_tor1,
            idxrange_glob_tor2,
            idxrange_glob_tor2d,
            idxrange_glob_sptor2d,
            idxrange_glob_vpar,
            idxrange_glob_mu,
            idxrange_glob_v2d,
            idxrange_glob_sptor2Dv2D};
}

//----------------------------------------------
// Check the mesh consistency
//----------------------------------------------
void check_mesh_consistency(MeshData const& mesh_data)
{
    double coord_tor1_min = ddc::coordinate(mesh_data.idxrange_glob_tor1.front());
    if (coord_tor1_min < 1.e-15) {
        std::cout << "First point in grid_tor1 " << coord_tor1_min
                  << " must be greater than 1.e-15." << std::endl;
        std::exit(EXIT_FAILURE);
    }
}


//----------------------------------------------
// Mesh saving (grid and breakpoints in all directions)
//----------------------------------------------
void expose_mesh_to_pdi(MeshData const& mesh_data)
{
    expose_mesh_to_pdi(
            "breakpoints_tor1",
            ddc::discrete_space<BSplinesTor1>().break_point_domain());
    expose_mesh_to_pdi("grid_tor1", mesh_data.idxrange_glob_tor1);
    expose_mesh_to_pdi(
            "breakpoints_tor2",
            ddc::discrete_space<BSplinesTor2>().break_point_domain());
    expose_mesh_to_pdi("grid_tor2", mesh_data.idxrange_glob_tor2);
    expose_mesh_to_pdi(
            "breakpoints_vpar",
            ddc::discrete_space<BSplinesVpar>().break_point_domain());
    expose_mesh_to_pdi("grid_vpar", mesh_data.idxrange_glob_vpar);
    expose_mesh_to_pdi("grid_mu", mesh_data.idxrange_glob_mu);
}
