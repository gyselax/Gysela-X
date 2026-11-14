#pragma once

#include <mpi.h>

#include <iostream>
#include <string>

#include <ddc/ddc.hpp>
#include <ddc/pdi.hpp>

#include <pdi.h>

#include "ddc_aliases.hpp"
#include "pdi_helper.hpp"


/**
 * @brief Trigger a PDI debug event to plot a 2D field in the poloidal cross-section.
 *
 * @param field
 *      The 2D toroidal field to visualise.
 * @param field_name
 *      Name of the field used in the diagnostic plot.
 */
template <class DFieldTor12>
void PDI_PlotCS(DFieldTor12 const& field, std::string const& field_name)
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    if (rank == 0) {
        // Coopy the data to host
        auto field_host_alloc = ddc::create_mirror_view_and_copy(field);
        host_t<DFieldTor12> field_host(field_host_alloc);

        // Trigger the PDI event with the field
        ddc::PdiEvent("Plot_CS")
                .with("field_name", field_name.c_str())
                .with("data_tor2D", field_host);
    }
}

/**
 * @brief Trigger a PDI event to save a 2D field to a NetCDF file.
 *
 * Saves the field to GyselaX_<field_name>.nc, overwriting any existing file.
 *
 * @tparam FieldType The type of the 2D field (e.g., DFieldTor12).
 * @param field The 2D field to save.
 * @param field_name Name of the field. Must contain only alphanumeric characters, '_', or '-'.
 */
template <class DFieldTor12>
void PDI_SaveCS(DFieldTor12 const& field, std::string const& field_name)
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    if (rank == 0) {
        // Coopy the data to host
        auto field_host_alloc = ddc::create_mirror_view_and_copy(field);
        host_t<DFieldTor12> field_host(field_host_alloc);

        // Trigger the PDI event with the field
        ddc::PdiEvent("Save_CS")
                .with("field_name", field_name.c_str())
                .with("data_tor2D", field_host);
    }
}

/**
 * @brief 
 *
 * @param conf_gyselalibxx
 *     YAML input file 
 * @param mesh_identifier
 *      Identifier of the mesh.
 */
template <class Grid1D>
inline IdxRange<Grid1D> init_mesh_idx_range(
        PC_tree_t const& conf_gyselalibxx,
        std::string const& mesh_identifier)
{
    using Dim = typename Grid1D::continuous_dimension_type;
    using Coord1D = Coord<Dim>;
    std::vector<Coord1D> mesh;

    std::string grid_name = mesh_identifier;
    PDI_get_arrays("read_" + mesh_identifier, mesh_identifier, mesh);

    Idx<Grid1D> first_idx(0);
    IdxStep<Grid1D> idx_len(mesh.size());
    IdxRange<Grid1D> interpolation_idx_range(first_idx, idx_len);

    if constexpr (ddc::is_uniform_point_sampling_v<Grid1D>) {
        ddc::init_discrete_space<Grid1D>(
                Grid1D::template init<Grid1D>(mesh.front(), mesh.back(), idx_len));
        int i(0);
        for (Idx<Grid1D> idx : interpolation_idx_range) {
            if (std::fabs(ddc::coordinate(idx) - mesh[i++]) > 1e-14) {
                throw std::runtime_error("Expected a uniform mesh in " + mesh_identifier);
            }
        }
    } else {
        ddc::init_discrete_space<Grid1D>(Grid1D::template init<Grid1D>(mesh));
    }

    return interpolation_idx_range;
}

/**
 * Initialise an index range which will serve as an interpolation index range for splines.
 *
 * The index range is initialised using information from an input yaml file.
 * The information to be read is:
 * - .SplineMesh.\<mesh_identifier\>_MeshFile
 *
 * This is used to extract uniform information when uniform splines are used.
 *
 * This string indicates the name of a file which contains the knots of the bspline.
 *
 * This information is used to initialise the B-splines. The interpolation index range
 * is then created using the specified method.
 */
template <class Grid1D, class BSplines, class InterpPointInitMethod>
inline IdxRange<Grid1D> init_bsplines_and_mesh(
        PC_tree_t const& conf_gyselax,
        std::string const& mesh_identifier)
{
    using Dim = typename Grid1D::continuous_dimension_type;
    using Coord1D = Coord<Dim>;

    std::vector<Coord1D> breakpoints;
    std::vector<Coord1D> mesh;

    std::string breakpoints_name = "breakpoints_" + mesh_identifier;
    PDI_get_arrays("read_" + mesh_identifier, breakpoints_name, breakpoints, mesh_identifier, mesh);

    if constexpr (BSplines::is_uniform()) {
        // If uniform BSplines are used and interpolation points are calculated from them
        Coord1D min(breakpoints.front());
        Coord1D max(breakpoints.back());
        IdxStep<Grid1D> ncells(breakpoints.size() - 1);
        ddc::init_discrete_space<BSplines>(min, max, ncells);
        using KnotGrid = ddc::UniformBsplinesKnots<BSplines>;
        IdxRange<KnotGrid> idx_range_bp(ddc::discrete_space<BSplines>().break_point_domain());
        for (Idx<KnotGrid> idx_bp : idx_range_bp) {
            Coord1D provided = breakpoints[idx_bp - idx_range_bp.front()];
            Coord1D calculated = ddc::coordinate(idx_bp);
            if (std::fabs(provided - calculated) > 1e-14) {
                std::cerr << "Expected breakpoint: " << calculated << std::endl;
                std::cerr << "Received breakpoint: " << provided << std::endl;
                throw std::runtime_error("Input breakpoints are not uniform but code was compiled "
                                         "for uniform bsplines");
            }
        }
    } else {
        ddc::init_discrete_space<BSplines>(breakpoints);
    }

    ddc::init_discrete_space<Grid1D>(InterpPointInitMethod::template get_sampling<Grid1D>(mesh));
    IdxRange<Grid1D> interpolation_idx_range(InterpPointInitMethod::template get_domain<Grid1D>());
    return interpolation_idx_range;
}
