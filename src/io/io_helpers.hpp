#pragma once

#include <string>

#include <ddc/ddc.hpp>
#include <ddc/pdi.hpp>

#include <pdi.h>

#include "geometry_tokamaxi.hpp"

/**
 * @brief Trigger a PDI debug event to plot a 2D field in the poloidal cross-section.
 *
 * @param field
 *      The 2D toroidal field to visualise.
 * @param field_name
 *      Name of the field used in the diagnostic plot.
 */
void PDI_PlotCS(DFieldTor12 const& field, std::string const& field_name);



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
