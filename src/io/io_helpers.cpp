
#include <mpi.h>

#include <algorithm>
#include <cctype>

#include "io_helpers.hpp"


/**
 * @brief Trigger a PDI debug event to plot a 2D field in the poloidal cross-section.
 *
 * This function exposes the name of the field through PDI and sends the provided
 * 2D toroidal field to the `Plot_CS` PDI event.
 *
 * @param field
 *      The 2D toroidal field to visualise. It is passed to the PDI event under
 *      the key `"data_tor2D"`.
 * @param field_name
 *      The name of the field to expose to PDI. This is used by the visualisation
 *      pipeline to label the resulting plot.
 */
void PDI_PlotCS(DFieldTor12 const& field, std::string const& field_name)
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    if (rank == 0) {
        // Coopy the data to host
        auto field_host_alloc = ddc::create_mirror_view_and_copy(field);
        DFieldTor12_host field_host(field_host_alloc);

        // Trigger the PDI event with the field
        ddc::PdiEvent("Plot_CS")
                .with("field_name", field_name.c_str())
                .with("data_tor2D", field_host);
    }
}


/**
 * @brief Trigger a PDI debug event to save a 2D field in the poloidal cross-section.
 *
 * This function exposes the name of the field through PDI and sends the provided
 * 2D toroidal field to the `Save_CS` PDI event.
 *
 * @param field
 *      The 2D toroidal field to visualise. It is passed to the PDI event under
 *      the key `"data_tor2D"`.
 * @param field_name
 *      The name of the field to expose to PDI. This is used by the visualisation
 *      pipeline to label the resulting plot.
 */
void PDI_SaveCS(DFieldTor12 const& field, std::string const& field_name)
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    if (rank == 0) {
        // Coopy the data to host
        auto field_host_alloc = ddc::create_mirror_view_and_copy(field);
        DFieldTor12_host field_host(field_host_alloc);

        // Trigger the PDI event with the field
        ddc::PdiEvent("Save_CS")
                .with("field_name", field_name.c_str())
                .with("data_tor2D", field_host);
    }
}
