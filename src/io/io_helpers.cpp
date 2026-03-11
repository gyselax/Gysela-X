#include <cstdint>
#include <string>

#include <ddc/ddc.hpp>
#include <ddc/pdi.hpp>

#include <pdi.h>

#include "geometry_tokamaxi.hpp"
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
void PDI_PlotCS(DFieldTor2D const& field, std::string const& field_name)
{
    // Coopy the data to host
    auto field_host_alloc = ddc::create_mirror_view(field);
    DFieldTor2D_host field_host(field_host_alloc);
    ddc::parallel_deepcopy(field_host, field);

    // Expose the field name length
    int64_t field_name_size = static_cast<int64_t>(field_name.size());
    PDI_expose("field_name_size", &field_name_size, PDI_OUT);

    // Expose the field name string
    PDI_expose("field_name", field_name.c_str(), PDI_OUT);

    // Trigger the PDI event with the field
    ddc::PdiEvent("Plot_CS").with("data_tor2D", field_host);
}
