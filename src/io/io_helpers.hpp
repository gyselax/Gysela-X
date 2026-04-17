#pragma once

#include <string>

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
