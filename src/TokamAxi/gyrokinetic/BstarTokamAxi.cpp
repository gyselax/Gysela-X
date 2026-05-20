// SPDX-License-Identifier: MIT

#include <ddc/ddc.hpp>

#include "BstarTokamAxi.hpp"
#include "species_info.hpp"

BstarTokamAxi::BstarTokamAxi(DConstFieldTor2D magnetic_field) : IBstar(magnetic_field) {}

/** 
*  Compute Bstar as
*   @f$\hatBparstar(r,\theta,\vpar) = \hatB(r,\theta) + 
*     \frac{\sqrt{\hatAs}}{\hatZs}\frac{\hatvGpars}{\hatB} \vecb\cdot\hatvecJ @f$
*/
void BstarTokamAxi::operator()(DFieldSpTor2DVpar Bstar_s) const
{
    IdxRangeSpTor2DVpar idxrange_Bstar(get_idx_range(Bstar_s));
    DConstFieldTor2D magnetic_field_proxy = m_magnetic_field;
    const std::source_location location = std::source_location::current();
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            idxrange_Bstar,
            KOKKOS_LAMBDA(IdxSpTor2DVpar const idx_Bstar) {
                Bstar_s(idx_Bstar) = BstarTokamAxi::compute_bstar(idx_Bstar, magnetic_field_proxy);
            });
}
