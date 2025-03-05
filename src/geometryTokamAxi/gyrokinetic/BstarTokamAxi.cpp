// SPDX-License-Identifier: MIT

#include <ddc/ddc.hpp>

#include "BstarTokamAxi.hpp"
#include "species_info.hpp"

BstarTokamAxi::BstarTokamAxi(DFieldTor2D magnetic_field)
    : m_magnetic_field(get_idx_range(magnetic_field))
{
}

/** 
*  @f$\hatBparstar(r,\theta,\vpar) = \hatB(r,\theta) + 
*     \frac{\sqrt{\hatAs}}{\hatZs}\frac{\hatvGpars}{\hatB} \vecb\cdot\hatvecJ @f$
*/
DFieldSpTor2DVpar BstarTokamAxi::operator()(DFieldSpTor2DVpar Bstar_s) const
{
    IdxRangeSpTor2DVpar idxrange_Bstar(get_idx_range(Bstar_s));

    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idxrange_Bstar,
            KOKKOS_LAMBDA(IdxSpTor2DVpar const idx_Bstar) {
                IdxSp idx_kinsp(idx_Bstar);
                IdxTor2D idx_tor2Dsplit(idx_Bstar);
                double Bij = m_magnetic_field(idx_tor2Dsplit);
                double hat_Zs = ddc::discrete_space<Species>().charges()(idx_kinsp);
                double hat_As = ddc::discrete_space<Species>().masses()(idx_kinsp);
                double vecb_cdot_vecJ = 0.; //[TODO] Compute correctly
                double vpars = 0.; //[TODO] Compute correctly 
                Bstar_s(idx_Bstar) = Bij + Kokkos::sqrt(hat_As) * vpars * vecb_cdot_vecJ / (hat_Zs * Bij);
            });

    return Bstar_s;
}
