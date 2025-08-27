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
KOKKOS_FUNCTION double BstarTokamAxi::operator()(IdxSpTor2DVpar idx_Bstar) const
{
    DConstFieldTor2D Bij_proxy = get_field(m_magnetic_field);

    IdxSp idx_kinsp(idx_Bstar);
    IdxTor2D idx_tor2D(idx_Bstar);
    IdxVpar idx_vpar(idx_Bstar);
    double Bij = Bij_proxy(idx_tor2D);
    double hat_Zs = charge(idx_kinsp);
    double hat_As = mass(idx_kinsp);
    //[TODO:begin] Compute correctly \vecb\cdot\hatvecJ
    double vecb_cdot_vecJ = 0.;
    //[TODO:end]
    CoordVpar const vpars = ddc::coordinate(idx_vpar);
    return Bij + Kokkos::sqrt(hat_As) * vpars * vecb_cdot_vecJ / (hat_Zs * Bij);
}


/** 
*  Compute Bstar as
*   @f$\hatBparstar(r,\theta,\vpar) = \hatB(r,\theta) + 
*     \frac{\sqrt{\hatAs}}{\hatZs}\frac{\hatvGpars}{\hatB} \vecb\cdot\hatvecJ @f$
*/
void BstarTokamAxi::operator()(DFieldSpTor2DVpar Bstar_s) const
{
    IdxRangeSpTor2DVpar idxrange_Bstar(get_idx_range(Bstar_s));
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idxrange_Bstar,
            KOKKOS_CLASS_LAMBDA(IdxSpTor2DVpar const idx_Bstar) {
                Bstar_s(idx_Bstar)
                        = (*this)(idx_Bstar);
            });
}
