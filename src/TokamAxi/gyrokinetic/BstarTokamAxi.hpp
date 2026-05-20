// SPDX-License-Identifier: MIT

#pragma once

#include "geometry_tokamaxi.hpp"
#include "iBstar.hpp"
#include "species_info.hpp"

/**
 * @brief
* 
* Bstar operator where Bstar_s(tor2D,vpar) is defined for each species @f$ s @f$ as 
*  @f$\hatBparstar(r,\theta,\vpar) = \hatB(r,\theta) + 
*     \frac{\sqrt{\hatAs}}{\hatZs}\frac{\hatvGpars}{\hatB} \vecb\cdot\hatvecJ @f$
*/
class BstarTokamAxi : public IBstar
{
public:
    /**
     * @brief The constructor for the BstarEqB class.
     * @param[in] magnetic_field The magnetic field
     */
    BstarTokamAxi(DConstFieldTor2D magnetic_field);

    ~BstarTokamAxi() override = default;

    /**
     * @brief Computes @f$\hatBparstar(r,\theta,\vpar) @f$ at a specific position
     * @param[in] idx_Bstar Index where Bstar is computed.
     * @param[in] magnetic_field The magnetic field used to compute Bstar.
     * @return Value of Bstar at asked position.
     */
    KOKKOS_FUNCTION static double compute_bstar(
            IdxSpTor2DVpar idx_Bstar,
            DConstFieldTor2D magnetic_field)
    {
        IdxSp idx_kinsp(idx_Bstar);
        IdxTor2D idx_tor2D(idx_Bstar);
        IdxVpar idx_vpar(idx_Bstar);
        double Bij = magnetic_field(idx_tor2D);
        double hat_Zs = charge(idx_kinsp);
        double hat_As = mass(idx_kinsp);
        //[TODO:begin] Compute correctly \vecb\cdot\hatvecJ
        double vecb_cdot_vecJ = 0.;
        //[TODO:end]
        CoordVpar const vpars = ddc::coordinate(idx_vpar);
        return Bij + Kokkos::sqrt(hat_As) * vpars * vecb_cdot_vecJ / (hat_Zs * Bij);
    }

    /**
     * @brief Computes @f$\hatBparstar(r,\theta,\vpar) @f$
     * @param[inout] Bstar_s Field containing Bstar_s = Bstar(species, tor2D, vpar).
     * @return A Field containing Bstar(species, tor2D, vpar).
     */
    void operator()(DFieldSpTor2DVpar Bstar_s) const override;
};
