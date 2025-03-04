// SPDX-License-Identifier: MIT

#pragma once

#include "geometry.hpp"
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
private:
    // Magnetic field B on the 2D poloidal cross-section in toroidal coordinates
    DFieldMemTor2D m_magnetic_field;

public:
    /**
     * @brief The constructor for the BstarEqB class.
     * @param[in] magnetic_field The magnetic field
     */
    BstarTokamAxi(DFieldTor2D magnetic_field);

    ~BstarTokamAxi() override = default;

    /**
     * @brief Initialises Bstar equal to B.
     * @param[out] Field containing Bstar_s = Bstar(species, tor2D, vpar).
     * @return A Field containing Bstar(species, tor2D, vpar).
     */
    DFieldSpTor2DVpar operator()(DFieldSpTor2DVpar Bstar_s) const override;
};
