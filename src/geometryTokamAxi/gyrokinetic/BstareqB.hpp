// SPDX-License-Identifier: MIT

#pragma once

#include "geometry.hpp"
#include "iBstar.hpp"
#include "species_info.hpp"

/// Bstar operator where Bstar_s(tor2D,vpar) = B(tor2D) where Bstar_s is Bstar for each species s
//   and B the magnetic field
class BstarEqB : public IBstar
{
private:
    // Magnetic field B on the 2D poloidal cross-section in toroidal coordinates
    DFieldMemTor2D m_magnetic_field;

public:
    /**
     * @brief The constructor for the BstarEqB class.
     * @param[in] magnetic_field The magnetic field
     */
    BstarEqB(DFieldTor2D const magnetic_field);

    ~BstarEqB() override = default;

    /**
     * @brief Initialises Bstar equal to B.
     * @param[out] Field containing Bstar_s = Bstar(species, tor2D, vpar).
     * @return A Field containing Bstar(species, tor2D, vpar).
     */
    DFieldSpTor2DVpar operator()(DFieldSpTor2DVpar Bstar_s) const override;
};
