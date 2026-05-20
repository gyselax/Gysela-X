// SPDX-License-Identifier: MIT

#pragma once

#include "geometry_tokamaxi.hpp"
#include "iBstar.hpp"
#include "species_info.hpp"

/// Bstar operator where Bstar_s(tor2D,vpar) = B(tor2D) where Bstar_s is Bstar for each species s
//   and B the magnetic field
class BstarEqB : public IBstar
{
public:
    /**
     * @brief The constructor for the BstarEqB class.
     * @param[in] magnetic_field The magnetic field
     */
    BstarEqB(DConstFieldTor2D magnetic_field);

    ~BstarEqB() override = default;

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
        IdxTor2D idx_tor2D(idx_Bstar);
        return magnetic_field(idx_tor2D);
    }

    /**
     * @brief Initialises Bstar equal to B.
     * @param[out] Field containing Bstar_s = Bstar(species, tor2D, vpar).
     * @return A Field containing Bstar(species, tor2D, vpar).
     */
    void operator()(DFieldSpTor2DVpar Bstar_s) const override;
};
