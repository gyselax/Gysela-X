// SPDX-License-Identifier: MIT

#pragma once

#include "geometry.hpp"

/**
 * @brief An abstract class for initialising bstar (species, r, theta, vpar).
 */
class IBstar
{
protected:
    // Magnetic field B on the 2D poloidal cross-section in toroidal coordinates
    DConstFieldTor2D m_magnetic_field;

public:
    IBstar(DConstFieldTor2D magnetic_field) : m_magnetic_field(magnetic_field) {}

    virtual ~IBstar() = default;

    /**
     * @param[in] idx_tor2d Index in (tor1, tor2)
     * @return Value of the magnetic field at position idx_tor2d
     */
    KOKKOS_FUNCTION double get_magnetic_field(IdxTor2D idx_tor2d) const
    {
        return m_magnetic_field(idx_tor2d);
    }

    /**
     * @brief Computes @f$\hatBparstar(r,\theta,\vpar) @f$ at a specific position
     * @param[in] idx_Bstar Index where Bstar is computed.
     * @return Value of Bstar at asked position.
     */
    virtual KOKKOS_FUNCTION double operator()(IdxSpTor2DVpar idx_Bstar) const = 0;

    /**
     * @brief Operator for initialising Bstar(species,r,theta,vpar).
     * @param[in, out] Bstar On input: the uninitialised Bstar.
     *                       On output: the initialised Bstar.
     */
    virtual void operator()(DFieldSpTor2DVpar Bstar) const = 0;
};
