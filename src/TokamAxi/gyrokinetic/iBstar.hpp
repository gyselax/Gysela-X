// SPDX-License-Identifier: MIT

#pragma once

#include "geometry_tokamaxi.hpp"

/**
 * @brief An abstract class for initialising bstar (species, r, theta, vpar).
 */
class IBstar
{
public:
    /// The index range on which Bstar is defined (ddc name used for interchangability with Field).
    using discrete_domain_type = IdxRangeSpTor2DVpar;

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
     * @brief Operator for initialising Bstar(species,r,theta,vpar).
     * @param[in, out] Bstar On input: the uninitialised Bstar.
     *                       On output: the initialised Bstar.
     */
    virtual void operator()(DFieldSpTor2DVpar Bstar) const = 0;
};
