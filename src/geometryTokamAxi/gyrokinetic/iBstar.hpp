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
    DFieldMemTor2D m_magnetic_field;

public:
    IBstar(DConstFieldTor2D magnetic_field)
    : m_magnetic_field(get_idx_range(magnetic_field))
    {   
        ddc::parallel_deepcopy(m_magnetic_field, magnetic_field);
    }

    virtual ~IBstar() = default;

    /**
     * @brief Operator for initialising Bstar(species,r,theta,vpar).
     * @param[in, out] allfequilibrium On input: the uninitialised Bstar.
     *                                 On output: the initialised Bstar.
     * @return The initialised Bstar.
     */
    virtual DFieldSpTor2DVpar operator()(DFieldSpTor2DVpar Bstar) const = 0;
};
