// SPDX-License-Identifier: MIT

#pragma once

#include "geometry.hpp"

/**
 * @brief An abstract class for initialising bstar (species, r, theta, vpar).
 */
class IBstar
{
public:
    virtual ~IBstar() = default;

    /**
     * @brief Operator for initialising Bstar(species,r,theta,vpar).
     * @param[in, out] allfequilibrium On input: the uninitialised Bstar.
     *                                 On output: the initialised Bstar.
     * @return The initialised Bstar.
     */
    virtual DFieldSpTor2DVpar operator()(DFieldSpTor2DVpar Bstar) const = 0;
};
