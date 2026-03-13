// SPDX-License-Identifier: MIT
#pragma once

#include "ddc_aliases.hpp"

// VELOCITY SPACE ------------------------------------------------------------------
/**
 * @brief Define non periodic parallel velocity @f$v_\parallel@f$.
 */
struct Vpar
{
    /**
     * The periodicity of the parallel velocity.
     * This is a compile time constant which allows the code to avoid
     * unnecessary if conditions.
     */
    static bool constexpr PERIODIC = false;
};
/**
 * @brief Define non periodic magnetic momentum @f$\mu@f$.
 */
struct Mu
{
    /**
     * The periodicity of the magnetic momentum.
     * This is a compile time constant which allows the code to avoid
     * unnecessary if conditions.
     */
    static bool constexpr PERIODIC = false;
};

//-----------------------------------------------------
// --> Coordinates
//-----------------------------------------------------
using CoordVpar = Coord<Vpar>;
using CoordMu = Coord<Mu>;
