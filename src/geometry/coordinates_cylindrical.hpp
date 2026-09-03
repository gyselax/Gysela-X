// SPDX-License-Identifier: MIT
#pragma once

#include "coordinates_cartesian.hpp"
#include "ddc_aliases.hpp"

/**
 * @brief Define the cylindrical coordinate system (R, Z, zeta).
 * Here, R and Z are non periodic, while zeta is periodic.
 * To ensure that the coordinate system is right-handed, 
 * we define @f$\zeta = -varphi@f$ as a contravariant coordinate, 
 * and its covariant counterpart as zeta_cov.
*/
struct R
{
    /**
     * @brief Define periodicity of the dimension.
     * Here, not periodic.
     */
    static bool constexpr PERIODIC = false;

    /// A boolean indicating if dimension describes a covariant coordinate.
    static bool constexpr IS_COVARIANT = true;

    /// A boolean indicating if dimension describes a contravariant coordinate.
    static bool constexpr IS_CONTRAVARIANT = true;

    /// A type-alias mapping to the covariant counterpart.
    /// R is it's own dual as the transformation between R and R_cov is the identity.
    /// Indeed R behaves as a Cartesian coordinate as the choice of angle used to fix
    /// the Cartesian axes is arbitrary.
    using Dual = R;
};
using R_cov = R;

struct Zeta_cov;

struct Zeta
{
    /**
     * @brief Define periodicity of the dimension.
     */
    static bool constexpr PERIODIC = true;

    /// A boolean indicating if dimension describes a covariant coordinate.
    static bool constexpr IS_COVARIANT = false;

    /// A boolean indicating if dimension describes a contravariant coordinate.
    static bool constexpr IS_CONTRAVARIANT = true;

    /// A type-alias mapping to the covariant counterpart.
    using Dual = Zeta_cov;
};

/**
 * @brief Define the covariant form of the first direction of the cylindrical system $(R, Z, \zeta)$
 */
/**
 * @brief Define the covariant form of the third direction of the cylindrical system $(R, Z, \zeta)$
 */
struct Zeta_cov
{
    /**
     * @brief Define periodicity of the dimension.
     * Here, not periodic.
     */
    static bool constexpr PERIODIC = false;

    /// A boolean indicating if dimension describes a covariant coordinate.
    static bool constexpr IS_COVARIANT = true;

    /// A boolean indicating if dimension describes a contravariant coordinate.
    static bool constexpr IS_CONTRAVARIANT = false;

    /// A type-alias mapping to the covariant counterpart.
    using Dual = Zeta;
};

//-----------------------------------------------------
// --> Coordinates
//-----------------------------------------------------
using CoordCyl3D = Coord<R, Z, Zeta>;
