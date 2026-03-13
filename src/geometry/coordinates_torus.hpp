// SPDX-License-Identifier: MIT
#pragma once

#include "ddc_aliases.hpp"
#include "vector_field.hpp"

struct Tor1_cov;
struct Tor2_cov;
struct Tor3_cov;

/**
 * @brief Define first direction of the toroidal system $(\rho, \theta, \varphi)$
 */
struct Tor1
{
    /**
     * @brief Define periodicity of the dimension.
     * Here, not periodic.
     */
    static bool constexpr PERIODIC = false;

    /// A boolean indicating if dimension describes a covariant coordinate.
    static bool constexpr IS_COVARIANT = false;

    /// A boolean indicating if dimension describes a contravariant coordinate.
    static bool constexpr IS_CONTRAVARIANT = true;

    /// A type-alias mapping to the covariant counterpart.
    using Dual = Tor1_cov;
};

/**
 * @brief Define the second direction of the toroidal system $(\rho, \theta, \varphi)$ that is periodic.
 */
struct Tor2
{
    /**
     * @brief Define periodicity of the dimension.
     * Here, periodic.
     */
    static bool constexpr PERIODIC = true;

    /// A boolean indicating if dimension describes a covariant coordinate.
    static bool constexpr IS_COVARIANT = false;

    /// A boolean indicating if dimension describes a contravariant coordinate.
    static bool constexpr IS_CONTRAVARIANT = true;

    /// A type-alias mapping to the covariant counterpart.
    using Dual = Tor2_cov;
};

/**
 * @brief Define the third direction of the toroidal system $(\rho,\theta, \varphi)$ that is periodic.
 */
struct Tor3
{
    /**
     * @brief Define periodicity of the dimension.
     * Here, periodic.
     */
    static bool constexpr PERIODIC = true;

    /// A boolean indicating if dimension describes a covariant coordinate.
    static bool constexpr IS_COVARIANT = false;

    /// A boolean indicating if dimension describes a contravariant coordinate.
    static bool constexpr IS_CONTRAVARIANT = true;

    /// A type-alias mapping to the covariant counterpart.
    using Dual = Tor3_cov;
};

/**
 * @brief Define the covariant form of the first direction of the toroidal system $(\rho, \theta, \varphi)$
 */
struct Tor1_cov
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
    using Dual = Tor1;
};

/**
 * @brief Define the covariant form of the second direction of the toroidal system $(\rho, \theta, \varphi)$ that is periodic.
 */
struct Tor2_cov
{
    /**
     * @brief Define periodicity of the dimension.
     * Here, periodic.
     */
    static bool constexpr PERIODIC = true;

    /// A boolean indicating if dimension describes a covariant coordinate.
    static bool constexpr IS_COVARIANT = true;

    /// A boolean indicating if dimension describes a contravariant coordinate.
    static bool constexpr IS_CONTRAVARIANT = false;

    /// A type-alias mapping to the covariant counterpart.
    using Dual = Tor2;
};

/**
 * @brief Define the covariant form of the third direction of the toroidal system $(\rho, \theta, \varphi)$ that is periodic.
 */
struct Tor3_cov
{
    /**
     * @brief Define periodicity of the dimension.
     * Here, periodic.
     */
    static bool constexpr PERIODIC = true;

    /// A boolean indicating if dimension describes a covariant coordinate.
    static bool constexpr IS_COVARIANT = true;

    /// A boolean indicating if dimension describes a contravariant coordinate.
    static bool constexpr IS_CONTRAVARIANT = false;

    /// A type-alias mapping to the covariant counterpart.
    using Dual = Tor3;
};

//-----------------------------------------------------
// --> Coordinates
//-----------------------------------------------------

using CoordTor1 = Coord<Tor1>;
using CoordTor2 = Coord<Tor2>;
using CoordTor1Tor2 = Coord<Tor1, Tor2>;
using CoordTor2D = Coord<Tor1, Tor2>;
using CoordTor3D = Coord<Tor1, Tor2, Tor3>;

//-----------------------------------------------------
// Define Vector Field bases
//-----------------------------------------------------

using Tor3DBasis = VectorIndexSet<Tor1, Tor2, Tor3>;
using Tor3DBasis_cov = get_covariant_dims_t<Tor3DBasis>;
