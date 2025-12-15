// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/ddc.hpp>
#include <ddc/kernels/splines.hpp>

#include "ddc_alias_inline_functions.hpp"
#include "ddc_aliases.hpp"
#include "ddc_helper.hpp"
#include "extrapolation_across_the_origin.hpp"
#include "mpilayout.hpp"
#include "non_uniform_interpolation_points.hpp"
#include "polar_bsplines.hpp"
#include "species_info.hpp"
#include "vector_field.hpp"
#include "vector_field_mem.hpp"

/*
 * @file geometry.hpp
 *   4D geometry where : 
 *   - 2D in space defined either in the toroidal system Tor2D $(\rho,\theta)$, 
 *     or in the cylindrical system $(R,Z)$
 *   Attention: for physicist $\theta$ is not the geometrical angle
 *   - 2D in velocity space $(v_\parallel,\mu)$
 */

struct Tor1_cov;
struct Tor2_cov;
struct Tor3_cov;
struct Zeta_cov;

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
using Rho = Tor1;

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
using Theta = Tor2;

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
using Phi = Tor3;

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
using Rho_cov = Tor1_cov;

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
using Theta_cov = Tor2_cov;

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
using Phi_cov = Tor3_cov;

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
    using Dual = R;
};
using R_cov = R;

struct Z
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
    using Dual = Z;
};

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

// CARTESIAN SPACE ------------------------------------------------------------------
/**
 * @brief Define non periodic real X dimension.
 */
struct X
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
    using Dual = X;
};

/**
 * @brief Define non periodic real Y dimension.
 */
struct Y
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
    using Dual = Y;
};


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

// Coord = position of a coordinate in the vector space
using CoordTor1 = Coord<Tor1>;
using CoordTor2 = Coord<Tor2>;
using CoordTor1Tor2 = Coord<Tor1, Tor2>;
using CoordTor2D = Coord<Tor1, Tor2>;
using CoordTor3D = Coord<Tor1, Tor2, Tor3>;
using CoordVpar = Coord<Vpar>;
using CoordMu = Coord<Mu>;

// Splines definition
int constexpr BSDegreeTor1 = 3;
int constexpr BSDegreeTor2 = 3;
int constexpr BSDegreeVpar = 3;
int constexpr BSDegreeMu = 3;

struct BSplinesTor1 : ddc::NonUniformBSplines<Tor1, BSDegreeTor1>
{
};
struct BSplinesTor2 : ddc::NonUniformBSplines<Tor2, BSDegreeTor2>
{
};
struct PolarBSplinesTor1Tor2 : PolarBSplines<BSplinesTor1, BSplinesTor2, 1>
{
};
struct BSplinesVpar : ddc::NonUniformBSplines<Vpar, BSDegreeVpar>
{
};
struct BSplinesMu : ddc::NonUniformBSplines<Mu, BSDegreeMu>
{
};
ddc::BoundCond constexpr SplineTor1Boundary = ddc::BoundCond::GREVILLE;
ddc::BoundCond constexpr SplineTor2Boundary = ddc::BoundCond::PERIODIC;
ddc::BoundCond constexpr SplineVparBoundary = ddc::BoundCond::HERMITE;
ddc::BoundCond constexpr SplineMuBoundary = ddc::BoundCond::HERMITE;

using SplineInterpPointsR = ddcHelper::
        NonUniformInterpolationPoints<BSplinesTor1, SplineTor1Boundary, SplineTor1Boundary>;
using SplineInterpPointsTor2 = ddcHelper::
        NonUniformInterpolationPoints<BSplinesTor2, SplineTor2Boundary, SplineTor2Boundary>;
using SplineInterpPointsVpar = ddcHelper::
        NonUniformInterpolationPoints<BSplinesVpar, SplineVparBoundary, SplineVparBoundary>;
using SplineInterpPointsMu
        = ddcHelper::NonUniformInterpolationPoints<BSplinesMu, SplineMuBoundary, SplineMuBoundary>;

struct GridTor1 : NonUniformGridBase<Tor1>
{
};
struct GridTor2 : NonUniformGridBase<Tor2>
{
};
struct GridTor3 : NonUniformGridBase<Tor3>
{
};
struct GridPhi : UniformGridBase<Phi>
{
};
struct GridVpar : UniformGridBase<Vpar>
{
};
struct GridMu : UniformGridBase<Mu>
{
};

//-----------------------------------------------------
// Define all IdxRange
//  to describe the wole index range (or a sub-index range)
//-----------------------------------------------------
using IdxRangeTor1 = IdxRange<GridTor1>;
using IdxRangeTor2 = IdxRange<GridTor2>;
using IdxRangeTor3 = IdxRange<GridTor3>;
using IdxRangeVpar = IdxRange<GridVpar>;
using IdxRangeMu = IdxRange<GridMu>;
// --- Define the two domain decomposition used for distribution functions
// ---  and deduce all the others are from them
// ---> Two main domain decompositions
using IdxRangeSpV2DTor2D = IdxRange<Species, GridVpar, GridMu, GridTor1, GridTor2>;
using IdxRangeSpTor2DV2D = IdxRange<Species, GridTor1, GridTor2, GridVpar, GridMu>;
// ---> Useful domain decompositions
using IdxRangeV2DTor2D = ddc::remove_dims_of_t<IdxRangeSpV2DTor2D, Species>;
using IdxRangeTor2DV2D = ddc::remove_dims_of_t<IdxRangeSpTor2DV2D, Species>;
using IdxRangeTor2D = ddc::remove_dims_of_t<IdxRangeSpV2DTor2D, Species, GridVpar, GridMu>;
using IdxRangeSpTor2D = ddc::remove_dims_of_t<IdxRangeSpV2DTor2D, GridVpar, GridMu>;
using IdxRangeV2D = ddc::remove_dims_of_t<IdxRangeSpV2DTor2D, Species, GridTor1, GridTor2>;
using IdxRangeSpTor2DVpar = ddc::remove_dims_of_t<IdxRangeSpTor2DV2D, GridMu>;
using IdxRangeTor2DVpar = ddc::remove_dims_of_t<IdxRangeSpTor2DVpar, Species>;
using IdxRangeTor3D = IdxRange<GridTor1, GridTor2, GridTor3>;

//-----------------------------------------------------
// Define for each dimension combinaisons:
//  - Idx = index of the point in the point sampling
//  - IdxStep = number of grid points between points in a sampling
//  - FieldMem
//  - Field
//  - ConstField
//  - FieldMem on host
//-----------------------------------------------------
// ----- Fields on host for Sp -----
template <class ElementType>
using FieldMemSp_host = host_t<FieldMem<ElementType, IdxRangeSp>>;
using DFieldMemSp_host = FieldMemSp_host<double>;

template <class ElementType>
using FieldSp_host = host_t<Field<ElementType, IdxRangeSp>>;
using DFieldSp_host = FieldSp_host<double>;

// ----- Tor1 -----
using IdxTor1 = typename IdxRangeTor1::discrete_element_type;
using IdxStepTor1 = typename IdxRangeTor1::discrete_vector_type;

template <class ElementType>
using FieldMemTor1 = FieldMem<ElementType, IdxRangeTor1>;
using DFieldMemTor1 = FieldMemTor1<double>;

template <class ElementType>
using FieldTor1 = Field<ElementType, IdxRangeTor1>;
using DFieldTor1 = FieldTor1<double>;

template <class ElementType>
using ConstFieldTor1 = ConstField<ElementType, IdxRangeTor1>;
using DConstFieldTor1 = ConstFieldTor1<double>;

template <class ElementType>
using FieldMemTor1_host = host_t<FieldMem<ElementType, IdxRangeTor1>>;
using DFieldMemTor1_host = FieldMemTor1_host<double>;

// ---- Tor2 ----
using IdxTor2 = typename IdxRangeTor2::discrete_element_type;
using IdxStepTor2 = typename IdxRangeTor2::discrete_vector_type;

template <class ElementType>
using FieldMemTor2 = FieldMem<ElementType, IdxRangeTor2>;
using DFieldMemTor2 = FieldMemTor2<double>;

template <class ElementType>
using FieldTor2 = Field<ElementType, IdxRangeTor2>;
using DFieldTor2 = FieldTor2<double>;

template <class ElementType>
using ConstFieldTor2 = ConstField<ElementType, IdxRangeTor2>;
using DConstFieldTor2 = ConstFieldTor2<double>;

// ---- Vpar ----
using IdxVpar = typename IdxRangeVpar::discrete_element_type;
using IdxStepVpar = typename IdxRangeVpar::discrete_vector_type;

template <class ElementType>
using FieldMemVpar = FieldMem<ElementType, IdxRangeVpar>;
using DFieldMemVpar = FieldMemVpar<double>;

template <class ElementType>
using FieldVpar = Field<ElementType, IdxRangeVpar>;
using DFieldVpar = FieldVpar<double>;

template <class ElementType>
using ConstFieldVpar = ConstField<ElementType, IdxRangeVpar>;
using DConstFieldVpar = ConstFieldVpar<double>;

// ---- Mu ----
using IdxMu = typename IdxRangeMu::discrete_element_type;
using IdxStepMu = typename IdxRangeMu::discrete_vector_type;

template <class ElementType>
using FieldMemMu = FieldMem<ElementType, IdxRangeMu>;
using DFieldMemMu = FieldMemMu<double>;

template <class ElementType>
using FieldMu = Field<ElementType, IdxRangeMu>;
using DFieldMu = FieldMu<double>;

template <class ElementType>
using ConstFieldMu = ConstField<ElementType, IdxRangeMu>;
using DConstFieldMu = ConstFieldMu<double>;

// ---- IdxSpV2DTor2D (used for SpV2D distributed and all Tor2D) ---
using IdxSpV2DTor2D = typename IdxRangeSpV2DTor2D::discrete_element_type;
using IdxStepSpV2DTor2D = typename IdxRangeSpV2DTor2D::discrete_vector_type;

template <class ElementType>
using FieldMemSpV2DTor2D = FieldMem<ElementType, IdxRangeSpV2DTor2D>;
using DFieldMemSpV2DTor2D = FieldMemSpV2DTor2D<double>;

template <class ElementType>
using FieldSpV2DTor2D = Field<ElementType, IdxRangeSpV2DTor2D>;
using DFieldSpV2DTor2D = FieldSpV2DTor2D<double>;

template <class ElementType>
using ConstFieldSpV2DTor2D = ConstField<ElementType, IdxRangeSpV2DTor2D>;
using DConstFieldSpV2DTor2D = ConstFieldSpV2DTor2D<double>;

// ---- IdxV2DTor2D (used for V2D distributed and all Tor2D) ---
using IdxV2DTor2D = typename IdxRangeV2DTor2D::discrete_element_type;
using IdxStepV2DTor2D = typename IdxRangeV2DTor2D::discrete_vector_type;

template <class ElementType>
using FieldMemV2DTor2D = FieldMem<ElementType, IdxRangeV2DTor2D>;
using DFieldMemV2DTor2D = FieldMemV2DTor2D<double>;

template <class ElementType>
using FieldV2DTor2D = Field<ElementType, IdxRangeV2DTor2D>;
using DFieldV2DTor2D = FieldV2DTor2D<double>;

template <class ElementType>
using ConstFieldV2DTor2D = ConstField<ElementType, IdxRangeV2DTor2D>;
using DConstFieldV2DTor2D = ConstFieldV2DTor2D<double>;

// ---- IdxSpTor2DV2D (used for SpTor2D distributed and all V2D) ----
using IdxSpTor2DV2D = typename IdxRangeSpTor2DV2D::discrete_element_type;
using IdxStepSpTor2DV2D = typename IdxRangeSpTor2DV2D::discrete_vector_type;

template <class ElementType>
using FieldMemSpTor2DV2D = FieldMem<ElementType, IdxRangeSpTor2DV2D>;
using DFieldMemSpTor2DV2D = FieldMemSpTor2DV2D<double>;

template <class ElementType>
using FieldSpTor2DV2D = Field<ElementType, IdxRangeSpTor2DV2D>;
using DFieldSpTor2DV2D = FieldSpTor2DV2D<double>;

template <class ElementType>
using ConstFieldSpTor2DV2D = ConstField<ElementType, IdxRangeSpTor2DV2D>;
using DConstFieldSpTor2DV2D = ConstFieldSpTor2DV2D<double>;

template <class ElementType>
using FieldMemSpTor2DV2D_host = host_t<FieldMem<ElementType, IdxRangeSpTor2DV2D>>;
using DFieldMemSpTor2DV2D_host = FieldMemSpTor2DV2D_host<double>;

template <class ElementType>
using FieldSpTor2DV2D_host = host_t<Field<ElementType, IdxRangeSpTor2DV2D>>;
using DFieldSpTor2DV2D_host = FieldSpTor2DV2D_host<double>;

template <class ElementType>
using ConstFieldSpTor2DV2D_host = host_t<ConstField<ElementType, IdxRangeSpTor2DV2D>>;
using DConstFieldSpTor2DV2D_host = ConstFieldSpTor2DV2D_host<double>;

// ---- IdxTor2DV2D (used for Tor2D distributed and all V2D) ----
using IdxTor2DV2D = typename IdxRangeTor2DV2D::discrete_element_type;
using IdxStepTor2DV2D = typename IdxRangeTor2DV2D::discrete_vector_type;

template <class ElementType>
using FieldMemTor2DV2D = FieldMem<ElementType, IdxRangeTor2DV2D>;
using DFieldMemTor2DV2D = FieldMemTor2DV2D<double>;

template <class ElementType>
using FieldTor2DV2D = Field<ElementType, IdxRangeTor2DV2D>;
using DFieldTor2DV2D = FieldTor2DV2D<double>;

template <class ElementType>
using ConstFieldTor2DV2D = ConstField<ElementType, IdxRangeTor2DV2D>;
using DConstFieldTor2DV2D = ConstFieldTor2DV2D<double>;

template <class ElementType>
using FieldMemTor2DV2D_host = host_t<FieldMem<ElementType, IdxRangeTor2DV2D>>;
using DFieldMemTor2DV2D_host = FieldMemTor2DV2D_host<double>;

// ---- Tor2D ----
using IdxTor2D = typename IdxRangeTor2D::discrete_element_type;
using IdxStepTor2D = typename IdxRangeTor2D::discrete_vector_type;

template <class ElementType>
using FieldMemTor2D = FieldMem<ElementType, IdxRangeTor2D>;
using DFieldMemTor2D = FieldMemTor2D<double>;

template <class ElementType>
using FieldTor2D = Field<ElementType, IdxRangeTor2D>;
using DFieldTor2D = FieldTor2D<double>;

template <class ElementType>
using ConstFieldTor2D = ConstField<ElementType, IdxRangeTor2D>;
using DConstFieldTor2D = ConstFieldTor2D<double>;

template <class ElementType>
using FieldMemTor2D_host = host_t<FieldMem<ElementType, IdxRangeTor2D>>;
using DFieldMemTor2D_host = FieldMemTor2D_host<double>;

template <class ElementType>
using FieldTor2D_host = host_t<Field<ElementType, IdxRangeTor2D>>;
using DFieldTor2D_host = FieldTor2D_host<double>;

// ---- SpTor2D ----
using IdxSpTor2D = typename IdxRangeSpTor2D::discrete_element_type;
using IdxStepSpTor2D = typename IdxRangeSpTor2D::discrete_vector_type;

template <class ElementType>
using FieldMemSpTor2D = FieldMem<ElementType, IdxRangeSpTor2D>;
using DFieldMemSpTor2D = FieldMemSpTor2D<double>;

template <class ElementType>
using FieldSpTor2D = Field<ElementType, IdxRangeSpTor2D>;
using DFieldSpTor2D = FieldSpTor2D<double>;

template <class ElementType>
using ConstFieldSpTor2D = ConstField<ElementType, IdxRangeSpTor2D>;
using DConstFieldSpTor2D = ConstFieldSpTor2D<double>;

template <class ElementType>
using FieldMemSpTor2D_host = host_t<FieldMem<ElementType, IdxRangeSpTor2D>>;
using DFieldMemSpTor2D_host = FieldMemSpTor2D_host<double>;

template <class ElementType>
using FieldSpTor2D_host = host_t<Field<ElementType, IdxRangeSpTor2D>>;
using DFieldSpTor2D_host = FieldSpTor2D_host<double>;

// ---- IdxV2D ----
using IdxV2D = typename IdxRangeV2D::discrete_element_type;
using IdxStepV2D = typename IdxRangeV2D::discrete_vector_type;

template <class ElementType>
using FieldMemV2D = FieldMem<ElementType, IdxRangeV2D>;
using DFieldMemV2D = FieldMemV2D<double>;

template <class ElementType>
using FieldV2D = Field<ElementType, IdxRangeV2D>;
using DFieldV2D = FieldV2D<double>;

template <class ElementType>
using ConstFieldV2D = ConstField<ElementType, IdxRangeV2D>;
using DConstFieldV2D = ConstFieldV2D<double>;


// ---- IdxSpTor2DVpar = Tor2D distributed and all Vpar (used for Bstar computation) ----
using IdxSpTor2DVpar = typename IdxRangeSpTor2DVpar::discrete_element_type;
using IdxStepSpTor2DVpar = typename IdxRangeSpTor2DVpar::discrete_vector_type;

template <class ElementType>
using FieldMemSpTor2DVpar = FieldMem<ElementType, IdxRangeSpTor2DVpar>;
using DFieldMemSpTor2DVpar = FieldMemSpTor2DVpar<double>;

template <class ElementType>
using FieldSpTor2DVpar = Field<ElementType, IdxRangeSpTor2DVpar>;
using DFieldSpTor2DVpar = FieldSpTor2DVpar<double>;

template <class ElementType>
using ConstFieldSpTor2DVpar = ConstField<ElementType, IdxRangeSpTor2DVpar>;
using DConstFieldSpTor2DVpar = ConstFieldSpTor2DVpar<double>;

// ---- IdxTor2DVpar = Tor2D distributed and all Vpar ----
using IdxTor2DVpar = typename IdxRangeTor2DVpar::discrete_element_type;
using IdxStepTor2DVpar = typename IdxRangeTor2DVpar::discrete_vector_type;

template <class ElementType>
using FieldMemTor2DVpar = FieldMem<ElementType, IdxRangeTor2DVpar>;
using DFieldMemTor2DVpar = FieldMemTor2DVpar<double>;

template <class ElementType>
using FieldTor2DVpar = Field<ElementType, IdxRangeTor2DVpar>;
using DFieldTor2DVpar = FieldTor2DVpar<double>;

template <class ElementType>
using ConstFieldTor2DVpar = ConstField<ElementType, IdxRangeTor2DVpar>;
using DConstFieldTor2DVpar = ConstFieldTor2DVpar<double>;

//-----------------------------------------------------
// Define Vector Field
//-----------------------------------------------------
using VectorIndexSetTor3D = VectorIndexSet<Tor1, Tor2, Tor3>;
using VectorIndexSetTor3D_cov = VectorIndexSet<Tor1_cov, Tor2_cov, Tor3_cov>;

template <class... Dims>
using DVectorFieldMemTor2D_host
        = host_t<VectorFieldMem<double, IdxRangeTor2D, VectorIndexSet<Dims...>>>;

template <class... Dims>
using DVectorFieldTor2D_host = host_t<VectorField<double, IdxRangeTor2D, VectorIndexSet<Dims...>>>;

template <class... Dims>
using DVectorFieldMemTor2D = VectorFieldMem<double, IdxRangeTor2D, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorFieldTor2D = VectorField<double, IdxRangeTor2D, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorConstFieldTor2D = VectorConstField<double, IdxRangeTor2D, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorFieldMemSpTor2DVpar
        = VectorFieldMem<double, IdxRangeSpTor2DVpar, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorFieldSpTor2DVpar = VectorField<double, IdxRangeSpTor2DVpar, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorFieldMemSpTor2DV2D
        = VectorFieldMem<double, IdxRangeSpTor2DV2D, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorFieldSpTor2DV2D = VectorField<double, IdxRangeSpTor2DV2D, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorFieldMemSpV2DTor2D
        = VectorFieldMem<double, IdxRangeSpV2DTor2D, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorFieldSpV2DTor2D = VectorField<double, IdxRangeSpV2DTor2D, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorFieldMemSpTor2DV2D
        = VectorFieldMem<double, IdxRangeSpTor2DV2D, VectorIndexSet<Dims...>>;

template <class... Dims>
using DVectorFieldSpTor2DV2D = VectorField<double, IdxRangeSpTor2DV2D, VectorIndexSet<Dims...>>;

//-----------------------------------------------------
// --> Splines definition
//-----------------------------------------------------
// ---- BSplines ----
using IdxRangeBSTor1 = IdxRange<BSplinesTor1>;
using IdxRangeBSTor2 = IdxRange<BSplinesTor2>;
using IdxRangeBSTor1Tor2 = IdxRange<BSplinesTor1, BSplinesTor2>;

// 2D spline builder and evaluator in Tor2D assuming that:
//  - Tor2D is (Tor1,Tor2)
using SplineTor1Tor2Builder = ddc::SplineBuilder2D<
        Kokkos::DefaultExecutionSpace,
        typename Kokkos::DefaultExecutionSpace::memory_space,
        BSplinesTor1,
        BSplinesTor2,
        GridTor1,
        GridTor2,
        SplineTor1Boundary, // boundary at rho=rhomin
        SplineTor1Boundary, // boundary at rho=rhomax
        SplineTor2Boundary,
        SplineTor2Boundary,
        ddc::SplineSolver::LAPACK>;
using SplineTor1Tor2Evaluator = ddc::SplineEvaluator2D<
        Kokkos::DefaultExecutionSpace,
        typename Kokkos::DefaultExecutionSpace::memory_space,
        BSplinesTor1,
        BSplinesTor2,
        GridTor1,
        GridTor2,
        AcrossTheOriginExtrapolationRule<
                BSplinesTor1,
                BSplinesTor2>, // boundary at rho=rhomin
        ddc::ConstantExtrapolationRule<Tor1, Tor2>, // boundary at rho=rhomax
        ddc::PeriodicExtrapolationRule<Tor2>,
        ddc::PeriodicExtrapolationRule<Tor2>>;
using SplineTor1Tor2Evaluator_host = ddc::SplineEvaluator2D<
        Kokkos::DefaultHostExecutionSpace,
        typename Kokkos::HostSpace,
        BSplinesTor1,
        BSplinesTor2,
        GridTor1,
        GridTor2,
        AcrossTheOriginExtrapolationRule<
                BSplinesTor1,
                BSplinesTor2>, // boundary at rho=rmin
        ddc::ConstantExtrapolationRule<Tor1, Tor2>, // boundary at rho=rhomax
        ddc::PeriodicExtrapolationRule<Tor2>,
        ddc::PeriodicExtrapolationRule<Tor2>>;

using SplineTor1Tor2EvaluatorNullBound = ddc::SplineEvaluator2D<
        Kokkos::DefaultExecutionSpace,
        typename Kokkos::DefaultExecutionSpace::memory_space,
        BSplinesTor1,
        BSplinesTor2,
        GridTor1,
        GridTor2,
        AcrossTheOriginExtrapolationRule<
                BSplinesTor1,
                BSplinesTor2>, // boundary at rho=rhomin
        ddc::NullExtrapolationRule, // boundary at rho=rhomax
        ddc::PeriodicExtrapolationRule<Tor2>,
        ddc::PeriodicExtrapolationRule<Tor2>>;

// 1D spline builder and evaluator in vpar direction
using SplineVparBuilder = ddc::SplineBuilder<
        Kokkos::DefaultExecutionSpace,
        Kokkos::DefaultExecutionSpace::memory_space,
        BSplinesVpar,
        GridVpar,
        SplineVparBoundary,
        SplineVparBoundary,
        ddc::SplineSolver::LAPACK>;
using SplineVparEvaluator = ddc::SplineEvaluator<
        Kokkos::DefaultExecutionSpace,
        Kokkos::DefaultExecutionSpace::memory_space,
        BSplinesVpar,
        GridVpar,
        ddc::ConstantExtrapolationRule<Vpar>,
        ddc::ConstantExtrapolationRule<Vpar>>;

// 1D spline builder and evaluator in mu direction
using SplineMuBuilder = ddc::SplineBuilder<
        Kokkos::DefaultExecutionSpace,
        Kokkos::DefaultExecutionSpace::memory_space,
        BSplinesMu,
        GridMu,
        SplineMuBoundary,
        SplineMuBoundary,
        ddc::SplineSolver::LAPACK>;


// Tor2D spline representation
using IdxRangeBSTor2D = IdxRangeBSTor1Tor2;
using SplineTor2DBuilder = SplineTor1Tor2Builder;
using SplineTor2DEvaluator = SplineTor1Tor2Evaluator;
using SplineTor2DEvaluator_host = SplineTor1Tor2Evaluator_host;
using SplineTor2DEvaluatorNullBound = SplineTor1Tor2EvaluatorNullBound;
using SplineTor2DMem = DFieldMem<IdxRangeBSTor2D>;
using SplineTor2D = DField<IdxRangeBSTor2D>;
using ConstSplineTor2D = DConstField<IdxRangeBSTor2D>;

//-----------------------------------------------------
// --> MPI Layouts
//-----------------------------------------------------
using Tor2DSplit = MPILayout<IdxRangeSpTor2DV2D, GridTor2, GridTor1>;
using V2DSplit = MPILayout<IdxRangeSpV2DTor2D, GridVpar, GridMu>;


//-----------------------------------------------------
// --> Mapping
//-----------------------------------------------------
using Curvilinear2DToRZ = DiscreteToCartesian<R, Z, SplineTor2DEvaluator, Tor1, Tor2>;
