// SPDX-License-Identifier: MIT
#pragma once

#include <cassert>
#include <cmath>

#include <ddc/ddc.hpp>

#include "coord_transformation_tools.hpp"
#include "ddc_aliases.hpp"
#include "tensor.hpp"
#include "view.hpp"

// Pre-declaration of analytical inverse
template <class X, class Y, class Z, class R, class Zeta>
class CartesianToPseudocylindrical;


/**
 * @brief A class for describing the pseudo-cylindrical 3D mapping.
 * 
 * Let us consider the cylindrical coordinate system @f$ (R, \varphi, Z) @f$, 
 *  with R the major radius (radial distance from the toroidal axis), 
 *  @f$ \varphi @f$ the azimuthal angle and Z the vertical coordinate. 
 * Then, the transformation from cylindrical coordinates to cartesian coordinates is given by: 
 * 
 * @f$ x = R \cos(\varphi), @f$
 *
 * @f$ y = R \sin(\varphi), @f$
 *
 * @f$ z = Z. @f$
 * 
 * Let us defined the pseudo-cylindrical coordinates as @f$ (R, Z, \zeta) @f$
 * with @f$ \zeta=-\varphi @f$@f$.
 *
 * Then the mapping @f$ (R, Z, \zeta)\mapsto (x,y,z) @f$ can be deduced from the 
 * previous cylindrical to cartesian transformation as follow :
 *
 * @f$ x(R, Z, \zeta) = R \cos(-\zeta) = R \cos(\zeta), @f$
 *
 * @f$ y(R, Z, \zeta) = R \sin(-\zeta) = -R \sin(\zeta), @f$
 *
 * @f$ z(R, Z, \zeta) = z. @f$
 *
 * It and its Jacobian matrix are invertible everywhere except for @f$ R = 0 @f$.
 *
 * The Jacobian matrix coefficients are defined as follow
 *
 * @f$ J^x_{\;R}(R, Z, \zeta) = \frac{\partial x}{\partial R} = \cos(\zeta) @f$
 *
 * @f$ J^x_{\;Z}(R, Z, \zeta) = \frac{\partial x}{\partial Z} =  0 @f$
 *
 * @f$ J^x_{\;\zeta}(R, Z, \zeta) = \frac{\partial x}{\partial \zeta} = - R \sin(\zeta) @f$
 *
 * @f$ J^y_{\;R}(R, Z, \zeta) = \frac{\partial y}{\partial R} = -\sin(\zeta) @f$
 *
 * @f$ J^y_{\;Z}(R, Z, \zeta) = \frac{\partial y}{\partial Z} = 0 @f$
 *
 * @f$ J^y_{\;\zeta}(R, Z, \zeta) = \frac{\partial y}{\partial \zeta} =  -R \cos(\zeta) @f$
 *
 * @f$ J^z_{\;R}(R, Z, \zeta) = \frac{\partial z}{\partial R} =  0 @f$
 *
 * @f$ J^z_{\;Z}(R, Z, \zeta) = \frac{\partial z}{\partial Z} = 1 @f$
 *
 * @f$ J^z_{\;\zeta}(R, Z, \zeta) = \frac{\partial z}{\partial \zeta} = 0 @f$
 *
 * and the matrix determinant: @f$ \det(J) = R @f$.
 *
 */
template <class R, class Z, class Zeta, class X, class Y>
class PseudocylindricalToCartesian
{
public:
    /// @brief Indicate the first Cartesian coordinate.
    using cartesian_tag_x = X;
    /// @brief Indicate the second Cartesian coordinate.
    using cartesian_tag_y = Y;
    /// @brief Indicate the second Cartesian coordinate.
    using cartesian_tag_z = Z;
    /// @brief Indicate the radial cylindrical coordinate.
    using cylindrical_tag_R = R;
    /// @brief Indicate the longitudinal cylindrical coordinate.
    using cylindrical_tag_Z = Z;
    /// @brief Indicate the angular cylindrical coordinate.
    using cylindrical_tag_Zeta = Zeta;

    /// The type of the argument of the function described by this mapping
    using CoordArg = Coord<R, Z, Zeta>;
    /// The type of the result of the function described by this mapping
    using CoordResult = Coord<X, Y, Z>;
    /// The type of the coordinate that can be used to evaluate the Jacobian of this mapping
    using CoordJacobian = CoordArg;

    /// @brief The covariant form of the first Cartesian coordinate.
    using X_cov = typename X::Dual;
    /// @brief The covariant form of the second Cartesian coordinate.
    using Y_cov = typename Y::Dual;
    /// @brief The covariant form of the third Cartesian coordinate and the longitudinal cylindrical coordinate.
    using Z_cov = typename Z::Dual;
    /// @brief The covariant form of the radial cylindrical coordinate.
    using R_cov = typename R::Dual;
    /// @brief The covariant form of the angular cylindrical coordinate.
    using Zeta_cov = typename Zeta::Dual;

public:
    PseudocylindricalToCartesian() = default;

    /**
     * @brief Instantiate a PseudocylindricalToCartesian from another PseudocylindricalToCartesian (lvalue).
     *
     * @param[in] other
     * 		PseudocylindricalToCartesian mapping used to instantiate the new one.
     */
    KOKKOS_FUNCTION PseudocylindricalToCartesian(PseudocylindricalToCartesian const& other) {}

    /**
     * @brief Instantiate a PseudocylindricalToCartesian from another temporary PseudocylindricalToCartesian (rvalue).
     *
     * @param[in] x
     * 		PseudocylindricalToCartesian mapping used to instantiate the new one.
     */
    PseudocylindricalToCartesian(PseudocylindricalToCartesian&& x) = default;

    ~PseudocylindricalToCartesian() = default;

    /**
     * @brief Assign a PseudocylindricalToCartesian from another PseudocylindricalToCartesian (lvalue).
     *
     * @param[in] x
     * 		PseudocylindricalToCartesian mapping used to assign.
     *
     * @return The PseudocylindricalToCartesian assigned.
     */
    PseudocylindricalToCartesian& operator=(PseudocylindricalToCartesian const& x) = default;

    /**
     * @brief Assign a PseudocylindricalToCartesian from another temporary PseudocylindricalToCartesian (rvalue).
     *
     * @param[in] x
     * 		PseudocylindricalToCartesian mapping used to assign.
     *
     * @return The PseudocylindricalToCartesian assigned.
     */
    PseudocylindricalToCartesian& operator=(PseudocylindricalToCartesian&& x) = default;

    /**
     * @brief Get the O-point in Cartesian coordinates.
     *
     * Get the O-point of this mapping in Cartesian coordinates. This is (0,0) for the
     * cylindrical coordinates.
     *
     * @return The O-point.
     */
    KOKKOS_INLINE_FUNCTION Coord<X, Y> o_point() const
    {
        return Coord<X, Y>(0.0, 0.0);
    }

    /**
     * @brief Convert the @f$ (R, Z, \zeta) @f$ coordinate to the equivalent (x,y,z) coordinate.
     *
     * @param[in] coord The coordinate to be converted.
     *
     * @return The equivalent coordinate.
     */
    KOKKOS_FUNCTION CoordResult operator()(CoordArg const& coord) const
    {
        const double varR = ddc::get<R>(coord);
        const double varZeta = ddc::get<Zeta>(coord);
        Coord<X> x(varR * Kokkos::cos(varZeta));
        Coord<Y> y(-varR * Kokkos::sin(varZeta));
        return CoordResult(x, y, ddc::select<Z>(coord));
    }

    /**
     * @brief Compute the Jacobian, the determinant of the Jacobian matrix of the mapping.
     *
     * @param[in] coord
     *          The coordinate where we evaluate the Jacobian.
     *
     * @return A double with the value of the determinant of the Jacobian matrix.
     */
    KOKKOS_FUNCTION double jacobian(CoordArg const& coord) const
    {
        return varR = ddc::get<R>(coord);
    }

    /**
     * @brief Compute full Jacobian matrix.
     *
     * For some computations, we need the complete Jacobian matrix or just the
     * coefficients.
     * The coefficients can be given independently with the function jacobian_component.
     *
     * @param[in] coord
     * 				The coordinate where we evaluate the Jacobian matrix.
     * @return The Jacobian matrix.
     */
    KOKKOS_FUNCTION DTensor<VectorIndexSet<X, Y, Z>, VectorIndexSet<R_cov, Z_cov, Zeta_cov>>
    jacobian_matrix(CoordArg const& coord) const
    {
        const double varR = ddc::get<R>(coord);
        const double varZeta = ddc::get<Zeta>(coord);
        DTensor<VectorIndexSet<X, Y, Z>, VectorIndexSet<R_cov, Z_cov, Zeta_cov>> jacobian_matrix;
        ddcHelper::get<X, R_cov>(jacobian_matrix) = Kokkos::cos(varZeta);
        ddcHelper::get<X, Z_cov>(jacobian_matrix) = 0;
        ddcHelper::get<X, Zeta_cov>(jacobian_matrix) = -varR * Kokkos::sin(varZeta);
        ddcHelper::get<Y, R_cov>(jacobian_matrix) = -Kokkos::sin(varZeta);
        ddcHelper::get<Y, Z_cov>(jacobian_matrix) = 0;
        ddcHelper::get<Y, Zeta_cov>(jacobian_matrix) = -varR * Kokkos::cos(varZeta);
        ddcHelper::get<Z, R_cov>(jacobian_matrix) = 0;
        ddcHelper::get<Z, Z_cov>(jacobian_matrix) = 1;
        ddcHelper::get<Z, Zeta_cov>(jacobian_matrix) = 0;
        return jacobian_matrix;
    }

    /**
     * @brief Compute the (i,j) coefficient of the Jacobian matrix.
     * 
     * @param[in] coord
     *              The coordinate where we evaluate the Jacobian matrix.
     *
     * @return A double with the value of the (i,j) coefficient of the Jacobian matrix.
     */
    template <class IndexTag1, class IndexTag2>
    KOKKOS_FUNCTION double jacobian_component(CoordArg const& coord) const
    {
        static_assert(ddc::in_tags_v<IndexTag1, VectorIndexSet<X, Y, Z>>);
        static_assert(ddc::in_tags_v<IndexTag2, VectorIndexSet<R_cov, Z_cov, Zeta_cov>>);

        const double varR = ddc::get<R>(coord);
        const double varZeta = ddc::get<Zeta>(coord);

        if constexpr (std::is_same_v<IndexTag1, X> && std::is_same_v<IndexTag2, R_cov>) {
            //Compute the (1,1) coefficient of the Jacobian matrix, i.e J^x_R = dx/dR.
            return Kokkos::cos(varZeta);
        } else if constexpr (std::is_same_v<IndexTag1, X> && std::is_same_v<IndexTag2, Zeta_cov>) {
            //Compute the (1,3) coefficient of the Jacobian matrix, i.e J^x_Zeta = dx/dzeta.
            return -varR * Kokkos::sin(varZeta);
        } else if constexpr (std::is_same_v<IndexTag1, Y> && std::is_same_v<IndexTag2, R_cov>) {
            //Compute the (2,1) coefficient of the Jacobian matrix, i.e J^y_R = dy/dR.
            return -Kokkos::sin(varZeta);
        } else if constexpr (std::is_same_v<IndexTag1, Y> && std::is_same_v<IndexTag2, Zeta_cov>) {
            //Compute the (2,3) coefficient of the Jacobian matrix, i.e J^y_Zeta = dy/dzeta
            return -varR * Kokkos::cos(varZeta);
        } else if constexpr (std::is_same_v<IndexTag1, Z> && std::is_same_v<IndexTag2, Z_cov>) {
            //Compute the (3,2) coefficient of the Jacobian matrix, i.e J^z_Zeta = dz/dZ
            return 1;
        } else {
            return 0;
        }
    }


    /**
     * @brief Compute full inverse Jacobian matrix.
     *
     * For some computations, we need the complete inverse Jacobian matrix or just the
     * coefficients.
     * The coefficients can be given independently with the function inv_jacobian_component.
     *
     * @param[in] coord
     * 				The coordinate where we evaluate the Jacobian matrix.
     * @return The inverse Jacobian matrix.
     */
    KOKKOS_FUNCTION DTensor<VectorIndexSet<R, Z, Zeta>, VectorIndexSet<X_cov, Y_cov, Z_cov>>
    inv_jacobian_matrix(CoordArg const& coord) const
    {
        const double varR = ddc::get<R>(coord);
        const double varZeta = ddc::get<Zeta>(coord);
        assert(fabs(varR) >= 1e-15);

        DTensor<VectorIndexSet<R, Z, Zeta>, VectorIndexSet<X_cov, Y_cov, Z_cov>> matrix(0);
        ddcHelper::get<R, X_cov>(matrix) = Kokkos::cos(varZeta);
        ddcHelper::get<R, Y_cov>(matrix) = -Kokkos::sin(varZeta);
        ddcHelper::get<Z, Z_cov>(matrix) = 1;
        ddcHelper::get<Zeta, X_cov>(matrix) = -Kokkos::sin(varZeta) / varR;
        ddcHelper::get<Zeta, Y_cov>(matrix) = -Kokkos::cos(varZeta) / varR;
        return matrix;
    }


    /**
     * @brief Compute the (i,j) coefficient of the inverse Jacobian matrix.
     *
     * Be careful because not all mappings are invertible, especially at the centre point.
     *
     * @param[in] coord
     *              The coordinate where we evaluate the inverse Jacobian matrix.
     *
     * @return A double with the value of the (i,j) coefficient of the inverse Jacobian matrix.
     */
    template <class IndexTag1, class IndexTag2>
    KOKKOS_FUNCTION double inv_jacobian_component(CoordArg const& coord) const
    {
        static_assert(ddc::in_tags_v<IndexTag1, VectorIndexSet<R, Z, Zeta>>);
        static_assert(ddc::in_tags_v<IndexTag2, VectorIndexSet<X_cov, Y_cov, Z_cov>>);

        const double varR = ddc::get<R>(coord);
        assert(fabs(varR) >= 1e-15);
        const double varZeta = ddc::get<Zeta>(coord);
        double inv_Jij = 0;

        if constexpr (std::is_same_v<IndexTag1, R> && std::is_same_v<IndexTag2, X_cov>) {
            //Compute the (1,1) coefficient of the inverse Jacobian matrix.
            inv_Jij = Kokkos::cos(varZeta);
        } else if constexpr (std::is_same_v<IndexTag1, R> && std::is_same_v<IndexTag2, Y_cov>) {
            //Compute the (1,2) coefficient of the inverse Jacobian matrix.
            inv_Jij = -Kokkos::sin(varZeta);
        } else if constexpr (std::is_same_v<IndexTag1, Z> && std::is_same_v<IndexTag2, Z_cov>) {
            //Compute the (2,3) coefficient of the inverse Jacobian matrix.
            inv_Jij = 1;
        } else if constexpr (std::is_same_v<IndexTag1, Zeta> && std::is_same_v<IndexTag2, X_cov>) {
            //Compute the (3,1) coefficient of the inverse Jacobian matrix.
            inv_Jij = -Kokkos::sin(varZeta) / varR;
        } else if constexpr (std::is_same_v<IndexTag1, Zeta> && std::is_same_v<IndexTag2, Y_cov>) {
            //Compute the (3,2) coefficient of the inverse Jacobian matrix.
            inv_Jij = -Kokkos::cos(varZeta) / varR;
        }
        return inv_Jij;
    }


    /**
     * @brief Get the inverse mapping.
     *
     * @return The inverse mapping.
     */
    CartesianToPseudocylindrical<X, Y, Z, R, Zeta> get_inverse_mapping() const
    {
        return CartesianToPseudocylindrical<X, Y, Z, R, Zeta>();
    }
};

namespace mapping_detail {
template <class X, class Y, class Z, class R, class Zeta, class ExecSpace>
struct MappingAccessibility<ExecSpace, PseudocylindricalToCartesian<R, Z, Zeta, X, Y>>
    : std::true_type
{
};

template <class X, class Y, class Z, class R, class Zeta>
struct SingularOPointInvJacobian<PseudocylindricalToCartesian<R, Z, Zeta, X, Y>> : std::true_type
{
};

} // namespace mapping_detail
