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
/**
 * This corresponds to the inverse mapping of the transformation from pseudo-cylindrical to 
 * cartesian coordinates defined as
 * 
 * @f$ x(R, Z, \zeta) = R \cos(\zeta), @f$
 * @f$ y(R, Z, \zeta) = -R \sin(\zeta), @f$
 * @f$ z(R, Z, \zeta) = z. @f$
*/
template <class R, class Z, class Zeta, class X, class Y>
class PseudocylindricalToCartesian;



/**
 * @brief A class for describing pseudo-cylindrical to cartesian transformation.
 *
 * Then, the mapping @f$ (x,y,z) \mapsto (R,Z,\zeta) @f$ is defined as follow :
 *
 * @f$ R(x,y,z) = \sqrt{x^2+y^2} ,@f$
 *
 * @f$ Z(x,y,z) = z @f$
 * 
 * @f$ \zeta(x,y,z) = atan2(\frac{-y}{x}) .@f$
 *
 * It and its Jacobian matrix are invertible everywhere except for @f$ R = 0 @f$.
 *
 * The Jacobian matrix coefficients are defined as follow
 *
 * @f$ J^R_{\;x}(x,y,z)  = \frac{\partial R}{\partial x} = \frac{x}{\sqrt{x^2+y^2}} = \cos(\zeta)  @f$
 *
 * @f$ J^R_{\;y}(x,y,z)  = \frac{\partial R}{\partial y} =\frac{y}{\sqrt{x^2+y^2}} = -\sin(\zeta)  @f$
 *
 * @f$ J^R_{\;z}(x,y,z)  = \frac{\partial R}{\partial z} = 0 @f$
 *
 * @f$ J^Z_{\;x}(x,y,z)  = \frac{\partial Z}{\partial x} = 0  @f$
 *
 * @f$ J^Z_{\;y}(x,y,z)  = \frac{\partial Z}{\partial y} = 0  @f$
 *
 * @f$ J^Z_{\;z}(x,y,z)  = \frac{\partial Z}{\partial z} = 1  @f$
 *
 * @f$ J^{\zeta}_{\;x}(x,y,z)  = \frac{\partial \zeta}{\partial x} =  \frac{y}{x^2+y^2} = -\frac{\sin(\zeta)}{R}  @f$
 *
 * @f$ J^{\zeta}_{\;y}(x,y,z)  =  \frac{\partial \zeta}{\partial y} = -\frac{x}{x^2+y^2} = -\frac{\cos(\zeta)}{R}  @f$
 *
 * @f$ J^{\zeta}_{\;z}(x,y,z)  =  \frac{\partial \zeta}{\partial z} = 0  @f$
 *
 * and the matrix determinant: @f$ det(J) = \frac{1}{\sqrt{x^2+y^2}} = \frac{1}{R}@f$.
 *
 */
template <class X, class Y, class Z, class R, class Zeta>
class CartesianToPseudocylindrical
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
    using CoordArg = Coord<X, Y, Z>;
    /// The type of the result of the function described by this mapping
    using CoordResult = Coord<R, Z, Zeta>;
    /// The type of the coordinate that can be used to evaluate the Jacobian of this mapping
    using CoordJacobian = CoordArg;

    /// @brief The covariant form of the first Cartesian coordinate.
    using X_cov = typename X::Dual;
    /// @brief The covariant form of the second Cartesian coordinate.
    using Y_cov = typename Y::Dual;
    /// @brief The covariant form of the third Cartesian coordinate and the longitudinal of cylindrical coordinate.
    using Z_cov = typename Z::Dual;
    /// @brief The covariant form of the radial cylindrical coordinate.
    using R_cov = typename R::Dual;
    /// @brief The covariant form of the angular cylindrical coordinate.
    using Zeta_cov = typename Zeta::Dual;

public:
    CartesianToPseudocylindrical() = default;

    /**
     * @brief Instantiate a CartesianToPseudocylindrical from another CartesianToPseudocylindrical (lvalue).
     *
     * @param[in] other
     * 		CartesianToPseudocylindrical mapping used to instantiate the new one.
     */
    KOKKOS_FUNCTION CartesianToPseudocylindrical(CartesianToPseudocylindrical const& other) {}

    /**
     * @brief Instantiate a CartesianToPseudocylindrical from another temporary CartesianToPseudocylindrical (rvalue).
     *
     * @param[in] x
     * 		CartesianToPseudocylindrical mapping used to instantiate the new one.
     */
    CartesianToPseudocylindrical(CartesianToPseudocylindrical&& x) = default;

    ~CartesianToPseudocylindrical() = default;

    /**
     * @brief Assign a CartesianToPseudocylindrical from another CartesianToPseudocylindrical (lvalue).
     *
     * @param[in] x
     * 		CartesianToPseudocylindrical mapping used to assign.
     *
     * @return The CartesianToPseudocylindrical assigned.
     */
    CartesianToPseudocylindrical& operator=(CartesianToPseudocylindrical const& x) = default;

    /**
     * @brief Assign a CartesianToPseudocylindrical from another temporary CartesianToPseudocylindrical (rvalue).
     *
     * @param[in] x
     * 		CartesianToPseudocylindrical mapping used to assign.
     *
     * @return The CartesianToPseudocylindrical assigned.
     */
    CartesianToPseudocylindrical& operator=(CartesianToPseudocylindrical&& x) = default;

    /**
     * @brief Convert the coordinate (x,y,z) to the equivalent @f$ (R, Z, \zeta) @f$ coordinate.
     *
     * @param[in] coord The coordinate to be converted.
     *
     * @return The equivalent coordinate.
     */
    KOKKOS_FUNCTION CoordResult operator()(CoordArg const& coord) const
    {
        const double x = ddc::get<X>(coord);
        const double y = ddc::get<Y>(coord);
        Coord<R> varR(Kokkos::sqrt(x * x + y * y));
        const double zeta_pi_to_pi(Kokkos::atan2(-y, x));
        Coord<Zeta> varZeta(zeta_pi_to_pi + 2 * M_PI * (zeta_pi_to_pi < 0));

        return CoordResult(varR, ddc::select<Z>(coord), varZeta);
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
        const double x = ddc::get<X>(coord);
        const double y = ddc::get<Y>(coord);
        return 1. / Kokkos::sqrt(x * x + y * y);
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
    KOKKOS_FUNCTION DTensor<VectorIndexSet<R, Z, Zeta>, VectorIndexSet<X_cov, Y_cov, Z_cov>>
    jacobian_matrix(CoordArg const& coord) const
    {
        const double x = ddc::get<X>(coord);
        const double y = ddc::get<Y>(coord);
        const double sum_x2_y2 = x * x + y * y;
        const double sqrt_sum_x2_y2 = Kokkos::sqrt(sum_x2_y2);

        DTensor<VectorIndexSet<R, Z, Zeta>, VectorIndexSet<X_cov, Y_cov, Z_cov>> matrix;
        ddcHelper::get<R, X_cov>(matrix) = x / sqrt_sum_x2_y2;
        ddcHelper::get<R, Y_cov>(matrix) = y / sqrt_sum_x2_y2;
        ddcHelper::get<R, Z_cov>(matrix) = 0;
        ddcHelper::get<Z, X_cov>(matrix) = 0;
        ddcHelper::get<Z, Y_cov>(matrix) = 0;
        ddcHelper::get<Z, Z_cov>(matrix) = 1;
        ddcHelper::get<Zeta, X_cov>(matrix) = y / sum_x2_y2;
        ddcHelper::get<Zeta, Y_cov>(matrix) = -x / sum_x2_y2;
        ddcHelper::get<Zeta, Z_cov>(matrix) = 0;

        return matrix;
    }


    /**
     * @brief Compute the (i,j) coefficient of the Jacobian matrix.
     *
     * Be careful because not all mappings are invertible, especially at the centre point.
     *
     * @param[in] coord
     *              The coordinate where we evaluate the inverse Jacobian matrix.
     *
     * @return A double with the value of the (i,j) coefficient of the inverse Jacobian matrix.
     */
    template <class IndexTag1, class IndexTag2>
    KOKKOS_FUNCTION double jacobian_component(CoordArg const& coord) const
    {
        static_assert(ddc::in_tags_v<IndexTag1, VectorIndexSet<X, Y>>);
        static_assert(ddc::in_tags_v<IndexTag2, VectorIndexSet<R_cov, Zeta_cov>>);
        static_assert(ddc::in_tags_v<IndexTag1, VectorIndexSet<R, Z, Zeta>>);
        static_assert(ddc::in_tags_v<IndexTag2, VectorIndexSet<X_cov, Y_cov, Z_cov>>);

        const double x = ddc::get<X>(coord);
        const double y = ddc::get<Y>(coord);
        const double sum_x2_y2 = x * x + y * y;
        const double sqrt_sum_x2_y2 = Kokkos::sqrt(sum_x2_y2);

        if constexpr (std::is_same_v<IndexTag1, X> && std::is_same_v<IndexTag2, R_cov>) {
            // Component (1,1), i.e dR/dx
            return x / sqrt_sum_x2_y2;
        } else if constexpr (std::is_same_v<IndexTag1, Y> && std::is_same_v<IndexTag2, R_cov>) {
            // Component (2,1), i.e dR/dy
            return y / sqrt_sum_x2_y2;
        } else if constexpr (std::is_same_v<IndexTag1, X> && std::is_same_v<IndexTag2, Zeta_cov>) {
            // Component (3,1), i.e dzeta/dx
            return y / sum_x2_y2;
        } else if constexpr (std::is_same_v<IndexTag1, Y> && std::is_same_v<IndexTag2, Zeta_cov>) {
            // Component (3,2), i.e dzeta/dy
            return -x / sum_x2_y2;
        } else if constexpr (std::is_same_v<IndexTag1, Z> && std::is_same_v<IndexTag2, Z_cov>) {
            return 1;
        } else {
            return 0;
        }
    }

    /**
     * @brief Get the inverse mapping.
     *
     * @return The inverse mapping.
     */
    PseudocylindricalToCartesian<R, Z, Zeta, X, Y> get_inverse_mapping() const
    {
        return PseudocylindricalToCartesian<R, Z, Zeta, X, Y>();
    }
};
