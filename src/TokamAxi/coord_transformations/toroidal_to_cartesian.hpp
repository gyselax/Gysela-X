// SPDX-License-Identifier: MIT
#pragma once

#include "circular_to_cartesian.hpp"
#include "discrete_to_cartesian.hpp"
#include "inverse_jacobian_matrix.hpp"
#include "tensor.hpp"

/**
 * @brief A class describing the 3D mapping from toroidal coordinates 
 * @f$(\rho, \theta, \varphi) @f$ to cartesian coordinates @f$(x, y, z)@f$.
 * This mapping can be seen as a combined mapping of the two following mapping
 *   - CylindricalToCartesian: @f$ (R, Z, \zeta) \to (x, y, z)@f$
 *   - ToroidalToCylindrical: @f$(\rho, \theta, \varphi) \to (R, Z, \zeta)@f$ with @f$\zeta = -varphi@f$
 * where the mapping from @f$(\rho, \theta) \to (R, Z)@f$ is defined as a 2D generic mapping from 
 * curvilinear to (R, Z) coordinates that are considered as cartesian coordinates.  
 *
 * The mapping is defined as:
 * @f$ x(\rho, \theta, \varphi) = R(\rho, \theta) \cos(\varphi), @f$
 * 
 * @f$ y(\rho, \theta, \varphi) = R(\rho, \theta) \sin(\varphi), @f$
 * 
 * @f$ z(\rho, \theta, \varphi) = Z(\rho, \theta) @f$
 * 
 * The Jacobian matrix coefficients are defined as follow
 * @f$ J^x_{\;\rho}({\rho, \theta, \varphi)} = \cos(\varphi) \partial_\rho R(\rho, \theta) @f$ 
 * 
 * @f$ J^x_{\;\theta}({\rho, \theta, \varphi)} = \cos(\varphi) \partial_\theta R(\rho, \theta) @f$ 
 * 
 * @f$ J^x_{\;\varphi}({\rho, \theta, \varphi)} = - R(\rho, \theta) \sin(\varphi) @f$
 *  
 * @f$ J^y_{\;\rho}({\rho, \theta, \varphi)} = \sin(\varphi) \partial_\rho R(\rho, \theta) @f$
 *  
 * @f$ J^y_{\;\theta}({\rho, \theta, \varphi)} = \sin(\varphi) \partial_\theta R(\rho, \theta) @f$ 
 * 
 * @f$ J^y_{\;\varphi}({\rho, \theta, \varphi)} = - R(\rho, \theta) \cos(\varphi) @f$
 * 
 * @f$ J^z_{\;\rho}({\rho, \theta, \varphi)} = \partial_\rho Z(\rho, \theta) @f$ 
 * 
 * @f$ J^z_{\;\theta}({\rho, \theta, \varphi)} = \partial_\theta Z(\rho, \theta) @f$ 
 * 
 * @f$ J^z_{\;\varphi}({\rho, \theta, \varphi)} = 0 @f$ 
 *
 * and the matrix determinant: @f$ \det(J) = - R(\rho, \theta) \det(J_{RZ}) @f$ where
 * @f$ J_{RZ} @f$ is the Jacobian matrix of the 2D mapping from @f$(\rho, \theta) \to (R, Z)@f$.
 *
 * @tparam Curvilinear2DToCartesian An operator describing the coordinate change from
 *      @f$(\rho, \theta) \f$ to @f$ (R, Z) @f$.
 * @tparam Phi The toroidal angle of the toroidal coordinates.
 * @tparam X The first component of the cartesian coordinates
 * @tparam Y The second component of the cartesian coordinates 
 */
template <class Curvilinear2DToCartesian, class Phi, class X, class Y>
class ToroidalToCartesian
{
    static_assert(is_mapping_v<Curvilinear2DToCartesian>);
    static_assert(Phi::IS_CONTRAVARIANT);
    static_assert(X::IS_CONTRAVARIANT);
    static_assert(Y::IS_CONTRAVARIANT);

public:
    /// @brief Indicate the first cartesian coordinate.
    using cartesian_tag_x = X;
    /// @brief Indicate the second cartesian coordinate.
    using cartesian_tag_y = Y;
    /// @brief Indicate the third cartesian coordinate.
    using cartesian_tag_z = typename Curvilinear2DToCartesian::cartesian_tag_y;

    /// @brief Indicate the first logical coordinate.
    using toroidal_tag_rho = typename Curvilinear2DToCartesian::curvilinear_tag_r;
    /// @brief Indicate the second logical coordinate.
    using toroidal_tag_theta = typename Curvilinear2DToCartesian::curvilinear_tag_theta;
    /// @brief Indicate the third logical coordinate.
    using toroidal_tag_phi = Phi;

private:
    using Rho = toroidal_tag_rho;
    using Rho_cov = typename Rho::Dual;
    using Theta = toroidal_tag_theta;
    using Theta_cov = typename Theta::Dual;
    using Phi_cov = typename Phi::Dual;
    using R = typename Curvilinear2DToCartesian::cartesian_tag_x;
    using Z = typename Curvilinear2DToCartesian::cartesian_tag_y;
    using R_cov = typename R::Dual;
    using Z_cov = typename Z::Dual;

public:
    /// The type of the argument of the function described by this 3D mapping.
    using CoordArg = Coord<Rho, Theta, Phi>;
    /// The type of the argument of the Jacobian function described by this 3D mapping.
    using CoordJacobian = Coord<Rho, Theta, Phi>;
    /// The type of the result of the function described by this 3D mapping.
    using CoordResult = Coord<X, Y, Z>;
    /// The type of the 2D first coordinates of CoordArg.
    using CoordArg2D = Coord<Rho, Theta>;

private:
    Curvilinear2DToCartesian m_mapping_2d;

public:
    /**
     * @brief Instantiate a ToroidalToCartesian mapping from a 2D Curvilinear2DToCartesian
     * mapping.
     * 
     * @param[in] mapping_2d The mapping governing the transformation from
     *                          @f$(\rho, \theta) \f$ to @f$ (R, Z) @f$.
     */
    explicit ToroidalToCartesian(Curvilinear2DToCartesian const& mapping_2d)
        : m_mapping_2d(mapping_2d)
    {
    }

    /**
     * @brief Convert the @f$ (\rho, \theta, \phi) @f$ coordinate to the equivalent
     * @f$ (x, y, z) @f$ coordinate.
     *
     * @param[in] coord The coordinate to be converted.
     *
     * @return The equivalent coordinate.
     */
    KOKKOS_FUNCTION CoordResult operator()(CoordArg const& coord) const
    {
        Coord<R, Z> coord_RZ = m_mapping_2d(CoordArg2D(coord));
        Coord<R, Phi> coord_RPhi(ddc::select<R>(coord_RZ), ddc::select<Phi>(coord));
        CircularToCartesian<R, Phi, X, Y> circular_to_cartesian_mapping;
        return CoordResult(circular_to_cartesian_mapping(coord_RZ), ddc::select<Z>(coord_RZ));
    }


    /**
     * @brief Compute the Jacobian: the determinant of the Jacobian matrix of the mapping.
     *
     * @param[in] coord
     *          The coordinate where we evaluate the Jacobian.
     *
     * @return The value of the determinant of the Jacobian matrix equal to @f$ J_{2D}*R @f$
     * where @f$J_{2D} is the jacobian of the 2D metric tensor associated to the change of variables
     * @f$(R,Z) \to (\rho,\theta)@f$
     */
    KOKKOS_FUNCTION double jacobian(CoordArg const& coord) const
    {
        double R_value = ddc::get<R>(m_mapping_2d(CoordArg2D(coord)));
        return R_value * m_mapping_2d.jacobian(CoordArg2D(coord));
    }


    /**
     * @brief Compute the Jacobian: the determinant of the Jacobian matrix of the mapping.
     *
     * @param[in] coord2d
     *          The 2D coordinate where we evaluate the Jacobian.
     *
     * @return The value of the determinant of the Jacobian matrix equal to @f$ J_{2d}*R @f$
     * where @f$J_{2d} is the jacobian of the 2D metric tensor associated to the change of variables
     * @f$(R,Z) \to (\rho,\theta)@f$
     */
    KOKKOS_FUNCTION double jacobian(CoordArg2D const& coord2d) const
    {
        double R_value = ddc::get<R>(m_mapping_2d(coord2d));
        return R_value * m_mapping_2d.jacobian(coord2d);
    }


    /**
     * @brief Compute the Jacobian matrix.
     *
     * For different computations, we need either the complete Jacobian matrix or
     * some of the coefficients of the matrix.
     * The coefficients can be obtained independently with the function jacobian_component.
     *
     * @param[in] coord
     * 				The coordinate where we evaluate the Jacobian matrix.
     * @return The Jacobian matrix.
     */
    KOKKOS_FUNCTION DTensor<VectorIndexSet<X, Y, Z>, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
    jacobian_matrix(CoordArg const& coord) const
    {
        DTensor<VectorIndexSet<X, Y, Z>, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> J_3d;
        DTensor<VectorIndexSet<R, Z>, VectorIndexSet<Rho_cov, Theta_cov>> J_2d
                = m_mapping_2d.jacobian_matrix(CoordArg2D(coord));
        const double phi_value = ddc::get<Phi>(coord);
        const double cos_phi = Kokkos::cos(phi_value);
        const double sin_phi = Kokkos::sin(phi_value);
        const double R_value = ddc::get<R>(m_mapping_2d(CoordArg2D(coord)));
        ddcHelper::get<X, Rho_cov>(J_3d) = cos_phi * ddcHelper::get<R, Rho_cov>(J_2d);
        ddcHelper::get<X, Theta_cov>(J_3d) = cos_phi * ddcHelper::get<R, Theta_cov>(J_2d);
        ddcHelper::get<X, Phi_cov>(J_3d) = -R_value * sin_phi;
        ddcHelper::get<Y, Rho_cov>(J_3d) = sin_phi * ddcHelper::get<R, Rho_cov>(J_2d);
        ddcHelper::get<Y, Theta_cov>(J_3d) = sin_phi * ddcHelper::get<R, Theta_cov>(J_2d);
        ddcHelper::get<Y, Phi_cov>(J_3d) = R_value * cos_phi;
        ddcHelper::get<Z, Rho_cov>(J_3d) = ddcHelper::get<Z, Rho_cov>(J_2d);
        ddcHelper::get<Z, Theta_cov>(J_3d) = ddcHelper::get<Z, Theta_cov>(J_2d);
        ddcHelper::get<Z, Phi_cov>(J_3d) = 0;
        return J_3d;
    }

    /**
     * @brief Compute the (i,j) coefficient of the Jacobian matrix.
     * 
     * @param[in] coord
     *              The coordinate where we evaluate the Jacobian matrix.
     *
     * @tparam The tag representing the index i.
     * @tparam The tag representing the index j.
     *
     * @return The value of the (i,j) coefficient of the Jacobian matrix.
     */
    template <class IndexTag1, class IndexTag2>
    KOKKOS_INLINE_FUNCTION double jacobian_component(CoordArg const& coord) const
    {
        static_assert(ddc::in_tags_v<IndexTag1, ddc::detail::TypeSeq<X, Y, Z>>);
        static_assert(ddc::in_tags_v<IndexTag2, ddc::detail::TypeSeq<Rho_cov, Theta_cov, Phi_cov>>);

        CoordArg2D coord2d = CoordArg2D(coord);
        const double R_value = ddc::get<R>(m_mapping_2d(coord2d));
        const double phi_value = ddc::get<Phi>(coord);
        const double cos_phi = Kokkos::cos(phi_value);
        const double sin_phi = Kokkos::sin(phi_value);
        if constexpr (std::is_same_v<IndexTag1, X> && std::is_same_v<IndexTag2, Rho_cov>) {
            //Compute the (1,1) coefficient of the Jacobian matrix, i.e J^x_rho.
            return cos_phi * m_mapping_2d.template jacobian_component<R, Rho_cov>(coord2d);
        } else if constexpr (std::is_same_v<IndexTag1, X> && std::is_same_v<IndexTag2, Theta_cov>) {
            //Compute the (1,2) coefficient of the Jacobian matrix, i.e J^x_theta.
            return cos_phi * m_mapping_2d.template jacobian_component<R, Theta_cov>(coord2d);
        } else if constexpr (std::is_same_v<IndexTag1, X> && std::is_same_v<IndexTag2, Phi_cov>) {
            //Compute the (1,3) coefficient of the Jacobian matrix, i.e J^x_phi.
            return -R_value * sin_phi;
        } else if constexpr (std::is_same_v<IndexTag1, Y> && std::is_same_v<IndexTag2, Rho_cov>) {
            //Compute the (2,1) coefficient of the Jacobian matrix, i.e J^y_rho.
            return sin_phi * m_mapping_2d.template jacobian_component<R, Rho_cov>(coord2d);
        } else if constexpr (std::is_same_v<IndexTag1, Y> && std::is_same_v<IndexTag2, Theta_cov>) {
            //Compute the (2,2) coefficient of the Jacobian matrix, i.e J^y_theta.
            return sin_phi * m_mapping_2d.template jacobian_component<R, Theta_cov>(coord2d);
        } else if constexpr (std::is_same_v<IndexTag1, Y> && std::is_same_v<IndexTag2, Phi_cov>) {
            //Compute the (2,3) coefficient of the Jacobian matrix, i.e J^y_phi.
            return R_value * cos_phi;
        } else if constexpr (std::is_same_v<IndexTag1, Z> && std::is_same_v<IndexTag2, Rho_cov>) {
            //Compute the (3,1) coefficient of the Jacobian matrix, i.e J^z_rho.
            return m_mapping_2d.template jacobian_component<Z, Rho_cov>(coord2d);
        } else if constexpr (std::is_same_v<IndexTag1, Z> && std::is_same_v<IndexTag2, Theta_cov>) {
            //Compute the (3,2) coefficient of the Jacobian matrix, i.e J^z_theta.
            return m_mapping_2d.template jacobian_component<Z, Theta_cov>(coord2d);
        } else if constexpr (std::is_same_v<IndexTag1, Z> && std::is_same_v<IndexTag2, Phi_cov>) {
            //Compute the (3,3) coefficient of the Jacobian matrix, i.e J^z_phi.
            return 0;
        }
    }

    /**
     * @brief Get the mapping describing the polar plane.
     *
     * @return The mapping describing the polar plane.
     */
    KOKKOS_INLINE_FUNCTION Curvilinear2DToCartesian get_mapping_2d() const
    {
        return m_mapping_2d;
    }
};

namespace mapping_detail {
template <class Curvilinear2DToCartesian, class Phi, class X, class Y, class ExecSpace>
struct MappingAccessibility<ExecSpace, ToroidalToCartesian<Curvilinear2DToCartesian, Phi, X, Y>>
    : MappingAccessibility<ExecSpace, Curvilinear2DToCartesian>
{
};

} // namespace mapping_detail
