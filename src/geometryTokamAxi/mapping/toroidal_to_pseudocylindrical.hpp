// SPDX-License-Identifier: MIT
#pragma once

#include "discrete_to_cartesian.hpp"
#include "inverse_jacobian_matrix.hpp"
#include "tensor.hpp"

/**
 * @brief A class describing a coordinate change from a toroidal system of coordinates
 * to a cylindrical system of coordinates. The toroidal coordinates are described by a
 * polar plane @f$(\rho, \theta) \f$ and a perpendicular dimension @f$ \phi @f$. The
 * cylindrical coordinates are @f$ (R, Z, \zeta) @f$. @f$ (R, Z) @f$ describe a Cartesian
 * slice. @f$(\rho, \theta) \f$ are therefore defined from this slice with a 2D
 * coordinate change operator. @f$ \zeta @f$ is chosen to be equal to @f$ -\phi @f$ to
 * preserve the orientation of the axes (following the right-hand rule).
 *
 * @tparam Curvilinear2DToCartesian An operator describing the coordinate change from
 *      @f$(\rho, \theta) \f$ to @f$ (R, Z) @f$.
 * @tparam Phi The toroidal component of the toroidal coordinates.
 * @tparam CoordGeom 
 */
template <class Curvilinear2DToCartesian, class Phi>
class ToroidalToPseudoCylindrical
{
    static_assert(Phi::IS_CONTRAVARIANT);

public:
    /// @brief Indicate the first physical coordinate.
    using cylindrical_tag_R = typename Curvilinear2DToCartesian::cartesian_tag_x;
    /// @brief Indicate the second physical coordinate.
    using cylindrical_tag_Z = typename Curvilinear2DToCartesian::cartesian_tag_y;

    /// @brief Indicate the first logical coordinate.
    using toroidal_tag_rho = typename Curvilinear2DToCartesian::curvilinear_tag_r;
    /// @brief Indicate the second logical coordinate.
    using toroidal_tag_theta = typename Curvilinear2DToCartesian::curvilinear_tag_theta;
    /// @brief Indicate the third logical coordinate.
    using toroidal_tag_phi = Phi;

private:
    using R = cylindrical_tag_R;
    using R_cov = typename R::Dual;
    using Z = cylindrical_tag_Z;
    using Z_cov = typename Z::Dual;
    using Rho = toroidal_tag_rho;
    using Rho_cov = typename Rho::Dual;
    using Theta = toroidal_tag_theta;
    using Theta_cov = typename Theta::Dual;
    using Phi_cov = typename Phi::Dual;


public:
    /// The type of the argument of the function described by this 3D mapping.
    using CoordArg = Coord<Rho, Theta, Phi>;
    /// The type of the result of the function described by this 3D mapping.
    using CoordResult = Coord<R, Z, Phi>;
    /// The type of the 2D first coordinates of CoordArg.
    using CoordArg2D = Coord<Rho, Theta>;
    /// The type of the 2D first coordinates of CoordResu.
    using CoordResult2D = Coord<R, Z>;

private:
    Curvilinear2DToCartesian m_mapping_2d;

public:
    /**
     * @brief Instantiate a ToroidalToPseudoCylindrical mapping from a 2D Curvilinear2DToCartesian
     * mapping.
     * 
     * @param[in] mapping_2d The mapping governing the transformation from
     *                          @f$(\rho, \theta) \f$ to @f$ (R, Z) @f$.
     */
    explicit ToroidalToPseudoCylindrical(Curvilinear2DToCartesian const& mapping_2d)
        : m_mapping_2d(mapping_2d)
    {
    }

    /**
     * @brief Convert the @f$ (\rho, \theta, \phi) @f$ coordinate to the equivalent
     * @f$ (R, Z, \zeta) @f$ coordinate.
     *
     * @param[in] coord The coordinate to be converted.
     *
     * @return The equivalent coordinate.
     */
    KOKKOS_FUNCTION CoordResult operator()(CoordArg const& coord) const
    {
        return CoordResult(m_mapping_2d(CoordArg2D(coord)), Coord<Phi>(-ddc::get<Phi>(coord)));
    }


    /**
     * @brief Convert the @f$ (\rho, \theta) @f$ coordinate to the equivalent
     * @f$ (R, Z) @f$ coordinate.
     *
     * @param[in] coord2d The 2D coordinate to be converted.
     *
     * @return The equivalent coordinate.
     */
    KOKKOS_FUNCTION CoordResult2D operator()(CoordArg2D const& coord2d) const
    {
        return CoordResult2D(m_mapping_2d(CoordArg2D(coord2d)));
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
        return ddc::get<R>(coord) * m_mapping_2d.jacobian(CoordArg2D(coord));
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
        return ddc::get<R>(coord2d) * m_mapping_2d.jacobian(CoordArg2D(coord2d));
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
    KOKKOS_FUNCTION DTensor<VectorIndexSet<R, Z, Phi>, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
    jacobian_matrix(CoordArg const& coord) const
    {
        DTensor<VectorIndexSet<R, Z, Phi>, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> J_3d;
        DTensor<VectorIndexSet<R, Z>, VectorIndexSet<Rho_cov, Theta_cov>> J_2d
                = m_mapping_2d.jacobian_matrix(CoordArg2D(coord));
        ddcHelper::get<R, Rho_cov>(J_3d) = ddcHelper::get<R, Rho_cov>(J_2d);
        ddcHelper::get<R, Theta_cov>(J_3d) = ddcHelper::get<R, Theta_cov>(J_2d);
        ddcHelper::get<R, Phi_cov>(J_3d) = 0;
        ddcHelper::get<Z, Rho_cov>(J_3d) = ddcHelper::get<Z, Rho_cov>(J_2d);
        ddcHelper::get<Z, Theta_cov>(J_3d) = ddcHelper::get<Z, Theta_cov>(J_2d);
        ddcHelper::get<Z, Phi_cov>(J_3d) = 0;
        ddcHelper::get<Phi, Rho_cov>(J_3d) = 0;
        ddcHelper::get<Phi, Theta_cov>(J_3d) = 0;
        ddcHelper::get<Phi, Phi_cov>(J_3d) = ddc::get<R>(coord);
        return J_3d;
    }


    /**
     * @brief Compute the Jacobian matrix.
     *
     * For different computations, we need either the complete Jacobian matrix or
     * some of the coefficients of the matrix.
     * The coefficients can be obtained independently with the function jacobian_component.
     *
     * @param[in] coord2d
     * 				The coordinate where we evaluate the Jacobian matrix.
     * @return The Jacobian matrix.
     */
    KOKKOS_FUNCTION DTensor<VectorIndexSet<R, Z, Phi>, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
    jacobian_matrix(CoordArg2D const& coord2d) const
    {
        DTensor<VectorIndexSet<R, Z, Phi>, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> J_3d;
        DTensor<VectorIndexSet<R, Z>, VectorIndexSet<Rho_cov, Theta_cov>> J_2d
                = m_mapping_2d.jacobian_matrix(CoordArg2D(coord2d));
        ddcHelper::get<R, Rho_cov>(J_3d) = ddcHelper::get<R, Rho_cov>(J_2d);
        ddcHelper::get<R, Theta_cov>(J_3d) = ddcHelper::get<R, Theta_cov>(J_2d);
        ddcHelper::get<R, Phi_cov>(J_3d) = 0;
        ddcHelper::get<Z, Rho_cov>(J_3d) = ddcHelper::get<Z, Rho_cov>(J_2d);
        ddcHelper::get<Z, Theta_cov>(J_3d) = ddcHelper::get<Z, Theta_cov>(J_2d);
        ddcHelper::get<Z, Phi_cov>(J_3d) = 0;
        ddcHelper::get<Phi, Rho_cov>(J_3d) = 0;
        ddcHelper::get<Phi, Theta_cov>(J_3d) = 0;
        ddcHelper::get<Phi, Phi_cov>(J_3d) = ddc::get<R>(coord2d) ;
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
        static_assert(ddc::in_tags_v<IndexTag1, ddc::detail::TypeSeq<R, Z, Phi>>);
        static_assert(ddc::in_tags_v<IndexTag2, ddc::detail::TypeSeq<Rho_cov, Theta_cov, Phi_cov>>);

        if constexpr (std::is_same_v<IndexTag1, Phi> && std::is_same_v<IndexTag2, Phi_cov>) {
            return -1;
        } else if constexpr (
                (std::is_same_v<IndexTag1, Phi>) || (std::is_same_v<IndexTag2, Phi_cov>)) {
            return 0;
        } else {
            return m_mapping_2d.template jacobian_component<IndexTag1, IndexTag2>(
                    CoordArg2D(coord));
        }
    }


    /**
     * @brief Compute the (i,j) coefficient of the Jacobian matrix.
     * 
     * @param[in] coord2d
     *              The coordinate where we evaluate the Jacobian matrix.
     *
     * @tparam The tag representing the index i.
     * @tparam The tag representing the index j.
     *
     * @return The value of the (i,j) coefficient of the Jacobian matrix.
     */
    template <class IndexTag1, class IndexTag2>
    KOKKOS_INLINE_FUNCTION double jacobian_component(CoordArg2D const& coord2d) const
    {
        static_assert(ddc::in_tags_v<IndexTag1, ddc::detail::TypeSeq<R, Z, Phi>>);
        static_assert(ddc::in_tags_v<IndexTag2, ddc::detail::TypeSeq<Rho_cov, Theta_cov, Phi_cov>>);

        if constexpr (std::is_same_v<IndexTag1, Phi> && std::is_same_v<IndexTag2, Phi_cov>) {
            return -1;
        } else if constexpr (
                (std::is_same_v<IndexTag1, Phi>) || (std::is_same_v<IndexTag2, Phi_cov>)) {
            return 0;
        } else {
            return m_mapping_2d.template jacobian_component<IndexTag1, IndexTag2>(
                    CoordArg2D(coord2d));
        }
    }


    /**
     * @brief Compute the inverse of the Jacobian matrix.
     *
     * For different computations, we need either the complete Jacobian matrix or
     * some of the coefficients of the matrix.
     * The coefficients can be obtained independently with the function inv_jacobian_component.
     *
     * @param[in] coord
     * 				The coordinate where we evaluate the Jacobian matrix.
     * @return The Jacobian matrix.
     */
    KOKKOS_FUNCTION DTensor<VectorIndexSet<Rho, Theta, Phi>, VectorIndexSet<R_cov, Z_cov, Phi_cov>>
    inv_jacobian_matrix(CoordArg const& coord) const
    {
        InverseJacobianMatrix<Curvilinear2DToCartesian, CoordArg2D> inv_jacobian_matrix_2d(
                m_mapping_2d);
        DTensor<VectorIndexSet<Rho, Theta, Phi>, VectorIndexSet<R_cov, Z_cov, Phi_cov>> inv_J_3d;
        DTensor<VectorIndexSet<Rho, Theta>, VectorIndexSet<R_cov, Z_cov>> inv_J_2d
                = inv_jacobian_matrix_2d(CoordArg2D(coord));
        ddcHelper::get<Rho, R_cov>(inv_J_3d) = ddcHelper::get<Rho, R_cov>(inv_J_2d);
        ddcHelper::get<Rho, Z_cov>(inv_J_3d) = ddcHelper::get<Rho, Z_cov>(inv_J_2d);
        ddcHelper::get<Rho, Phi_cov>(inv_J_3d) = 0;
        ddcHelper::get<Theta, R_cov>(inv_J_3d) = ddcHelper::get<Theta, R_cov>(inv_J_2d);
        ddcHelper::get<Theta, Z_cov>(inv_J_3d) = ddcHelper::get<Theta, Z_cov>(inv_J_2d);
        ddcHelper::get<Theta, Phi_cov>(inv_J_3d) = 0;
        ddcHelper::get<Phi, R_cov>(inv_J_3d) = 0;
        ddcHelper::get<Phi, Z_cov>(inv_J_3d) = 0;
        ddcHelper::get<Phi, Phi_cov>(inv_J_3d) = 1. / ddc::get<R>(coord);
        return inv_J_3d;
    }


    /**
     * @brief Compute the inverse of the Jacobian matrix.
     *
     * For different computations, we need either the complete Jacobian matrix or
     * some of the coefficients of the matrix.
     * The coefficients can be obtained independently with the function inv_jacobian_component.
     *
     * @param[in] coord2d
     * 				The coordinate where we evaluate the Jacobian matrix.
     * @return The Jacobian matrix.
     */
    KOKKOS_FUNCTION DTensor<VectorIndexSet<Rho, Theta, Phi>, VectorIndexSet<R_cov, Z_cov, Phi_cov>>
    inv_jacobian_matrix(CoordArg2D const& coord2d) const
    {
        InverseJacobianMatrix<Curvilinear2DToCartesian, CoordArg2D> inv_jacobian_matrix_2d(
                m_mapping_2d);
        DTensor<VectorIndexSet<Rho, Theta, Phi>, VectorIndexSet<R_cov, Z_cov, Phi_cov>> inv_J_3d;
        DTensor<VectorIndexSet<Rho, Theta>, VectorIndexSet<R_cov, Z_cov>> inv_J_2d
                = inv_jacobian_matrix_2d(CoordArg2D(coord2d));
        ddcHelper::get<Rho, R_cov>(inv_J_3d) = ddcHelper::get<Rho, R_cov>(inv_J_2d);
        ddcHelper::get<Rho, Z_cov>(inv_J_3d) = ddcHelper::get<Rho, Z_cov>(inv_J_2d);
        ddcHelper::get<Rho, Phi_cov>(inv_J_3d) = 0;
        ddcHelper::get<Theta, R_cov>(inv_J_3d) = ddcHelper::get<Theta, R_cov>(inv_J_2d);
        ddcHelper::get<Theta, Z_cov>(inv_J_3d) = ddcHelper::get<Theta, Z_cov>(inv_J_2d);
        ddcHelper::get<Theta, Phi_cov>(inv_J_3d) = 0;
        ddcHelper::get<Phi, R_cov>(inv_J_3d) = 0;
        ddcHelper::get<Phi, Z_cov>(inv_J_3d) = 0;
        ddcHelper::get<Phi, Phi_cov>(inv_J_3d) = 1. / ddc::get<R>(coord2d);
        return inv_J_3d;
    }


    /**
     * @brief Compute the (i,j) coefficient of the inverse of the Jacobian matrix.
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
    KOKKOS_INLINE_FUNCTION double inv_jacobian_component(CoordArg const& coord) const
    {
        static_assert(has_inv_jacobian_v<Curvilinear2DToCartesian, CoordArg>);
        static_assert(ddc::in_tags_v<IndexTag1, ddc::detail::TypeSeq<Rho, Theta, Phi>>);
        static_assert(ddc::in_tags_v<IndexTag2, ddc::detail::TypeSeq<R_cov, Z_cov, Phi_cov>>);

        if constexpr (std::is_same_v<IndexTag1, Phi> && std::is_same_v<IndexTag2, Phi_cov>) {
            return -1;
        } else if constexpr (
                (std::is_same_v<IndexTag1, Phi>) || (std::is_same_v<IndexTag2, Phi_cov>)) {
            return 0;
        } else {
            return m_mapping_2d.template inv_jacobian_component<IndexTag1, IndexTag2>(
                    CoordArg2D(coord));
        }
    }


    /**
     * @brief Compute the (i,j) coefficient of the inverse of the Jacobian matrix.
     * 
     * @param[in] coord2d
     *              The coordinate where we evaluate the Jacobian matrix.
     *
     * @tparam The tag representing the index i.
     * @tparam The tag representing the index j.
     *
     * @return The value of the (i,j) coefficient of the Jacobian matrix.
     */
    template <class IndexTag1, class IndexTag2>
    KOKKOS_INLINE_FUNCTION double inv_jacobian_component(CoordArg2D const& coord2d) const
    {
        static_assert(has_inv_jacobian_v<Curvilinear2DToCartesian, CoordArg>);
        static_assert(ddc::in_tags_v<IndexTag1, ddc::detail::TypeSeq<Rho, Theta, Phi>>);
        static_assert(ddc::in_tags_v<IndexTag2, ddc::detail::TypeSeq<R_cov, Z_cov, Phi_cov>>);

        if constexpr (std::is_same_v<IndexTag1, Phi> && std::is_same_v<IndexTag2, Phi_cov>) {
            return -1;
        } else if constexpr (
                (std::is_same_v<IndexTag1, Phi>) || (std::is_same_v<IndexTag2, Phi_cov>)) {
            return 0;
        } else {
            return m_mapping_2d.template inv_jacobian_component<IndexTag1, IndexTag2>(
                    CoordArg2D(coord2d));
        }
    }


    /**
     * @brief Get the mapping describing the polar plane.
     *
     * @return The mapping describing the polar plane.
     */
    Curvilinear2DToCartesian get_2d_polar_mapping() const
    {
        return m_mapping_2d;
    }
};

namespace mapping_detail {
template <class Curvilinear2DToCartesian, class Phi, class ExecSpace>
struct MappingAccessibility<ExecSpace, ToroidalToPseudoCylindrical<Curvilinear2DToCartesian, Phi>>
    : MappingAccessibility<ExecSpace, Curvilinear2DToCartesian>
{
};

} // namespace mapping_detail
