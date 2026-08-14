// SPDX-License-Identifier: MIT
#pragma once

#include "circular_to_cartesian.hpp"
#include "coordinates_cylindrical.hpp"
#include "discrete_poloidal_cs_spline_mapping.hpp"
#include "inverse_jacobian_matrix.hpp"
#include "tensor.hpp"

/**
 * @brief A class describing the 3D mapping from toroidal coordinates
 *  @f$(\rho, \theta, \varphi) @f$ to cartesian coordinates @f$(x, y, z)@f$ 
 *  in the axi-symmetric case, i.e R, Z only depend on (\rho,\theta) curvilinear coordinates.
 * This mapping can be seen as a combined mapping of the two following mapping
 *   - PseudocylindricalToCartesian: @f$ (R, Z, \zeta) \to (x, y, z)@f$
 *   - ToroidalToCylindrical: @f$(\rho, \theta, \varphi) \to (R, Z, \zeta)@f$ with @f$\zeta = -varphi@f$
 * where the mapping from @f$(\rho, \theta) \to (R, Z)@f$ is defined as a 2D generic mapping from
 * curvilinear to (R, Z) coordinates that are considered as cartesian coordinates.
 *
 * The mapping is defined as:
 * @f$ x(\rho, \theta, \varphi) = R(\rho, \theta) \cos(\varphi), @f$
 *
 * @f$ y(\rho, \theta, \varphi) = - R(\rho, \theta) \sin(\varphi), @f$
 *
 * @f$ z(\rho, \theta, \varphi) = Z(\rho, \theta) @f$
 *
 * The Jacobian matrix coefficients are defined as follow:
 * @f$ J^x_{\;\rho}({\rho, \theta, \varphi)} = \frac{\partial x}{\partial \rho} = \cos(\varphi) \partial_\rho R(\rho, \theta) @f$
 *
 * @f$ J^x_{\;\theta}({\rho, \theta, \varphi)} = \frac{\partial x}{\partial \theta} = \cos(\varphi) \partial_\theta R(\rho, \theta) @f$
 *
 * @f$ J^x_{\;\varphi}({\rho, \theta, \varphi)} = \frac{\partial x}{\partial \varphi} = - R(\rho, \theta) \sin(\varphi) @f$
 *
 * @f$ J^y_{\;\rho}({\rho, \theta, \varphi)} = \frac{\partial y}{\partial \rho} = - \sin(\varphi) \partial_\rho R(\rho, \theta) @f$
 *
 * @f$ J^y_{\;\theta}({\rho, \theta, \varphi)} = \frac{\partial y}{\partial \theta} =  - \sin(\varphi) \partial_\theta R(\rho, \theta) @f$
 *
 * @f$ J^y_{\;\varphi}({\rho, \theta, \varphi)} = \frac{\partial y}{\partial \varphi} = - R(\rho, \theta) \cos(\varphi) @f$
 *
 * @f$ J^z_{\;\rho}({\rho, \theta, \varphi)} = \frac{\partial z}{\partial \rho} = \partial_\rho Z(\rho, \theta) @f$
 *
 * @f$ J^z_{\;\theta}({\rho, \theta, \varphi)} = \frac{\partial y}{\partial \theta} = \partial_\theta Z(\rho, \theta) @f$
 *
 * @f$ J^z_{\;\varphi}({\rho, \theta, \varphi)} = \frac{\partial y}{\partial \varphi} = 0 @f$
 *
 * and the matrix determinant: @f$ \det(J) =  R(\rho, \theta) \det(J_{RZ}) @f$ where
 * @f$ J_{RZ} @f$ is the Jacobian matrix of the 2D mapping from @f$(\rho, \theta) \to (R, Z)@f$.
 * 
 * The inverse Jacobian matrix coefficients are defined as follow:
 * @f$ J^\rho_{\;x}({\rho, \theta, \varphi)} = \frac{\partial \rho}{\partial x} = \cos(\varphi) \partial_\theta Z(\rho, \theta) / J_{RZ} @f$
 *
 * @f$ J^\rho_{\;y}({\rho, \theta, \varphi)} = \frac{\partial \rho}{\partial y} = - \sin(\varphi) \partial_\theta Z(\rho, \theta) / J_{RZ} @f$
 *
 * @f$ J^\rho_{\;z}({\rho, \theta, \varphi)} = \frac{\partial \rho}{\partial z} = - \partial_\theta R(\rho, \theta) / J_{RZ} @f$
 *
 * @f$ J^\theta_{\;x}({\rho, \theta, \varphi)} = \frac{\partial \theta}{\partial x} = - \cos(\varphi) \partial_\rho Z(\rho, \theta) / J_{RZ} @f$
 *
 * @f$ J^\theta_{\;y}({\rho, \theta, \varphi)} = \frac{\partial \theta}{\partial y} = \sin(\varphi) \partial_\rho Z(\rho, \theta) / J_{RZ} @f$
 *
 * @f$ J^\theta_{\;z}({\rho, \theta, \varphi)} = \frac{\partial \theta}{\partial z} = \partial_\rho R(\rho, \theta) / J_{RZ} @f$
 *
 * @f$ J^\varphi_{\;x}({\rho, \theta, \varphi)} = \frac{\partial \varphi}{\partial x} = - \frac{\sin(\varphi)}{R} @f$
 *
 * @f$ J^\varphi_{\;y}({\rho, \theta, \varphi)} = \frac{\partial \varphi}{\partial y} =  - \frac{\cos(\varphi)}{R} @f$
 *
 * @f$ J^\varphi_{\;z}({\rho, \theta, \varphi)} = \frac{\partial \varphi}{\partial z} = 0 @f$
 *
 * @tparam Curvilinear2DToCartesian An operator describing the coordinate change from
 *      @f$(\rho, \theta) \f$ to @f$ (R, Z) @f$.
 * @tparam Phi The toroidal angle of the toroidal coordinates.
 * @tparam X The first component of the cartesian coordinates
 * @tparam Y The second component of the cartesian coordinates 
 */
template <class Curvilinear2DToCartesian>
class ToroidalAxiToCartesian
{
    static_assert(is_mapping_v<Curvilinear2DToCartesian>);


private:
    using RZBasis = ddc::to_type_seq_t<typename Curvilinear2DToCartesian::CoordResult>;
    using RZDim1 = ddc::type_seq_element_t<0, RZBasis>;
    using RZDim2 = ddc::type_seq_element_t<1, RZBasis>;

    /// @brief Indicate the first cartesian coordinate.
    using cartesian_tag_x = X;
    /// @brief Indicate the second cartesian coordinate.
    using cartesian_tag_y = Y;
    /// @brief Indicate the third cartesian coordinate.
    using cartesian_tag_z
            = std::conditional_t<RZDim1::IS_COVARIANT && RZDim1::IS_CONTRAVARIANT, RZDim1, RZDim2>;

    /// @brief Indicate the first logical coordinate.
    using toroidal_tag_rho = typename CoordWithOPoint<
            typename Curvilinear2DToCartesian::CoordArg>::curvilinear_tag_r;
    /// @brief Indicate the second logical coordinate.
    using toroidal_tag_theta = typename CoordWithOPoint<
            typename Curvilinear2DToCartesian::CoordArg>::curvilinear_tag_theta;
    /// @brief Indicate the third logical coordinate.
    using toroidal_tag_phi = Tor3;

public:
    using X_cov = typename X::Dual;
    using Y_cov = typename Y::Dual;
    using Rho = toroidal_tag_rho;
    using Theta = toroidal_tag_theta;
    using Phi = Tor3;
    using Rho_cov = typename Rho::Dual;
    using Theta_cov = typename Theta::Dual;
    using Phi_cov = typename Phi::Dual;
    using R = std::conditional_t<RZDim1::IS_COVARIANT && RZDim1::IS_CONTRAVARIANT, RZDim2, RZDim1>;
    using Z = cartesian_tag_z;
    using R_cov = typename R::Dual;
    using Z_cov = typename Z::Dual;

    /// The type of the argument of the function described by this 3D mapping.
    using CoordArg = Coord<Rho, Theta, Phi>;
    /// The type of the argument of the Jacobian function described by this 3D mapping.
    using CoordJacobian = Coord<Rho, Theta, Phi>;
    /// The type of the result of the function described by this 3D mapping.
    using CoordResult = Coord<X, Y, Z>;
    /// The type of the 2D first coordinates of CoordArg.
    using CoordArg2D = Coord<Rho, Theta>;

    /// The type of the dimensions
    using Dims = ddc::to_type_seq_t<CoordArg>;
    using Dims_cov = vector_index_set_dual_t<Dims>;
    using Dims2D = ddc::to_type_seq_t<CoordArg2D>;
    using Dims2D_cov = vector_index_set_dual_t<Dims2D>;

    /// The type of 2D transformation from (tor1,tor2) to (R,Z)
    using Toroidal2DToRZ = Curvilinear2DToCartesian;

private:
    Toroidal2DToRZ m_mapping_rhotheta_to_RZ;

public:
    /**
     * @brief Instantiate a ToroidalAxiToCartesian mapping from a 2D Curvilinear2DToRZ
     * mapping.
     * 
     * @param[in] mapping_rhotheta_to_RZ The mapping governing the transformation from
     *                          @f$(\rho, \theta) \f$ to @f$ (R, Z) @f$.
     */
    explicit ToroidalAxiToCartesian(Toroidal2DToRZ const& mapping_rhotheta_to_RZ)
        : m_mapping_rhotheta_to_RZ(mapping_rhotheta_to_RZ)
    {
    }

    /**
     * @brief Convert the @f$ (\rho, \theta, \phi) @f$ coordinate to the equivalent
     * @f$ (x, y, z) @f$ coordinate, i.e:
     *
     *  @f$ x(\rho, \theta, \varphi) = R(\rho, \theta) \cos(\varphi), @f$
     * 
     *  @f$ y(\rho, \theta, \varphi) = - R(\rho, \theta) \sin(\varphi), @f$
     * 
     *  @f$ z(\rho, \theta, \varphi) = Z(\rho, \theta) @f$
     * @param[in] coord The coordinate to be converted.
     *
     * @return The equivalent coordinate.
     */
    KOKKOS_FUNCTION CoordResult operator()(CoordArg const& coord) const
    {
        Coord<R, Z> coord_RZ = m_mapping_rhotheta_to_RZ(CoordArg2D(coord));
        double const varR = ddc::get<R>(coord_RZ);
        double const varZ = ddc::get<Z>(coord_RZ);
        double const varPhi = ddc::get<Phi>(coord);
        return CoordResult(varR * Kokkos::cos(varPhi), -varR * Kokkos::sin(varPhi), varZ);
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
        double R_value = ddc::get<R>(m_mapping_rhotheta_to_RZ(CoordArg2D(coord)));
        return R_value * m_mapping_rhotheta_to_RZ.jacobian(CoordArg2D(coord));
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
        double R_value = ddc::get<R>(m_mapping_rhotheta_to_RZ(coord2d));
        return R_value * m_mapping_rhotheta_to_RZ.jacobian(coord2d);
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
                = m_mapping_rhotheta_to_RZ.jacobian_matrix(CoordArg2D(coord));
        const double varPhi = ddc::get<Phi>(coord);
        const double cos_phi = Kokkos::cos(varPhi);
        const double sin_phi = Kokkos::sin(varPhi);
        const double varR = ddc::get<R>(m_mapping_rhotheta_to_RZ(CoordArg2D(coord)));
        ddcHelper::get<X, Rho_cov>(J_3d) = cos_phi * ddcHelper::get<R, Rho_cov>(J_2d);
        ddcHelper::get<X, Theta_cov>(J_3d) = cos_phi * ddcHelper::get<R, Theta_cov>(J_2d);
        ddcHelper::get<X, Phi_cov>(J_3d) = -varR * sin_phi;
        ddcHelper::get<Y, Rho_cov>(J_3d) = -sin_phi * ddcHelper::get<R, Rho_cov>(J_2d);
        ddcHelper::get<Y, Theta_cov>(J_3d) = -sin_phi * ddcHelper::get<R, Theta_cov>(J_2d);
        ddcHelper::get<Y, Phi_cov>(J_3d) = -varR * cos_phi;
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

        CoordArg2D coord2d = CoordArg(coord);
        const double varR = ddc::get<R>(m_mapping_rhotheta_to_RZ(coord2d));
        const double varPhi = ddc::get<Phi>(coord);
        const double cos_phi = Kokkos::cos(varPhi);
        const double sin_phi = Kokkos::sin(varPhi);
        if constexpr (std::is_same_v<IndexTag1, X> && std::is_same_v<IndexTag2, Rho_cov>) {
            //Compute the (1,1) coefficient of the Jacobian matrix, i.e J^x_rho.
            return cos_phi
                   * m_mapping_rhotheta_to_RZ.template jacobian_component<R, Rho_cov>(coord2d);
        } else if constexpr (std::is_same_v<IndexTag1, X> && std::is_same_v<IndexTag2, Theta_cov>) {
            //Compute the (1,2) coefficient of the Jacobian matrix, i.e J^x_theta.
            return cos_phi
                   * m_mapping_rhotheta_to_RZ.template jacobian_component<R, Theta_cov>(coord2d);
        } else if constexpr (std::is_same_v<IndexTag1, X> && std::is_same_v<IndexTag2, Phi_cov>) {
            //Compute the (1,3) coefficient of the Jacobian matrix, i.e J^x_phi.
            return -varR * sin_phi;
        } else if constexpr (std::is_same_v<IndexTag1, Y> && std::is_same_v<IndexTag2, Rho_cov>) {
            //Compute the (2,1) coefficient of the Jacobian matrix, i.e J^y_rho.
            return -sin_phi
                   * m_mapping_rhotheta_to_RZ.template jacobian_component<R, Rho_cov>(coord2d);
        } else if constexpr (std::is_same_v<IndexTag1, Y> && std::is_same_v<IndexTag2, Theta_cov>) {
            //Compute the (2,2) coefficient of the Jacobian matrix, i.e J^y_theta.
            return -sin_phi
                   * m_mapping_rhotheta_to_RZ.template jacobian_component<R, Theta_cov>(coord2d);
        } else if constexpr (std::is_same_v<IndexTag1, Y> && std::is_same_v<IndexTag2, Phi_cov>) {
            //Compute the (2,3) coefficient of the Jacobian matrix, i.e J^y_phi.
            return -varR * cos_phi;
        } else if constexpr (std::is_same_v<IndexTag1, Z> && std::is_same_v<IndexTag2, Rho_cov>) {
            //Compute the (3,1) coefficient of the Jacobian matrix, i.e J^z_rho.
            return m_mapping_rhotheta_to_RZ.template jacobian_component<Z, Rho_cov>(coord2d);
        } else if constexpr (std::is_same_v<IndexTag1, Z> && std::is_same_v<IndexTag2, Theta_cov>) {
            //Compute the (3,2) coefficient of the Jacobian matrix, i.e J^z_theta.
            return m_mapping_rhotheta_to_RZ.template jacobian_component<Z, Theta_cov>(coord2d);
        } else if constexpr (std::is_same_v<IndexTag1, Z> && std::is_same_v<IndexTag2, Phi_cov>) {
            //Compute the (3,3) coefficient of the Jacobian matrix, i.e J^z_phi.
            return 0;
        }
    }


    /**
     * @brief Compute the inverse Jacobian matrix.
     *
     * For different computations, we need either the complete Jacobian matrix or
     * some of the coefficients of the matrix.
     * 
     * The inverse Jacobian matrix coefficients are defined as follow:
     *
     * @param[in] coord
     * 				The coordinate where we evaluate the Jacobian matrix.
     * @return The Jacobian matrix.
     */
    KOKKOS_FUNCTION DTensor<VectorIndexSet<Rho, Theta, Phi>, VectorIndexSet<X_cov, Y_cov, Z_cov>>
    inv_jacobian_matrix(CoordArg const& coord) const
    {
        CoordArg2D coord2d = CoordArg2D(coord);
        DTensor<VectorIndexSet<R, Z>, VectorIndexSet<Rho_cov, Theta_cov>> J_2d
                = m_mapping_rhotheta_to_RZ.jacobian_matrix(coord2d);
        DTensor<VectorIndexSet<Rho, Theta, Phi>, VectorIndexSet<X_cov, Y_cov, Z_cov>> inv_J_3d;
        const double varR = ddc::get<R>(m_mapping_rhotheta_to_RZ(coord2d));
        const double inv_R = 1. / varR;
        const double varPhi = ddc::get<Phi>(coord);
        const double cos_phi = Kokkos::cos(varPhi);
        const double sin_phi = Kokkos::sin(varPhi);
        const double inv_J_2d = 1. / J_2d;
        ddcHelper::get<Rho, X_cov>(inv_J_3d)
                = inv_J_2d * cos_phi * ddcHelper::get<Z, Theta_cov>(J_2d);
        ddcHelper::get<Rho, Y_cov>(inv_J_3d)
                = -inv_J_2d * sin_phi * ddcHelper::get<Z, Theta_cov>(J_2d);
        ddcHelper::get<Rho, Z_cov>(inv_J_3d) = -inv_J_2d * ddcHelper::get<R, Theta_cov>(J_2d);
        ddcHelper::get<Theta, X_cov>(inv_J_3d)
                = -inv_J_2d * cos_phi * ddcHelper::get<Z, Rho_cov>(J_2d);
        ddcHelper::get<Theta, Y_cov>(inv_J_3d)
                = inv_J_2d * sin_phi * ddcHelper::get<Z, Rho_cov>(J_2d);
        ddcHelper::get<Theta, Z_cov>(inv_J_3d) = inv_J_2d * ddcHelper::get<R, Rho_cov>(J_2d);
        ddcHelper::get<Phi, X_cov>(inv_J_3d) = -inv_R * sin_phi;
        ddcHelper::get<Phi, Y_cov>(inv_J_3d) = -inv_R * cos_phi;
        ddcHelper::get<Phi, Z_cov>(inv_J_3d) = 0;
        return inv_J_3d;
    }


    /**
     * @brief Compute the (i,j) coefficient of the inverse Jacobian matrix.
     * 
     * @param[in] coord
     *              The coordinate where we evaluate the inverse Jacobian matrix.
     *
     * @tparam The tag representing the index i.
     * @tparam The tag representing the index j.
     *
     * @return The value of the (i,j) coefficient of the Jacobian matrix.
     */
    template <class IndexTag1, class IndexTag2>
    KOKKOS_INLINE_FUNCTION double inv_jacobian_component(CoordArg const& coord) const
    {
        static_assert(has_inv_jacobian_v<Curvilinear2DToCartesian>);
        static_assert(ddc::in_tags_v<IndexTag1, ddc::detail::TypeSeq<Rho, Theta, Phi>>);
        static_assert(ddc::in_tags_v<IndexTag2, ddc::detail::TypeSeq<X_cov, Y_cov, Z_cov>>);

        CoordArg2D coord2d = CoordArg2D(coord);
        DTensor<VectorIndexSet<R, Z>, VectorIndexSet<Rho_cov, Theta_cov>> J_2d
                = m_mapping_rhotheta_to_RZ.jacobian_matrix(coord2d);

        const double varR = ddc::get<R>(m_mapping_rhotheta_to_RZ(coord2d));
        const double varPhi = ddc::get<Phi>(coord);
        const double cos_phi = Kokkos::cos(varPhi);
        const double sin_phi = Kokkos::sin(varPhi);
        const double inv_J_2d = 1. / J_2d;

        if constexpr (std::is_same_v<IndexTag1, Rho> && std::is_same_v<IndexTag2, X_cov>) {
            //Compute the (1,1) coefficient of the inverse Jacobian matrix, i.e J^rho_x.
            return inv_J_2d
                   * (cos_phi
                      * m_mapping_rhotheta_to_RZ.template jacobian_component<Z, Theta_cov>(
                              coord2d));
        } else if constexpr (std::is_same_v<IndexTag1, Rho> && std::is_same_v<IndexTag2, Y_cov>) {
            //Compute the (1,2) coefficient of the inverse Jacobian matrix, i.e J^rho_y.
            return -inv_J_2d
                   * (sin_phi
                      * m_mapping_rhotheta_to_RZ.template jacobian_component<Z, Theta_cov>(
                              coord2d));
        } else if constexpr (std::is_same_v<IndexTag1, Rho> && std::is_same_v<IndexTag2, Z_cov>) {
            //Compute the (1,3) coefficient of the inverse Jacobian matrix, i.e J^rho_z.
            return -inv_J_2d
                   * m_mapping_rhotheta_to_RZ.template jacobian_component<R, Theta_cov>(coord2d);
        } else if constexpr (std::is_same_v<IndexTag1, Theta> && std::is_same_v<IndexTag2, X_cov>) {
            //Compute the (2,1) coefficient of the inverse Jacobian matrix, i.e J^theta_x.
            return -inv_J_2d
                   * (cos_phi
                      * m_mapping_rhotheta_to_RZ.template jacobian_component<Z, Rho_cov>(coord2d));
        } else if constexpr (std::is_same_v<IndexTag1, Theta> && std::is_same_v<IndexTag2, Y_cov>) {
            //Compute the (2,2) coefficient of the inverse Jacobian matrix, i.e J^theta_y.
            return inv_J_2d
                   * (sin_phi
                      * m_mapping_rhotheta_to_RZ.template jacobian_component<Z, Rho_cov>(coord2d));
        } else if constexpr (std::is_same_v<IndexTag1, Theta> && std::is_same_v<IndexTag2, Z_cov>) {
            //Compute the (2,3) coefficient of the inverse Jacobian matrix, i.e J^theta_z.
            return inv_J_2d
                   * m_mapping_rhotheta_to_RZ.template jacobian_component<R, Rho_cov>(coord2d);
        } else if constexpr (std::is_same_v<IndexTag1, Phi> && std::is_same_v<IndexTag2, X_cov>) {
            //Compute the (3,1) coefficient of the inverse Jacobian matrix, i.e J^phi_x.
            return -sin_phi / varR;
        } else if constexpr (std::is_same_v<IndexTag1, Phi> && std::is_same_v<IndexTag2, Y_cov>) {
            //Compute the (3,2) coefficient of the inverse Jacobian matrix, i.e J^phi_y.
            return -cos_phi / varR;
        } else if constexpr (std::is_same_v<IndexTag1, Phi> && std::is_same_v<IndexTag2, Z_cov>) {
            //Compute the (3,3) coefficient of the inverse Jacobian matrix, i.e J^phi_z.
            return 0;
        }
    }


    /**
     * @brief Get the mapping describing the polar plane.
     *
     * @return The mapping describing the polar plane.
     */
    KOKKOS_INLINE_FUNCTION Curvilinear2DToCartesian get_mapping_rhotheta_to_RZ() const
    {
        return m_mapping_rhotheta_to_RZ;
    }
};

namespace mapping_detail {
template <class Curvilinear2DToCartesian, class ExecSpace>
struct MappingAccessibility<ExecSpace, ToroidalAxiToCartesian<Curvilinear2DToCartesian>>
    : MappingAccessibility<ExecSpace, Curvilinear2DToCartesian>
{
};

} // namespace mapping_detail
