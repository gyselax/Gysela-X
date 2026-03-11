// SPDX-License-Identifier: MIT
#pragma once
#include <type_traits>

#include "coord_transformation_tools.hpp"
#include "coordinates_cylindrical.hpp"
#include "cylindrical_to_cartesian.hpp"
#include "ddc_aliases.hpp"
#include "indexed_tensor.hpp"
#include "inverse_jacobian_matrix.hpp"
#include "metric_tensor_evaluator.hpp"
#include "static_tensors.hpp"
#include "tensor.hpp"
#include "toroidal_to_cartesian.hpp"
#include "toroidal_to_cylindrical.hpp"
#include "vector_index_tools.hpp"
#include "view.hpp"

/**
 * @brief An operator for calculating the metric tensor.
 * @tparam Mapping The mapping providing the Jacobian operator.
 * @tparam PositionCoordinate The coordinate type where the metric tensor can be evaluated.
 */
template <class Curvilinear2DToCartesian, class Phi, class X, class Y>
class MetricTensorEvaluator<
        ToroidalToCartesian<Curvilinear2DToCartesian, Phi, X, Y>,
        typename Curvilinear2DToCartesian::CoordArg>
{
    using Mapping = ToroidalToCartesian<Curvilinear2DToCartesian, Phi, X, Y>;
    using PositionCoordinate = Coord<Rho, Theta>;
    static_assert(is_mapping_v<Mapping>);
    static_assert(is_mapping_v<Curvilinear2DToCartesian>);
    static_assert(is_coord_transform_with_o_point_v<Curvilinear2DToCartesian>);
    static_assert(has_jacobian_v<Curvilinear2DToCartesian>);
    static_assert(
            (is_covariant_vector_index_set_v<ddc::to_type_seq_t<typename Mapping::CoordResult>>)&&(
                    is_contravariant_vector_index_set_v<
                            ddc::to_type_seq_t<typename Mapping::CoordResult>>),
            "The metric tensor can only be calculated from the Jacobian for coordinate "
            "transformations which map to the Cartesian space.");

    using Dims = ddc::to_type_seq_t<typename Mapping::CoordArg>;
    using Dims_cov = vector_index_set_dual_t<Dims>;
    using Dims2D = ddc::to_type_seq_t<typename Curvilinear2DToCartesian::CoordArg>;
    using Dims2D_cov = vector_index_set_dual_t<Dims2D>;
    using Rho_cov = typename Curvilinear2DToCartesian::curvilinear_tag_r::Dual;
    using Theta_cov = typename Curvilinear2DToCartesian::curvilinear_tag_theta::Dual;
    using Phi_cov = typename Phi::Dual;

public:
    /// The type of a contravariant vector associated with this mapping.
    using ContravariantVectorType = DTensor<Dims>;

    /// The type of a covariant vector associated with this mapping.
    using CovariantVectorType = DTensor<vector_index_set_dual_t<Dims>>;

    /// The type of a coordinate associated with this mapping.
    using CoordArg = PositionCoordinate;

private:
    Curvilinear2DToCartesian m_mapping_2d;

public:
    /**
     * @brief A constructor for the metric tensor operator.
     *
     * @param[in] mapping The mapping which can be used to calculate the Jacobian.
     */
    explicit KOKKOS_FUNCTION MetricTensorEvaluator(Mapping mapping)
        : m_mapping_2d(mapping.get_mapping_2d())
    {
    }

    /**
     * @brief Compute the metric tensor associated with the mapping at a given position in space.
     *
     * The metric tensor matrix is defined as:
     * @f$ G = (J_{\mathcal{F}})^T J_{\mathcal{F}} @f$.
     * with @f$ J_{\mathcal{F}} @f$ the Jacobian matrix.
     *
     * @param[in] coord
     * 				The coordinate where we evaluate the metric tensor.
     * @return metric_tensor
     * 				A DTensor object containing the value of the metric tensor.
     */
    KOKKOS_FUNCTION DTensor<Dims_cov, Dims_cov> operator()(CoordArg const& coord) const
    {
        // The CartDims are not truly cartesian but the metric tensor is equal to identity on the sub-set of dimensions
        using CartDims = ddc::to_type_seq_t<typename Curvilinear2DToCartesian::CoordResult>;
        using CartDims_cov = vector_index_set_dual_t<CartDims>;
        IdentityTensor<double, CartDims_cov, CartDims_cov> id;
        DTensor<CartDims, Dims2D_cov> J = m_mapping_2d.jacobian_matrix(coord);
        DTensor<Dims2D_cov, Dims2D_cov> G_2D
                = tensor_mul(index<'j', 'i'>(J), index<'j', 'k'>(id), index<'k', 'l'>(J));
        DTensor<Dims_cov, Dims_cov> G;
        ddcHelper::get<Rho_cov, Rho_cov>(G) = ddcHelper::get<Rho_cov, Rho_cov>(G_2D);
        ddcHelper::get<Rho_cov, Theta_cov>(G) = ddcHelper::get<Rho_cov, Theta_cov>(G_2D);
        ddcHelper::get<Rho_cov, Phi_cov>(G) = 0.;
        ddcHelper::get<Theta_cov, Rho_cov>(G) = ddcHelper::get<Theta_cov, Rho_cov>(G_2D);
        ddcHelper::get<Theta_cov, Theta_cov>(G) = ddcHelper::get<Theta_cov, Theta_cov>(G_2D);
        ddcHelper::get<Theta_cov, Phi_cov>(G) = 0.;
        ddcHelper::get<Phi_cov, Rho_cov>(G) = 0.;
        ddcHelper::get<Phi_cov, Theta_cov>(G) = 0.;
        double const R_value = ddc::get<R>(m_mapping_2d(PositionCoordinate(coord)));
        ddcHelper::get<Phi_cov, Phi_cov>(G) = R_value * R_value;
        return G;
    }

    /**
     * @brief Compute the inverse metric tensor associated with the mapping at a given position in space.
     *
     * @param[in] coord
     * 				The coordinate where we evaluate the metric tensor.
     * @return inverse_metric_tensor
     * 				A DTensor object containing the value of the inverse of the metric tensor.
     */
    KOKKOS_FUNCTION DTensor<Dims, Dims> inverse(CoordArg const& coord) const
    {
        // The CartDims are not truly cartesian but the metric tensor is equal to identity on the sub-set of dimensions
        using CartDims = ddc::to_type_seq_t<typename Curvilinear2DToCartesian::CoordResult>;
        using CartDims_cov = vector_index_set_dual_t<CartDims>;
        IdentityTensor<double, CartDims, CartDims> id;
        InverseJacobianMatrix<Curvilinear2DToCartesian> get_inverse_jacobian(m_mapping_2d);
        DTensor<Dims2D, CartDims_cov> inv_J = get_inverse_jacobian(coord);
        DTensor<Dims2D, Dims2D> G_inv_2D
                = tensor_mul(index<'i', 'j'>(inv_J), index<'j', 'k'>(id), index<'l', 'k'>(inv_J));
        DTensor<Dims, Dims> G_inv;
        ddcHelper::get<Rho, Rho>(G_inv) = ddcHelper::get<Rho, Rho>(G_inv_2D);
        ddcHelper::get<Rho, Theta>(G_inv) = ddcHelper::get<Rho, Theta>(G_inv_2D);
        ddcHelper::get<Rho, Phi>(G_inv) = 0.;
        ddcHelper::get<Theta, Rho>(G_inv) = ddcHelper::get<Theta, Rho>(G_inv_2D);
        ddcHelper::get<Theta, Theta>(G_inv) = ddcHelper::get<Theta, Theta>(G_inv_2D);
        ddcHelper::get<Theta, Phi>(G_inv) = 0.;
        ddcHelper::get<Phi, Rho>(G_inv) = 0.;
        ddcHelper::get<Phi, Theta>(G_inv) = 0.;
        double const R_value = ddc::get<R>(m_mapping_2d(PositionCoordinate(coord)));
        ddcHelper::get<Phi, Phi>(G_inv) = 1. / (R_value * R_value);
        return G_inv;
    }
};
