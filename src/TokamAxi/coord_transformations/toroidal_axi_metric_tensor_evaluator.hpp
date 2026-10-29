// SPDX-License-Identifier: MIT
#pragma once

#include <type_traits>

#include "coord_transformation_tools.hpp"
#include "coordinates_cartesian.hpp"
#include "coordinates_cylindrical.hpp"
#include "cylindrical_to_cartesian.hpp"
#include "ddc_aliases.hpp"
#include "geometry_tokamaxi.hpp"
#include "indexed_tensor.hpp"
#include "inverse_jacobian_matrix.hpp"
#include "metric_tensor_evaluator.hpp"
#include "static_tensors.hpp"
#include "tensor.hpp"
#include "toroidal_axi_to_cartesian.hpp"
#include "vector_index_tools.hpp"
#include "view.hpp"

/**
 * @brief An operator for calculating the metric tensor for the transformation from toroidal to cartesian coordinates, 
 *  in the axi-symmetric case, i.e R, Z only depend on (\rho,\theta) curvilinear coordinates.
 * @f$ x(\rho, \theta, \varphi) = R(\rho, \theta) \cos(\varphi), @f$
 * 
 * @f$ y(\rho, \theta, \varphi) = - R(\rho, \theta) \sin(\varphi), @f$
 * 
 * @f$ z(\rho, \theta, \varphi) = Z(\rho, \theta) @f$
 * 
 * where the Jacobian matrix coefficients are defined by
 * @f$ J^x_{\;\rho}({\rho, \theta, \varphi)} = \frac{\partial x}{\partial \rho} = {\cos(\varphi) \partial_\rho R(\rho, \theta) @f$ 
 * 
 * @f$ J^x_{\;\theta}({\rho, \theta, \varphi)} = \frac{\partial x}{\partial \theta} = \cos(\varphi) \partial_\theta R(\rho, \theta) @f$ 
 * 
 * @f$ J^x_{\;\varphi}({\rho, \theta, \varphi)} = - R(\rho, \theta) \sin(\varphi) @f$
 *  
 * @f$ J^y_{\;\rho}({\rho, \theta, \varphi)} = - \sin(\varphi) \partial_\rho R(\rho, \theta) @f$
 *  
 * @f$ J^y_{\;\theta}({\rho, \theta, \varphi)} = - \sin(\varphi) \partial_\theta R(\rho, \theta) @f$ 
 * 
 * @f$ J^y_{\;\varphi}({\rho, \theta, \varphi)} = - R(\rho, \theta) \cos(\varphi) @f$
 * 
 * @f$ J^z_{\;\rho}({\rho, \theta, \varphi)} = \partial_\rho Z(\rho, \theta) @f$ 
 * 
 * @f$ J^z_{\;\theta}({\rho, \theta, \varphi)} = \partial_\theta Z(\rho, \theta) @f$ 
 * 
 * @f$ J^z_{\;\varphi}({\rho, \theta, \varphi)} = 0 @f$ 
 * 
 * @tparam Mapping The mapping providing the Jacobian operator.
 * @tparam PositionCoordinate The coordinate type where the metric tensor can be evaluated.
 */
template <class Toroidal3DToCartesianMapping>
class MetricTensorEvaluator<
        Toroidal3DToCartesianMapping,
        typename Toroidal3DToCartesianMapping::CoordArg2D>
{
    using Mapping = Toroidal3DToCartesianMapping;
    using Toroidal2DToRZ = typename Toroidal3DToCartesianMapping::Toroidal2DToRZ;
    using CoordArg2D = Toroidal2DToRZ::CoordArg;

    static_assert(is_mapping_v<Mapping>);
    static_assert(is_mapping_v<Toroidal2DToRZ>);
    static_assert(has_jacobian_v<Toroidal2DToRZ>);
    static_assert(
            (is_covariant_vector_index_set_v<ddc::to_type_seq_t<typename Mapping::CoordResult>>)&&(
                    is_contravariant_vector_index_set_v<
                            ddc::to_type_seq_t<typename Mapping::CoordResult>>),
            "The metric tensor can only be calculated from the Jacobian for coordinate "
            "transformations which map to the Cartesian space.");

    using Dims2D = typename Mapping::Dims2D;
    using Dims2D_cov = typename Mapping::Dims2D_cov;

public:
    /// Contra- and covariant dimensions of the tensor
    using Dims = typename Mapping::Dims;
    using Dims_cov = typename Mapping::Dims_cov;

    /// The type of a contravariant vector associated with this mapping.
    using ContravariantVectorType = DTensor<Dims>;

    /// The type of a covariant vector associated with this mapping.
    using CovariantVectorType = DTensor<vector_index_set_dual_t<Dims>>;

    /// The type of a coordinate associated with this mapping (assumed to be 2D due to the axisymmetry)
    using CoordArg = CoordArg2D;

    // Types used to store the pre-computed metric
    struct DimStorage
    {
        double coeff_11, coeff_12, coeff_22, coeff_33;
    };
    using IdxRangePrecomp = IdxRangeTor2D;
    using IdxPrecomp = IdxTor2D;
    using StorageType = Field<DimStorage, IdxRangePrecomp>;
    using StorageMemType = FieldMem<DimStorage, IdxRangePrecomp>;

private:
    Toroidal2DToRZ m_mapping_rhotheta_to_RZ;
    MetricTensorEvaluator<Toroidal2DToRZ, CoordArg2D> m_metric_tensor_rhotheta_to_RZ;
    StorageType m_precomputed;

public:
    /**
     * @brief A constructor for the metric tensor operator with caching.
     *
     * @param[in] mapping The mapping which can be used to calculate the Jacobian.
     * @param[in] precompute_alloc Memory to store the pre-compute the metric tensor.
     */
    explicit MetricTensorEvaluator(Mapping mapping, StorageMemType& precompute_alloc)
        : m_mapping_rhotheta_to_RZ(mapping.get_mapping_rhotheta_to_RZ())
        , m_metric_tensor_rhotheta_to_RZ(m_mapping_rhotheta_to_RZ)
        , m_precomputed(precompute_alloc)
    {
        (*this)(m_precomputed);
    }

    void operator()(StorageType& metric)
    {
        const std::source_location location = std::source_location::current();
        ddc::parallel_for_each(
                location.function_name(),
                Kokkos::DefaultExecutionSpace(),
                get_idx_range(metric),
                KOKKOS_CLASS_LAMBDA(IdxPrecomp const idx) {
                    CoordArg const coord_point = ddc::coordinate(idx);
                    DTensor<Dims_cov, Dims_cov> const metric_point = (*this)(coord_point);
                    // Only store the 4 distinct non-zero terms
                    metric(idx).coeff_11 = ddcHelper::get<Rho_cov, Rho_cov>(metric_point);
                    metric(idx).coeff_12 = ddcHelper::get<Rho_cov, Theta_cov>(metric_point);
                    metric(idx).coeff_22 = ddcHelper::get<Theta_cov, Theta_cov>(metric_point);
                    metric(idx).coeff_33 = ddcHelper::get<Phi_cov, Phi_cov>(metric_point);
                });
    }

    /**
     * @brief Compute the metric tensor associated with the mapping at a given position in space.
     *
     * The metric tensor matrix is defined as:
     * @f$ G = (J_{\mathcal{F}})^T J_{\mathcal{F}} @f$.
     * with @f$ J_{\mathcal{F}} @f$ the Jacobian matrix.
     * 
     * So, the @f$ g_{ij} @f$ components of the metric tensor @f$ G @f$ are:
     * 
     * @f$ g_{\;\rho\rho} = (\partial_\rho R)^2 + (\partial_\rho Z)^2 @f$ 
     * 
     * @f$ g_{\;\rho\theta} = \partial_\rho R  \partial_\theta R + \partial_\rho Z \partial_\theta Z @f$
     * 
     * @f$ g_{\;\rho\varphi} = 0 @f$
     *
     * @f$ g_{\;\theta\rho} = g_{\;\rho\theta} @f$
     * 
     * @f$ g_{\;\theta\theta} = (\partial_\theta R)^2 + (\partial_\theta Z)^2 @f$ 
     * 
     * @f$ g_{\;\theta\varphi} = 0 @f$
     * 
     * @f$ g_{\;\varphi\rho} = 0 @f$
     * 
     * @f$ g_{\;\varphi\theta} = 0 @f$
     * 
     * @f$ g_{\;\varphi\varphi} = R^2 @f$
     * 
     * @param[in] coord
     * 				The coordinate where we evaluate the metric tensor.
     * @return metric_tensor
     * 				A DTensor object containing the value of the metric tensor.
     */
    KOKKOS_FUNCTION DTensor<Dims_cov, Dims_cov> operator()(CoordArg const& coord) const
    {
        DTensor<Dims2D_cov, Dims2D_cov> G_2D = m_metric_tensor_rhotheta_to_RZ(coord);
        DTensor<Dims_cov, Dims_cov> G;
        ddcHelper::get<Rho_cov, Rho_cov>(G) = ddcHelper::get<Rho_cov, Rho_cov>(G_2D);
        ddcHelper::get<Rho_cov, Theta_cov>(G) = ddcHelper::get<Rho_cov, Theta_cov>(G_2D);
        ddcHelper::get<Rho_cov, Phi_cov>(G) = 0.;
        ddcHelper::get<Theta_cov, Rho_cov>(G) = ddcHelper::get<Theta_cov, Rho_cov>(G_2D);
        ddcHelper::get<Theta_cov, Theta_cov>(G) = ddcHelper::get<Theta_cov, Theta_cov>(G_2D);
        ddcHelper::get<Theta_cov, Phi_cov>(G) = 0.;
        ddcHelper::get<Phi_cov, Rho_cov>(G) = 0.;
        ddcHelper::get<Phi_cov, Theta_cov>(G) = 0.;
        double const varR = ddc::get<R>(m_mapping_rhotheta_to_RZ(CoordArg2D(coord)));
        ddcHelper::get<Phi_cov, Phi_cov>(G) = varR * varR;
        return G;
    }

    /**
     * @brief Accessor for the pre-computed metric tensor.
     * 
     * @param[in] idx Mesh index to be fetched.
     */
    template <ddc::concepts::discrete_element IdxType>
    KOKKOS_FUNCTION DTensor<Dims_cov, Dims_cov> operator()(IdxType const& idx) const
    {
        if constexpr (std::is_same_v<IdxPrecomp, IdxType>) {
            DTensor<Dims_cov, Dims_cov> G;
            ddcHelper::get<Rho_cov, Rho_cov>(G) = m_precomputed(idx).coeff_11;
            ddcHelper::get<Rho_cov, Theta_cov>(G) = m_precomputed(idx).coeff_12;
            ddcHelper::get<Rho_cov, Phi_cov>(G) = 0.;
            ddcHelper::get<Theta_cov, Rho_cov>(G) = m_precomputed(idx).coeff_12;
            ddcHelper::get<Theta_cov, Theta_cov>(G) = m_precomputed(idx).coeff_22;
            ddcHelper::get<Theta_cov, Phi_cov>(G) = 0.;
            ddcHelper::get<Phi_cov, Rho_cov>(G) = 0.;
            ddcHelper::get<Phi_cov, Theta_cov>(G) = 0.;
            ddcHelper::get<Phi_cov, Phi_cov>(G) = m_precomputed(idx).coeff_33;
            return G;
        } else {
            return (*this)(ddc::coordinate(idx));
        }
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
        DTensor<Dims2D, Dims2D> G_inv_2D = m_metric_tensor_rhotheta_to_RZ.inverse(coord);
        DTensor<Dims, Dims> G_inv;
        ddcHelper::get<Rho, Rho>(G_inv) = ddcHelper::get<Rho, Rho>(G_inv_2D);
        ddcHelper::get<Rho, Theta>(G_inv) = ddcHelper::get<Rho, Theta>(G_inv_2D);
        ddcHelper::get<Rho, Phi>(G_inv) = 0.;
        ddcHelper::get<Theta, Rho>(G_inv) = ddcHelper::get<Theta, Rho>(G_inv_2D);
        ddcHelper::get<Theta, Theta>(G_inv) = ddcHelper::get<Theta, Theta>(G_inv_2D);
        ddcHelper::get<Theta, Phi>(G_inv) = 0.;
        ddcHelper::get<Phi, Rho>(G_inv) = 0.;
        ddcHelper::get<Phi, Theta>(G_inv) = 0.;
        double const varR = ddc::get<R>(m_mapping_rhotheta_to_RZ(CoordArg2D(coord)));
        ddcHelper::get<Phi, Phi>(G_inv) = 1. / (varR * varR);
        return G_inv;
    }

    /**
     * @brief Compute the inverse metric tensor associated with the mapping at a given position in space.
     *
     * @param[in] coord
     * 				The coordinate where we evaluate the metric tensor.
     * @return inverse_metric_tensor
     * 				A DTensor object containing the value of the inverse of the metric tensor.
     */
    template <ddc::concepts::discrete_element IdxType>
    KOKKOS_FUNCTION DTensor<Dims, Dims> inverse(IdxType const& idx) const
    {
        if constexpr (std::is_same_v<IdxPrecomp, IdxType>) {
            DTensor<Dims, Dims> G_inv;
            double det_2d = m_precomputed(idx).coeff_11 * m_precomputed(idx).coeff_22
                            - m_precomputed(idx).coeff_12 * m_precomputed(idx).coeff_12;
            ddcHelper::get<Rho, Rho>(G_inv) = m_precomputed(idx).coeff_22 / det_2d;
            ddcHelper::get<Rho, Theta>(G_inv) = -m_precomputed(idx).coeff_12 / det_2d;
            ddcHelper::get<Rho, Phi>(G_inv) = 0.;
            ddcHelper::get<Theta, Rho>(G_inv) = -m_precomputed(idx).coeff_12 / det_2d;
            ddcHelper::get<Theta, Theta>(G_inv) = m_precomputed(idx).coeff_11 / det_2d;
            ddcHelper::get<Theta, Phi>(G_inv) = 0.;
            ddcHelper::get<Phi, Rho>(G_inv) = 0.;
            ddcHelper::get<Phi, Theta>(G_inv) = 0.;
            ddcHelper::get<Phi, Phi>(G_inv) = 1. / m_precomputed(idx).coeff_33;
            return G_inv;
        } else {
            return this->inverse(ddc::coordinate(idx));
        }
    }
};
