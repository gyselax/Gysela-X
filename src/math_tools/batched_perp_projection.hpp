// SPDX-License-Identifier: MIT
/**
Compute for each A vector $\boldsymbol{A}$, its perpendicular component defined as 
\textcolor{red}{\boldsymbol{A}_\perp = \boldsymbol{A} - \left( \boldsymbol{A} \cdot \boldsymbol{b}\right) \boldsymbol{b}}
*/

#pragma once

#include "coordinates_torus.hpp"
#include "math_tools.hpp"

/**
 * @brief Compute the perpendicular component of a vector field with respect to the magnetic field.
 * 
 * The perpendicular component is defined as:
 * A_perp = A - (A · b) * b
 * where b is the unit vector in the direction of the magnetic field (b = B / |B|).
 * 
 * @tparam IdxRangeType The index range type for the vector fields.
 * @tparam Mapping The coordinate mapping type.
 * @tparam MetricTensorType The metric tensor evaluator type.
 */
template <class IdxRangeType, class Mapping, class MetricTensorType>
class BatchedPerpProjection
{
private:
    Mapping m_mapping;
    MetricTensorType const& m_metric_tensor_eval;
    DVectorConstField<IdxRangeType, Tor3DBasis> m_B_contra;
    DConstField<IdxRangeType> m_B_norm;

public:
    /**
     * @brief Constructor for BatchedPerpProjection.
     * 
     * @param mapping The coordinate mapping.
     * @param metric_tensor_eval The metric tensor evaluator.
     * @param B_contra The magnetic field contravariant components.
     * @param B_norm The magnetic field norm.
     */
    BatchedPerpProjection(
            Mapping const& mapping,
            MetricTensorType const& metric_tensor_eval,
            DVectorConstField<IdxRangeType, Tor3DBasis> const& B_contra,
            DConstField<IdxRangeType> const& B_norm)
        : m_mapping(mapping)
        , m_metric_tensor_eval(metric_tensor_eval)
        , m_B_contra(B_contra)
        , m_B_norm(B_norm)
    {
    }

    /**
     * @brief Compute the perpendicular component for contravariant vector fields.
     * 
     * @param[out] A_perp_contra The output perpendicular component (contravariant).
     * @param[in] A_contra The input vector field (contravariant).
     */
    void operator()(
            DVectorField<IdxRangeType, Tor3DBasis> A_perp_contra,
            DVectorConstField<IdxRangeType, Tor3DBasis> A_contra) const;
};

/**
 * @brief Implementation for contravariant vector fields.
 */
template <class IdxRangeType, class Mapping, class MetricTensorType>
void BatchedPerpProjection<IdxRangeType, Mapping, MetricTensorType>::operator()(
        DVectorField<IdxRangeType, Tor3DBasis> A_perp_contra,
        DVectorConstField<IdxRangeType, Tor3DBasis> A_contra) const
{
    using IdxType = typename IdxRangeType::discrete_element_type;
    IdxRangeType idx_range = get_idx_range(A_perp_contra);

    MetricTensorType const& metric_tensor_eval_proxy = m_metric_tensor_eval;
    DConstField<IdxRangeType> const& B_norm_proxy = m_B_norm;
    DVectorConstField<IdxRangeType, Tor3DBasis> const& B_contra_proxy = m_B_contra;

    const std::source_location location = std::source_location::current();
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            idx_range,
            KOKKOS_LAMBDA(IdxType idx) {
                // Get the metric tensor at this point
                auto metric = metric_tensor_eval_proxy(ddc::coordinate(idx));

                // Compute unit magnetic field vector b = B / |B|
                double B_norm_point = B_norm_proxy(idx);
                double inv_B_norm = 1.0 / B_norm_point;
                DVector<Tor1, Tor2, Tor3> b_contra;
                ddcHelper::get<Tor1>(b_contra)
                        = ddcHelper::get<Tor1>(B_contra_proxy)(idx) * inv_B_norm;
                ddcHelper::get<Tor2>(b_contra)
                        = ddcHelper::get<Tor2>(B_contra_proxy)(idx) * inv_B_norm;
                ddcHelper::get<Tor3>(b_contra)
                        = ddcHelper::get<Tor3>(B_contra_proxy)(idx) * inv_B_norm;

                // Compute A_par = A · b using the metric tensor
                double A_par = scalar_product(metric, A_contra(idx), b_contra);

                // Compute A_perp = A - (A · b) * b
                DVector<Tor1, Tor2, Tor3> A_contra_point = A_contra(idx);
                DVector<Tor1, Tor2, Tor3> A_perp_point;

                ddcHelper::get<Tor1>(A_perp_point) = ddcHelper::get<Tor1>(A_contra_point)
                                                     - A_par * ddcHelper::get<Tor1>(b_contra);
                ddcHelper::get<Tor2>(A_perp_point) = ddcHelper::get<Tor2>(A_contra_point)
                                                     - A_par * ddcHelper::get<Tor2>(b_contra);
                ddcHelper::get<Tor3>(A_perp_point) = ddcHelper::get<Tor3>(A_contra_point)
                                                     - A_par * ddcHelper::get<Tor3>(b_contra);

                // Assign the result
                ddcHelper::assign_vector_field_element(A_perp_contra, idx, A_perp_point);
            });
}
