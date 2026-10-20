// SPDX-License-Identifier: MIT
/**
 * @brief Compute the curl of a vector field in toroidal coordinates
 * using the generic Curl class from gyselalibxx and converting to contravariant components.
 */

#pragma once

#include <memory>
#include <stdexcept>

#include "coordinates_torus.hpp"
#include "curl.hpp"
#include "gradient_creator.hpp"
#include "ipartial_derivative.hpp"
#include "vector_mapper.hpp"

template <class IdxRangeType, class Mapping, class MetricTensorType>
class BatchedCurl
{
private:
    GradientCreator<IdxRangeType, Tor1, Tor2, Tor3> const m_creator_gradient;
    Mapping m_mapping;
    MetricTensorType const& m_metric_tensor_eval;

public:
    BatchedCurl(
            IPartialDerivativeCreator<IdxRangeType, Tor1> const& creator_partial_derivative_tor1,
            IPartialDerivativeCreator<IdxRangeType, Tor2> const& creator_partial_derivative_tor2,
            IPartialDerivativeCreator<IdxRangeType, Tor3> const& creator_partial_derivative_tor3,
            Mapping const& mapping,
            MetricTensorType const& metric_tensor_eval)
        : m_creator_gradient(
                creator_partial_derivative_tor1,
                creator_partial_derivative_tor2,
                creator_partial_derivative_tor3)
        , m_mapping(mapping)
        , m_metric_tensor_eval(metric_tensor_eval)
    {
    }

    void operator()(
            DVectorField<IdxRangeType, Tor3DBasis_cov> curl_vec_cov,
            DVectorConstField<IdxRangeType, Tor3DBasis> vec_contra) const;

    void operator()(
            DVectorField<IdxRangeType, Tor3DBasis> curl_vec_contra,
            DVectorConstField<IdxRangeType, Tor3DBasis> vec_contra) const;
};


template <class IdxRangeType, class Mapping, class MetricTensorType>
void BatchedCurl<IdxRangeType, Mapping, MetricTensorType>::operator()(
        DVectorField<IdxRangeType, Tor3DBasis> curl_vec_contra,
        DVectorConstField<IdxRangeType, Tor3DBasis> vec_contra) const
{
    using IdxType = typename IdxRangeType::discrete_element_type;
    IdxRangeType idx_range = get_idx_range(curl_vec_contra);
    DVectorFieldMem<IdxRangeType, Tor3DBasis_cov> vec_cov_alloc(idx_range);
    DVectorField<IdxRangeType, Tor3DBasis_cov> vec_cov = get_field(vec_cov_alloc);

    MetricTensorType const& metric_tensor_eval_proxy = m_metric_tensor_eval;

    // Get vec_cov
    const std::source_location location = std::source_location::current();
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            idx_range,
            KOKKOS_LAMBDA(IdxType idx) {
                auto metric = metric_tensor_eval_proxy(ddc::coordinate(idx));
                ddcHelper::assign_vector_field_element(
                        vec_cov,
                        idx,
                        tensor_mul(index<'i', 'j'>(metric), index<'j'>(vec_contra(idx))));
            });


    // Compute partial derivatives for each component
    // For vec_cov_tor1
    DVectorFieldMem<IdxRangeType, Tor3DBasis_cov> d_vec_cov_tor1_alloc(get_idx_range(vec_contra));
    DVectorField<IdxRangeType, Tor3DBasis_cov> d_vec_cov_tor1 = get_field(d_vec_cov_tor1_alloc);
    m_creator_gradient(d_vec_cov_tor1, get_const_field(ddcHelper::get<Tor1_cov>(vec_cov)));

    // For vec_cov_tor2
    DVectorFieldMem<IdxRangeType, Tor3DBasis_cov> d_vec_cov_tor2_alloc(get_idx_range(vec_contra));
    DVectorField<IdxRangeType, Tor3DBasis_cov> d_vec_cov_tor2 = get_field(d_vec_cov_tor2_alloc);
    m_creator_gradient(d_vec_cov_tor2, get_const_field(ddcHelper::get<Tor2_cov>(vec_cov)));

    // For vec_cov_tor3
    DVectorFieldMem<IdxRangeType, Tor3DBasis_cov> d_vec_cov_tor3_alloc(get_idx_range(vec_contra));
    DVectorField<IdxRangeType, Tor3DBasis_cov> d_vec_cov_tor3 = get_field(d_vec_cov_tor3_alloc);
    m_creator_gradient(d_vec_cov_tor3, get_const_field(ddcHelper::get<Tor3_cov>(vec_cov)));

    // Step 3: Create an instance of curl operator defined in curl.hpp
    Curl<Mapping> curl_op(m_mapping);

    // Step 4: For each point, create the partial derivatives tensor and call the curl operator
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            get_idx_range(vec_contra),
            KOKKOS_LAMBDA(IdxType const idx) {
                Coord<Tor1, Tor2, Tor3> coord_3d;

                if constexpr (IdxType::size() == 3) {
                    coord_3d = ddc::coordinate(idx);
                } else {
                    Coord<Tor1, Tor2> coord_2d = ddc::coordinate(idx);
                    // Construct 3D coordinate: Tor3=0 for axisymmetric case
                    coord_3d = Coord<Tor1, Tor2, Tor3>(coord_2d, Coord<Tor3>(0.0));
                }

                // Assemble the partial derivatives tensor: ∂(vec_cov_j)/∂ξ^k
                // The Curl class expects a tensor of type DTensor<CovBasisF, CovBasisSpatial>
                DTensor<Tor3DBasis_cov, Tor3DBasis_cov> partial_derivatives;

                // Fill the tensor with the computed partial derivatives
                ddcHelper::get<Tor1_cov, Tor1_cov>(partial_derivatives)
                        = ddcHelper::get<Tor1_cov>(d_vec_cov_tor1)(idx);
                ddcHelper::get<Tor1_cov, Tor2_cov>(partial_derivatives)
                        = ddcHelper::get<Tor2_cov>(d_vec_cov_tor1)(idx);
                ddcHelper::get<Tor1_cov, Tor3_cov>(partial_derivatives)
                        = ddcHelper::get<Tor3_cov>(d_vec_cov_tor1)(idx);

                ddcHelper::get<Tor2_cov, Tor1_cov>(partial_derivatives)
                        = ddcHelper::get<Tor1_cov>(d_vec_cov_tor2)(idx);
                ddcHelper::get<Tor2_cov, Tor2_cov>(partial_derivatives)
                        = ddcHelper::get<Tor2_cov>(d_vec_cov_tor2)(idx);
                ddcHelper::get<Tor2_cov, Tor3_cov>(partial_derivatives)
                        = ddcHelper::get<Tor3_cov>(d_vec_cov_tor2)(idx);

                ddcHelper::get<Tor3_cov, Tor1_cov>(partial_derivatives)
                        = ddcHelper::get<Tor1_cov>(d_vec_cov_tor3)(idx);
                ddcHelper::get<Tor3_cov, Tor2_cov>(partial_derivatives)
                        = ddcHelper::get<Tor2_cov>(d_vec_cov_tor3)(idx);
                ddcHelper::get<Tor3_cov, Tor3_cov>(partial_derivatives)
                        = ddcHelper::get<Tor3_cov>(d_vec_cov_tor3)(idx);

                // Call the curl operator to compute the CONTRAVARIANT curl
                // Note: The Curl class returns a contravariant tensor, not covariant!
                ddcHelper::assign_vector_field_element(
                        curl_vec_contra,
                        idx,
                        curl_op(partial_derivatives, coord_3d));
            });
}

template <class IdxRangeType, class Mapping, class MetricTensorType>
void BatchedCurl<IdxRangeType, Mapping, MetricTensorType>::operator()(
        DVectorField<IdxRangeType, Tor3DBasis_cov> curl_vec_cov,
        DVectorConstField<IdxRangeType, Tor3DBasis> vec_contra) const
{
    using IdxType = typename IdxRangeType::discrete_element_type;
    DVectorFieldMem<IdxRangeType, Tor3DBasis> curl_vec_contra_alloc(get_idx_range(curl_vec_cov));
    DVectorField<IdxRangeType, Tor3DBasis> curl_vec_contra = get_field(curl_vec_contra_alloc);
    // Call the contravariant operator
    const_cast<BatchedCurl*>(this)->operator()(curl_vec_contra, vec_contra);

    // Step 2: Convert contravariant curl to covariant curl using the metric tensor
    MetricTensorType const& metric_tensor_eval_proxy = m_metric_tensor_eval;

    const std::source_location location = std::source_location::current();
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            get_idx_range(curl_vec_cov),
            KOKKOS_LAMBDA(IdxType idx) {
                // Convert the contravariant curl to covariant using the metric tensor
                auto metric = metric_tensor_eval_proxy(ddc::coordinate(idx));
                // Assign the result to curl_vec_cov
                ddcHelper::assign_vector_field_element(
                        curl_vec_cov,
                        idx,
                        tensor_mul(index<'i', 'j'>(metric), index<'j'>(curl_vec_contra(idx))));
            });
}
