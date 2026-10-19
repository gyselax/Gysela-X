// SPDX-License-Identifier: MIT
/**
 * @brief Compute the curl of a vector field in toroidal coordinates
 * using the generic Curl class from gyselalibxx and converting to contravariant components.
 */

#include "curl.hpp"
#include "curl_tokamaxi.hpp"
#include "geometry_tokamaxi.hpp"
#include "vector_mapper.hpp"

CurlTokamAxi::CurlTokamAxi(
        IPartialDerivativeCreator<IdxRangeTor2D, Rho> const& creator_partial_derivative_rho,
        IPartialDerivativeCreator<IdxRangeTor2D, Theta> const& creator_partial_derivative_theta,
        IPartialDerivativeCreator<IdxRangeTor2D, Phi> const& creator_partial_derivative_phi,
        DConstFieldTor2D jacobian,
        ToroidalAxiToCartesianMapping const& mapping,
        MetricTensorEvaluator<ToroidalAxiToCartesianMapping, Coord<Rho, Theta>> const&
                metric_tensor_eval)
    : m_creator_gradient(
            creator_partial_derivative_rho,
            creator_partial_derivative_theta,
            creator_partial_derivative_phi)
    , m_jacobian(jacobian)
    , m_mapping(mapping)
    , m_metric_tensor_eval(metric_tensor_eval)
{
}

void CurlTokamAxi::operator()(
        DVectorField<IdxRangeTor2D, Tor3DBasis> curl_vec_contra,
        DVectorConstField<IdxRangeTor2D, Tor3DBasis> vec_contra) const
{
    IdxRangeTor2D idx_range = get_idx_range(curl_vec_contra);
    DVectorFieldMem<IdxRangeTor2D, Tor3DBasis_cov> vec_cov_alloc(idx_range);
    DVectorField<IdxRangeTor2D, Tor3DBasis_cov> vec_cov = get_field(vec_cov_alloc);

    MetricTensorEvaluator<ToroidalAxiToCartesianMapping, Coord<Rho, Theta>> const&
            metric_tensor_eval_proxy
            = m_metric_tensor_eval;

    // Get vec_cov
    const std::source_location location = std::source_location::current();
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            idx_range,
            KOKKOS_LAMBDA(IdxTor2D idx) {
                auto metric = metric_tensor_eval_proxy(ddc::coordinate(idx));
                ddcHelper::assign_vector_field_element(
                        vec_cov,
                        idx,
                        tensor_mul(index<'i', 'j'>(metric), index<'j'>(vec_contra(idx))));
            });


    // Compute partial derivatives for each component
    // For vec_cov_rho
    DVectorFieldMem<IdxRangeTor2D, Tor3DBasis_cov> d_vec_cov_rho_alloc(get_idx_range(vec_contra));
    DVectorField<IdxRangeTor2D, Tor3DBasis_cov> d_vec_cov_rho = get_field(d_vec_cov_rho_alloc);
    m_creator_gradient(d_vec_cov_rho, get_const_field(ddcHelper::get<Rho_cov>(vec_cov)));

    // For vec_cov_theta
    DVectorFieldMem<IdxRangeTor2D, Tor3DBasis_cov> d_vec_cov_theta_alloc(get_idx_range(vec_contra));
    DVectorField<IdxRangeTor2D, Tor3DBasis_cov> d_vec_cov_theta = get_field(d_vec_cov_theta_alloc);
    m_creator_gradient(d_vec_cov_theta, get_const_field(ddcHelper::get<Theta_cov>(vec_cov)));

    // For vec_cov_phi
    DVectorFieldMem<IdxRangeTor2D, Tor3DBasis_cov> d_vec_cov_phi_alloc(get_idx_range(vec_contra));
    DVectorField<IdxRangeTor2D, Tor3DBasis_cov> d_vec_cov_phi = get_field(d_vec_cov_phi_alloc);
    m_creator_gradient(d_vec_cov_phi, get_const_field(ddcHelper::get<Phi_cov>(vec_cov)));

    // Step 3: Create an instance of curl operator defined in curl.hpp
    Curl<ToroidalAxiToCartesianMapping> curl_op(m_mapping);

    // Step 4: For each point, create the partial derivatives tensor and call the curl operator
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            get_idx_range(vec_contra),
            KOKKOS_LAMBDA(IdxTor2D const idx) {
                Coord<Rho, Theta> coord_2d = ddc::coordinate(idx);
                // Construct 3D coordinate: Phi=0 for axisymmetric case
                Coord<Rho, Theta, Phi> coord_3d(coord_2d, Coord<Phi>(0.0));

                // Assemble the partial derivatives tensor: ∂(vec_cov_j)/∂ξ^k
                // The Curl class expects a tensor of type DTensor<CovBasisF, CovBasisSpatial>
                DTensor<Tor3DBasis_cov, Tor3DBasis_cov> partial_derivatives;

                // Fill the tensor with the computed partial derivatives
                ddcHelper::get<Rho_cov, Rho_cov>(partial_derivatives)
                        = ddcHelper::get<Rho_cov>(d_vec_cov_rho)(idx);
                ddcHelper::get<Rho_cov, Theta_cov>(partial_derivatives)
                        = ddcHelper::get<Theta_cov>(d_vec_cov_rho)(idx);
                ddcHelper::get<Rho_cov, Phi_cov>(partial_derivatives)
                        = ddcHelper::get<Phi_cov>(d_vec_cov_rho)(idx);

                ddcHelper::get<Theta_cov, Rho_cov>(partial_derivatives)
                        = ddcHelper::get<Rho_cov>(d_vec_cov_theta)(idx);
                ddcHelper::get<Theta_cov, Theta_cov>(partial_derivatives)
                        = ddcHelper::get<Theta_cov>(d_vec_cov_theta)(idx);
                ddcHelper::get<Theta_cov, Phi_cov>(partial_derivatives)
                        = ddcHelper::get<Phi_cov>(d_vec_cov_theta)(idx);

                ddcHelper::get<Phi_cov, Rho_cov>(partial_derivatives)
                        = ddcHelper::get<Rho_cov>(d_vec_cov_phi)(idx);
                ddcHelper::get<Phi_cov, Theta_cov>(partial_derivatives)
                        = ddcHelper::get<Theta_cov>(d_vec_cov_phi)(idx);
                ddcHelper::get<Phi_cov, Phi_cov>(partial_derivatives)
                        = ddcHelper::get<Phi_cov>(d_vec_cov_phi)(idx);

                // Call the curl operator to compute the CONTRAVARIANT curl
                // Note: The Curl class returns a contravariant tensor, not covariant!
                ddcHelper::assign_vector_field_element(
                        curl_vec_contra,
                        idx,
                        curl_op(partial_derivatives, coord_3d));
            });
}

void CurlTokamAxi::operator()(
        DVectorField<IdxRangeTor2D, Tor3DBasis_cov> curl_vec_cov,
        DVectorConstField<IdxRangeTor2D, Tor3DBasis> vec_contra) const
{
    DVectorFieldMem<IdxRangeTor2D, Tor3DBasis> curl_vec_contra_alloc(get_idx_range(curl_vec_cov));
    DVectorField<IdxRangeTor2D, Tor3DBasis> curl_vec_contra = get_field(curl_vec_contra_alloc);
    // Call the contravariant operator
    const_cast<CurlTokamAxi*>(this)->operator()(curl_vec_contra, vec_contra);

    // Step 2: Convert contravariant curl to covariant curl using the metric tensor
    MetricTensorEvaluator<ToroidalAxiToCartesianMapping, Coord<Rho, Theta>> const&
            metric_tensor_eval_proxy
            = m_metric_tensor_eval;

    const std::source_location location = std::source_location::current();
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            get_idx_range(curl_vec_cov),
            KOKKOS_LAMBDA(IdxTor2D idx) {
                // Convert the contravariant curl to covariant using the metric tensor
                auto metric = metric_tensor_eval_proxy(ddc::coordinate(idx));
                // Assign the result to curl_vec_cov
                ddcHelper::assign_vector_field_element(
                        curl_vec_cov,
                        idx,
                        tensor_mul(index<'i', 'j'>(metric), index<'j'>(curl_vec_contra(idx))));
            });
}
