// SPDX-License-Identifier: MIT
/**
 * @brief Compute the curl of a vector field in toroidal coordinates
 * using the generic Curl class from gyselalibxx and converting to contravariant components.
 */

#pragma once

#include <memory>
#include <stdexcept>

#include "aliases_coordtransform_tokamaxi.hpp"
#include "curl.hpp"
#include "geometry_tokamaxi.hpp"
#include "gradient_creator.hpp"
#include "ipartial_derivative.hpp"
#include "toroidal_axi_metric_tensor_evaluator.hpp"
#include "toroidal_axi_to_cartesian.hpp"

class CurlTokamAxi
{
private:
    GradientCreator<IdxRangeTor2D, Rho, Theta, Phi> const m_creator_gradient;
    DConstFieldTor2D m_jacobian;
    ToroidalAxiToCartesianMapping m_mapping;
    MetricTensorEvaluator<ToroidalAxiToCartesianMapping, Coord<Rho, Theta>> m_metric_tensor_eval;

public:
    CurlTokamAxi(
            IPartialDerivativeCreator<IdxRangeTor2D, Rho> const& creator_partial_derivative_rho,
            IPartialDerivativeCreator<IdxRangeTor2D, Theta> const& creator_partial_derivative_theta,
            IPartialDerivativeCreator<IdxRangeTor2D, Phi> const& creator_partial_derivative_phi,
            DConstFieldTor2D jacobian,
            ToroidalAxiToCartesianMapping const& mapping,
            MetricTensorEvaluator<ToroidalAxiToCartesianMapping, Coord<Rho, Theta>> const&
                    metric_tensor_eval);

    void operator()(
            DVectorField<IdxRangeTor2D, Tor3DBasis_cov> curl_vec_cov,
            DVectorConstField<IdxRangeTor2D, Tor3DBasis> vec_contra) const;

    void operator()(
            DVectorField<IdxRangeTor2D, Tor3DBasis> curl_vec_contra,
            DVectorConstField<IdxRangeTor2D, Tor3DBasis> vec_contra) const;
};
