// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/ddc.hpp>

#include "coordinates_torus.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "ddc_aliases.hpp"
#include "deriv_details.hpp"
#include "geometry_torus.hpp"
#include "indexed_tensor.hpp"
#include "species_info.hpp"
#include "toroidal_axi_metric_tensor_evaluator.hpp"
#include "toroidal_axi_to_cartesian.hpp"
#include "vector_index_tools.hpp"

template <
        class Toroidal3DToCartesianMapping,
        class IdxRangeB,
        class IdxRangeAdvecFieldTheta,
        class IdxRangeSpatial>
class AdvectionFieldParallel
{
    // Check that template parameters match expectations
    static_assert(is_mapping_v<Toroidal3DToCartesianMapping>);
    using Toroidal2DToRZ = typename Toroidal3DToCartesianMapping::Toroidal2DToRZ;
    static_assert(
            (std::is_same_v<typename Toroidal2DToRZ::CoordArg, CoordTor2D>)&&(
                    std::is_same_v<typename Toroidal2DToRZ::CoordResult, Coord<R, Z>>),
            "Expecting a mapping from (rho, theta) to (R,Z)");
    static_assert(ddc::is_discrete_domain_v<IdxRangeAdvecFieldTheta>);

private:
    using IdxAdvecFieldTheta = typename IdxRangeAdvecFieldTheta::discrete_element_type;
    using IdxSpatial = typename IdxRangeSpatial::discrete_element_type;
    using IdxB = typename IdxRangeB::discrete_element_type;

    using CoordSpatial = ddc::coordinate_of_t<IdxSpatial>;

    using IdxRangeAdvecFieldBatched
            = ddc::remove_dims_of_t<IdxRangeAdvecFieldTheta, GridTor1, GridTor2>;
    using IdxAdvecFieldBatched = typename IdxRangeAdvecFieldBatched::discrete_element_type;

    using ToroidalToCartesianMetricTensorEvaluator
            = MetricTensorEvaluator<Toroidal3DToCartesianMapping, CoordSpatial>;

public:
    using IdxFull = detail::combine_t<Idx<Species, GridVpar, GridMu>, IdxSpatial>;

private:
    Toroidal3DToCartesianMapping m_mapping;
    ToroidalToCartesianMetricTensorEvaluator m_get_metric;

    DVectorConstField<IdxRangeB, Tor3DBasis> m_B_contra;

public:
    explicit AdvectionFieldParallel(
            Toroidal3DToCartesianMapping const& mapping,
            DVectorConstField<IdxRangeB, Tor3DBasis> const& B_contra)
        : m_mapping(mapping)
        , m_get_metric(mapping)
        , m_B_contra(B_contra)
    {
    }

    KOKKOS_FUNCTION DVector<Theta> operator()(
            IdxFull const ispv2dtor2d) const
    {
        IdxSpatial ispatial(ispv2dtor2d);
        CoordSpatial coord_point = ddc::coordinate(ispatial);
        //--> b.gradtheta
        double Bnorm_point = norm(m_get_metric(coord_point), m_B_contra(ispatial));
        DVector<Tor1, Tor2, Tor3> b_contra_point = m_B_contra(ispatial) / Bnorm_point;
        DVector<Tor2> b_gradtheta_point(ddcHelper::get<Tor2>(b_contra_point));
        double hat_As = mass(IdxSp(ispv2dtor2d));
        double inv_sqrt_hatAs = 1. / Kokkos::sqrt(hat_As);
        double vpars = ddc::coordinate(IdxVpar(ispv2dtor2d));
        //--> Compute Adv(rho,theta) = 1/sqrt(hat_As) * vpars * bstars.gradtheta
        DVector<Theta> advectionfield_theta_point
                = inv_sqrt_hatAs * vpars * b_gradtheta_point;
        return advectionfield_theta_point;
    }


    void operator()(
            DVectorField<IdxRangeAdvecFieldTheta, VectorIndexSet<Theta>> advectionfield) const
    {
        IdxRangeAdvecFieldTheta idxrange_advectheta = get_idx_range(advectionfield);

        IdxRangeTor2 idxrange_theta(idxrange_advectheta);

        const std::source_location location = std::source_location::current();
        ddc::parallel_for_each(
                location.function_name(),
                Kokkos::DefaultExecutionSpace(),
                idxrange_advectheta,
                KOKKOS_CLASS_LAMBDA(IdxAdvecFieldTheta const idx_advectheta) {
                    auto advecfield_theta_point = (*this)(idx_advectheta);
                    ddcHelper::get<Theta>(advectionfield)(idx_advectheta)
                            = ddcHelper::get<Theta>(advecfield_theta_point);
                });
    }
};
