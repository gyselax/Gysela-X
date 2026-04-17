// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/ddc.hpp>

#include "coordinates_torus.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "ddc_aliases.hpp"
#include "deriv_details.hpp"
#include "geometry_torus.hpp"
#include "indexed_tensor.hpp"
#include "lie_poisson_bracket.hpp"
#include "species_info.hpp"
#include "toroidal_axi_metric_tensor_evaluator.hpp"
#include "toroidal_axi_to_cartesian.hpp"
#include "vector_index_tools.hpp"

template <
        class Toroidal3DToCartesianMapping,
        class IdxRangeB,
        class IdxRangeAdvecFieldRhoTheta,
        class IdxRangeSpatial>
class AdvectionFieldTor2D
{
    // Check that template parameters match expectations
    static_assert(is_mapping_v<Toroidal3DToCartesianMapping>);
    using Toroidal2DToRZ = typename Toroidal3DToCartesianMapping::Toroidal2DToRZ;
    static_assert(
            (std::is_same_v<typename Toroidal2DToRZ::CoordArg, CoordTor2D>)&&(
                    std::is_same_v<typename Toroidal2DToRZ::CoordResult, Coord<R, Z>>),
            "Expecting a mapping from (rho, theta) to (R,Z)");
    static_assert(ddc::is_discrete_domain_v<IdxRangeAdvecFieldRhoTheta>);

private:
    using IdxRangeBstar = ddc::cartesian_prod_t<IdxRange<Species>, IdxRangeB, IdxRange<GridVpar>>;
    using IdxAdvecFieldRhoTheta = typename IdxRangeAdvecFieldRhoTheta::discrete_element_type;
    using IdxSpatial = typename IdxRangeSpatial::discrete_element_type;
    using IdxBstar = typename IdxRangeBstar::discrete_element_type;
    using IdxB = typename IdxRangeB::discrete_element_type;

    using CoordSpatial = ddc::coordinate_of_t<IdxSpatial>;

    using IdxRangeAdvecFieldRhoThetaWithoutTor1
            = ddc::remove_dims_of_t<IdxRangeAdvecFieldRhoTheta, GridTor1>;
    using IdxRangeAdvecFieldBatched
            = ddc::remove_dims_of_t<IdxRangeAdvecFieldRhoTheta, GridTor1, GridTor2>;
    using IdxAdvecFieldBatched = typename IdxRangeAdvecFieldBatched::discrete_element_type;

    using ToroidalToCartesianMetricTensorEvaluator
            = MetricTensorEvaluator<Toroidal3DToCartesianMapping, CoordSpatial>;

public:
    using IdxFull = detail::combine_t<Idx<Species, GridVpar, GridMu>, IdxSpatial>;

private:
    Toroidal3DToCartesianMapping m_mapping;
    ToroidalToCartesianMetricTensorEvaluator m_get_metric;
    LiePoissonBracket<Toroidal3DToCartesianMapping, CoordSpatial> m_calculate_poisson_bracket;

    DVectorConstField<IdxRangeB, Tor3DBasis> m_B_contra;
    DVectorConstField<IdxRangeBstar, Tor3DBasis> m_Bstar_contra;
    DVectorConstField<IdxRangeB, Tor3DBasis_cov> m_gradB_cov;

public:
    explicit AdvectionFieldTor2D(
            Toroidal3DToCartesianMapping const& mapping,
            DVectorConstField<IdxRangeB, Tor3DBasis> const& B_contra,
            DVectorConstField<IdxRangeBstar, Tor3DBasis> const& Bstar_contra,
            DVectorConstField<IdxRangeB, Tor3DBasis_cov> const& gradB_cov)
        : m_mapping(mapping)
        , m_get_metric(mapping)
        , m_calculate_poisson_bracket(mapping)
        , m_B_contra(B_contra)
        , m_Bstar_contra(Bstar_contra)
        , m_gradB_cov(gradB_cov)
    {
    }

    KOKKOS_FUNCTION DVector<Rho, Theta> operator()(
            IdxFull const ispv2dtor2d,
            DVectorConstField<IdxRangeSpatial, Tor3DBasis_cov> const gradPhi_cov) const;

    void operator()(
            DVectorField<IdxRangeAdvecFieldRhoTheta, VectorIndexSet<Rho, Theta>> advectionfield,
            DVectorConstField<IdxRangeSpatial, Tor3DBasis_cov> const gradPhi_cov) const;
};
