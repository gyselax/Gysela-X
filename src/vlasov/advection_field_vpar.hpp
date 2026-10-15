// SPDX-License-Identifier: MIT
#pragma once

#include <ddc/ddc.hpp>

#include "Bstar.hpp"
#include "coord_transformation_tools.hpp"
#include "coordinates_cylindrical.hpp"
#include "coordinates_torus.hpp"
#include "ddc_aliases.hpp"
#include "geometry_torus.hpp"
#include "geometry_velocity.hpp"
#include "metric_tensor_evaluator.hpp"
#include "species_info.hpp"
#include "toroidal_axi_to_cartesian.hpp"


template <
        class Toroidal3DToCartesianMapping,
        class IdxRangeB,
        class IdxRangeAdvecFieldVpar,
        class IdxRangeSpatial>
class AdvectionFieldVpar
{
    // Check that template parameters match expectations
    static_assert(is_mapping_v<Toroidal3DToCartesianMapping>);
    using Toroidal2DToRZ = typename Toroidal3DToCartesianMapping::Toroidal2DToRZ;
    static_assert(
            (std::is_same_v<typename Toroidal2DToRZ::CoordArg, CoordTor2D>)&&(
                    std::is_same_v<typename Toroidal2DToRZ::CoordResult, Coord<R, Z>>),
            "Expecting a mapping from (rho, theta) to (R,Z)");
    static_assert(ddc::is_discrete_domain_v<IdxRangeAdvecFieldVpar>);
    static_assert(is_accessible_v<Kokkos::DefaultExecutionSpace, Toroidal3DToCartesianMapping>);

private:
    using IdxSpatial = typename IdxRangeSpatial::discrete_element_type;
    using CoordSpatial = ddc::coordinate_of_t<IdxSpatial>;

    using IdxRangeBstar = ddc::combine_t<IdxRange<Species>, IdxRangeB, IdxRange<GridVpar>>;
    using IdxRangeGradGryoPhi
            = ddc::combine_t<IdxRange<Species>, IdxRangeSpatial, IdxRange<GridMu>>;
    using IdxAdvecFieldVpar = typename IdxRangeAdvecFieldVpar::discrete_element_type;
    using IdxBstar = typename IdxRangeBstar::discrete_element_type;
    using IdxGradGryoPhi = typename IdxRangeGradGryoPhi::discrete_element_type;
    using IdxB = typename IdxRangeB::discrete_element_type;
    using BstarOp = Bstar<Toroidal3DToCartesianMapping, IdxRangeBstar>;

    using ToroidalToCartesianMetricTensorEvaluator
            = MetricTensorEvaluator<Toroidal3DToCartesianMapping, CoordSpatial>;

public:
    using IdxFull = IdxAdvecFieldVpar;

private:
    Toroidal3DToCartesianMapping m_mapping;
    ToroidalToCartesianMetricTensorEvaluator m_get_metric;

    DVectorConstField<IdxRangeB, Tor3DBasis> m_B_contra;
    DConstField<IdxRangeSpatial> m_jacobian;
    DVectorConstField<IdxRangeB, Tor3DBasis_cov> m_gradB_cov;
    BstarOp m_Bstar_op;


public:
    explicit AdvectionFieldVpar(
            Toroidal3DToCartesianMapping const& mapping,
            ToroidalToCartesianMetricTensorEvaluator const& get_metric,
            DVectorConstField<IdxRangeB, Tor3DBasis> const& B_contra,
            DConstField<IdxRangeSpatial> const& jacobian,
            DVectorConstField<IdxRangeB, Tor3DBasis_cov> const& gradB_cov,
            BstarOp Bstar_op)
        : m_mapping(mapping)
        , m_get_metric(get_metric)
        , m_B_contra(B_contra)
        , m_jacobian(jacobian)
        , m_gradB_cov(gradB_cov)
        , m_Bstar_op(Bstar_op)
    {
        // Do not treat the case rhomin=0.
        assert(ddc::coordinate(get_idx_range<GridTor1>(B_contra).front()) > 1e-15);
    }

    /**
     * @brief Computes the coefficient for the advection in vpar at a given mesh point.
     *
     * @param[in] isptor2dv2d Index of that point.
     * @param[in] grad_gyroPhi_cov_tor2Dsplit Covariant gradient of the gyroaverage of Phi, distributed in space.
     *
     * @return advecfield_point Advection coefficient.
     */
    KOKKOS_FUNCTION double operator()(
            IdxFull const isptor2dv2d,
            DVectorConstField<IdxRangeGradGryoPhi, Tor3DBasis_cov> const
                    grad_gyroPhi_cov_tor2Dsplit) const
    {
        IdxSpatial itor2d(isptor2dv2d);
        IdxBstar idx_Bstar(isptor2dv2d);
        IdxGradGryoPhi idx_gradPhi(isptor2dv2d);

        DTensor<Tor3DBasis_cov, Tor3DBasis_cov> const metric = m_get_metric(itor2d);
        double const jacobian = m_jacobian(itor2d);
        double const B_norm_point = norm(metric, m_B_contra(itor2d));
        double const Bstar_parallel_point = m_Bstar_op.get_Bstar_parallel(idx_Bstar);
        DVector<Tor1_cov, Tor2_cov, Tor3_cov> const B_cov_point
                = tensor_mul(index<'i', 'j'>(metric), index<'j'>(m_B_contra(itor2d)));

        //--> bstars.gradx^i
        DVector<Tor1, Tor2, Tor3> Bstar_contra_point = m_Bstar_op.get_Bstar_contra(idx_Bstar);
        DVector<Tor1, Tor2, Tor3> bstar_contra_point = Bstar_contra_point / Bstar_parallel_point;

        //--> bstar.gradB
        DVector<Tor1_cov, Tor2_cov, Tor3_cov> const gradB_cov_point = m_gradB_cov(itor2d);
        double bstars_dot_gradB
                = tensor_mul(index<'i'>(bstar_contra_point), index<'i'>(gradB_cov_point));
        //--> bstar.gradPhi
        DVector<Tor1_cov, Tor2_cov, Tor3_cov> const grad_gyroPhi_cov_point
                = grad_gyroPhi_cov_tor2Dsplit(idx_gradPhi);
        double bstars_dot_gradPhi
                = tensor_mul(index<'i'>(bstar_contra_point), index<'i'>(grad_gyroPhi_cov_point));

        //--> vE.gradB
        double const coeff = 1 / (B_norm_point * jacobian * Bstar_parallel_point);
        double const vE_dot_gradB
                = coeff
                  * (ddcHelper::get<Tor1_cov>(gradB_cov_point)
                             * (ddcHelper::get<Tor2_cov>(B_cov_point)
                                        * ddcHelper::get<Tor3_cov>(grad_gyroPhi_cov_point)
                                - ddcHelper::get<Tor3_cov>(B_cov_point)
                                          * ddcHelper::get<Tor2_cov>(grad_gyroPhi_cov_point))
                     + ddcHelper::get<Tor2_cov>(gradB_cov_point)
                               * (ddcHelper::get<Tor3_cov>(B_cov_point)
                                          * ddcHelper::get<Tor1_cov>(grad_gyroPhi_cov_point)
                                  - ddcHelper::get<Tor1_cov>(B_cov_point)
                                            * ddcHelper::get<Tor3_cov>(grad_gyroPhi_cov_point))
                     + ddcHelper::get<Tor3_cov>(gradB_cov_point)
                               * (ddcHelper::get<Tor1_cov>(B_cov_point)
                                          * ddcHelper::get<Tor2_cov>(grad_gyroPhi_cov_point)
                                  - ddcHelper::get<Tor2_cov>(B_cov_point)
                                            * ddcHelper::get<Tor1_cov>(grad_gyroPhi_cov_point)));

        //--> Return:  - mus / sqrt(hat_As) * bstars.gradB -
        //             hat_Zs / sqrt(hat_As) * bstars.gradPhi + vpars * vE.gradB / B_norm
        double vpars = ddc::coordinate(IdxVpar(idx_Bstar));
        double mus = ddc::coordinate(IdxMu(isptor2dv2d));
        double hat_Zs = charge(IdxSp(idx_Bstar));
        double hat_As = mass(IdxSp(idx_Bstar));
        double inv_sqrt_hatAs = 1. / Kokkos::sqrt(hat_As);
        double advecfield_point = -mus * inv_sqrt_hatAs * bstars_dot_gradB
                                  - hat_Zs * inv_sqrt_hatAs * bstars_dot_gradPhi
                                  + vpars * vE_dot_gradB / B_norm_point;

        return advecfield_point;
    }

    /**
     * @brief Computes the coefficient for the advection in vpar on the whole mesh.
     *
     * @param[out] advectionfield_vpar Field to be filled.
     * @param[in] grad_gyroPhi_cov_tor2Dsplit Covariant gradient of the gyroaverage of Phi, distributed in space.
     */
    void operator()(
            Field<double, IdxRangeAdvecFieldVpar> advectionfield_vpar,
            DVectorConstField<IdxRangeGradGryoPhi, Tor3DBasis_cov> const
                    grad_gyroPhi_cov_tor2Dsplit) const
    {
        IdxRangeAdvecFieldVpar idxrange_advecvpar = get_idx_range(advectionfield_vpar);

        const std::source_location location = std::source_location::current();
        ddc::parallel_for_each(
                location.function_name(),
                Kokkos::DefaultExecutionSpace(),
                idxrange_advecvpar,
                KOKKOS_CLASS_LAMBDA(IdxAdvecFieldVpar const idx_advecfieldvpar) {
                    advectionfield_vpar(idx_advecfieldvpar)
                            = (*this)(idx_advecfieldvpar, grad_gyroPhi_cov_tor2Dsplit);
                });
    }
};
