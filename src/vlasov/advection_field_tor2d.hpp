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
    using IdxRangeBstar = detail::combine_t<IdxRange<Species>, IdxRangeB, IdxRange<GridVpar>>;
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


    KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> compute_vpar_gradtor3d(
            IdxFull const ispv2dtor2d) const
    {
        IdxSpatial ispatial(ispv2dtor2d);
        IdxBstar idx_bstar(ispv2dtor2d);
        DVector<Tor1, Tor2, Tor3> Bstar_contra_point = m_Bstar_contra(idx_bstar);
        CoordSpatial coord_point = ddc::coordinate(ispatial);
        //--> Bstar norm (by using the contravariant components of Bstar)
        double Bstar_norm_point = norm(m_get_metric(coord_point), Bstar_contra_point);
        //--> bstars.gradx^i with x^i = (rho,theta)
        DVector<Tor1, Tor2, Tor3> bstar_gradtor3d_point = Bstar_contra_point / Bstar_norm_point;
        //--> Compute Adv(rho,theta) = 1/sqrt(hat_As) * vpars * bstars.gradxi
        double hat_As = mass(IdxSp(ispv2dtor2d));
        double inv_sqrt_hatAs = 1. / Kokkos::sqrt(hat_As);
        double vpars = ddc::coordinate(IdxVpar(ispv2dtor2d));
        DVector<Tor1, Tor2, Tor3> vpar_gradtor3d_point
                = inv_sqrt_hatAs * vpars * bstar_gradtor3d_point;
        return vpar_gradtor3d_point;
    }


    KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> compute_vExB_gradtor3d(
            IdxFull const ispv2dtor2d,
            DVectorConstField<IdxRangeSpatial, Tor3DBasis_cov> const gradPhi_cov) const
    {
        IdxSpatial ispatial(ispv2dtor2d);
        IdxBstar idx_bstar(ispv2dtor2d);
        IdentityTensor<double, Tor3DBasis, Tor3DBasis_cov> id;
        DVector<Tor1, Tor2, Tor3> Bstar_contra_point = m_Bstar_contra(idx_bstar);
        CoordSpatial coord_point = ddc::coordinate(ispatial);
        //--> Bstar norm (by using the contravariant components of Bstar)
        double Bstar_norm_point = norm(m_get_metric(coord_point), Bstar_contra_point);
        //--> vE.gradx^i = 1/Bstars [Tor3, x^i] with x^i = (rho,theta)
        DVector<Tor1, Tor2, Tor3> vExB_gradtor3d_point = m_calculate_poisson_bracket(
                                                                 gradPhi_cov(ispatial),
                                                                 id,
                                                                 m_B_contra(ispatial),
                                                                 coord_point)
                                                         / Bstar_norm_point;
        return vExB_gradtor3d_point;
    }


    KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> compute_vD_gradtor3d(IdxFull const ispv2dtor2d) const
    {
        IdxSpatial ispatial(ispv2dtor2d);
        IdxBstar idx_bstar(ispv2dtor2d);
        IdentityTensor<double, Tor3DBasis, Tor3DBasis_cov> id;
        DVector<Tor1, Tor2, Tor3> Bstar_contra_point = m_Bstar_contra(idx_bstar);
        CoordSpatial coord_point = ddc::coordinate(ispatial);
        //--> Bstar norm (by using the contravariant components of Bstar)
        double Bstar_norm_point = norm(m_get_metric(coord_point), Bstar_contra_point);
        // --> Compute covariant coordinates of grad B
        DVector<Rho_cov, Theta_cov, Phi_cov> gradB_cov_point = m_gradB_cov(ispatial);
        //--> vD.gradx^i = (vpars^2 + mus B)/(hat_Zs * Bpars B) [B, x^i]
        double hat_Zs = charge(IdxSp(ispv2dtor2d));
        double vpars = ddc::coordinate(IdxVpar(ispv2dtor2d));
        double mus = ddc::coordinate(IdxMu(ispv2dtor2d));
        double Bnorm_point = norm(m_get_metric(coord_point), m_B_contra(ispatial));
        double coeff_vD
                = (vpars * vpars + mus * Bnorm_point) / (hat_Zs * Bstar_norm_point * Bnorm_point);
        DVector<Tor1, Tor2, Tor3> vD_gradtor3d_point = m_calculate_poisson_bracket(
                gradB_cov_point,
                id,
                m_B_contra(ispatial),
                coord_point);
        return coeff_vD * vD_gradtor3d_point;
    }


    KOKKOS_FUNCTION DVector<Rho, Theta> operator()(
            IdxFull const ispv2dtor2d,
            DVectorConstField<IdxRangeSpatial, Tor3DBasis_cov> const gradPhi_cov,
            bool const parallel_drift_flag = true) const
    {
        double parallel_drift = parallel_drift_flag ? 1. : 0.;

        //--> vpar.gradx^i = 1/sqrt(hat_As) * vpars * bstars.gradx^i with x^i = (rho,theta)
        DVector<Tor1, Tor2, Tor3> vpar_gradtor3d_point = compute_vpar_gradtor3d(ispv2dtor2d);
        //--> vE.gradx^i = 1/Bstars [Tor3, x^i] with x^i = (rho,theta)
        DVector<Tor1, Tor2, Tor3> vExB_gradtor3d_point
                = compute_vExB_gradtor3d(ispv2dtor2d, gradPhi_cov);
        //--> vD.gradx^i = (vpars^2 + mus B)/(hat_Zs * Bpars B) [B, x^i]
        DVector<Tor1, Tor2, Tor3> vD_gradtor3d_point = compute_vD_gradtor3d(ispv2dtor2d);
        //--> Compute Adv(rho,theta) = vpar.gradxi + vE.gradxi + vD.gradxi
        //    with gradxi=(gradrho,gradtheta)
        //VG// [TODO] Attention the last term of eq (49) of Peter's Note is missing in the case of
        //VG// not(parallel_drift) i.e: (m_s vpar^2) / (q_s B Bstar) * mu0 J_perp · gradx^i
        DVector<Tor1, Tor2, Tor3> advectionfield_gradtor3d_point
                = parallel_drift * vpar_gradtor3d_point + vExB_gradtor3d_point + vD_gradtor3d_point;
        DVector<Tor1, Tor2> advectionfield_point(
                ddcHelper::get<Tor1>(advectionfield_gradtor3d_point),
                ddcHelper::get<Tor2>(advectionfield_gradtor3d_point));

        return advectionfield_point;
    }


    void operator()(
            DVectorField<IdxRangeAdvecFieldRhoTheta, VectorIndexSet<Rho, Theta>> advectionfield,
            DVectorConstField<IdxRangeSpatial, Tor3DBasis_cov> const gradPhi_cov,
            bool const parallel_drift_flag = true) const
    {
        IdxRangeAdvecFieldRhoTheta idxrange_advector2d = get_idx_range(advectionfield);
        IdxRangeAdvecFieldRhoThetaWithoutTor1 const idxrange_advector2d_notor1(idxrange_advector2d);

        IdxRangeTor1 idxrange_tor1(idxrange_advector2d);
        IdxTor1 idx_tor1_Opoint(idxrange_tor1.front());
        double coord_tor1_min = ddc::coordinate(idx_tor1_Opoint);

        IdxRangeAdvecFieldRhoTheta const idxrange_advector2d_no_Opoint(
                idxrange_tor1.remove_first(IdxStepTor1(1)),
                idxrange_advector2d_notor1);
        IdxRangeAdvecFieldRhoTheta const idxrange_advector2d_Opoint(
                idxrange_tor1.take_first(IdxStepTor1(1)),
                idxrange_advector2d_notor1);
        IdxRangeAdvecFieldRhoTheta const idxrange_advector2d_first_ring(
                idxrange_tor1.take_first(IdxStepTor1(2)).remove_first(IdxStepTor1(1)),
                idxrange_advector2d_notor1);
        IdxTor1 const idx_tor1_first_ring(idxrange_advector2d_first_ring.front());

        // Test if the first points on R correspond to the O-point.
        bool const first_row_is_o_point = (coord_tor1_min < 1e-15); //VG// Must be changed

        //--> In the case of first point is equal to O-point, this point must be excluded
        // because it is a singular point (Jacobian=0)
        if (first_row_is_o_point) {
            idxrange_advector2d = idxrange_advector2d_no_Opoint;
        }
        const std::source_location location = std::source_location::current();
        ddc::parallel_for_each(
                location.function_name(),
                Kokkos::DefaultExecutionSpace(),
                idxrange_advector2d,
                KOKKOS_CLASS_LAMBDA(IdxAdvecFieldRhoTheta const idx_advector2d) {
                    auto advecfield_tor2d_point
                            = (*this)(idx_advector2d, gradPhi_cov, parallel_drift_flag);
                    //VG: [TODO] See if possible to simplify
                    ddcHelper::get<Tor1>(advectionfield)(idx_advector2d)
                            = ddcHelper::get<Tor1>(advecfield_tor2d_point);
                    ddcHelper::get<Tor2>(advectionfield)(idx_advector2d)
                            = ddcHelper::get<Tor2>(advecfield_tor2d_point);
                });

        //--> Special treatment for the O-point: we averaged the value around the O-point
        if (first_row_is_o_point) {
            // We put 0 for this value because this value is directly recomputed in bsl_advection_polar.hpp
            // as we use version of the operator where we only give advection_field_rtheta: the advection field in (rho,theta).
            // In this case value at the O-point is computed as an averaged of the last point
            // [ATTENTION] This option is not a good one for the vD term
            // [TODO] Change to give the value of advection_field_xy_centre + advection_field_rtheta(without_0point)
            // or directly give advction_field_xy for all the domain
            IdxRangeTor2 idxrange_tor2(idxrange_advector2d_Opoint);
            ddc::parallel_fill(
                    Kokkos::DefaultExecutionSpace(),
                    ddcHelper::get<Tor1>(advectionfield)[idxrange_advector2d_Opoint],
                    0.);
            ddc::parallel_fill(
                    Kokkos::DefaultExecutionSpace(),
                    ddcHelper::get<Tor2>(advectionfield)[idxrange_advector2d_Opoint],
                    0.);
        };
    }
};
