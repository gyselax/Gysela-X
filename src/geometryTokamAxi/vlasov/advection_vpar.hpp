// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/ddc.hpp>

#include "ddc_alias_inline_functions.hpp"
#include "ddc_aliases.hpp"
#include "geometry.hpp"
#include "indexed_tensor.hpp"
#include "lie_poisson_bracket.hpp"
#include "toroidal_metric_tensor_evaluator.hpp"
#include "toroidal_to_cartesian.hpp"
#include "vector_index_tools.hpp"


//TODO: EB//template <class CurvilinearMapping, class IdxRangeType>
//TODO: EB//class AdvectionVparField
//TODO: EB//{
//TODO: EB//private:
//TODO: EB//    using ToroidalToCartesianMapping = ToroidalToCartesian<CurvilinearMapping, Phi, X, Y>;
//TODO: EB//    using SpatialCoord = CoordTor2D;    //VG// TODO: DELETE
//TODO: EB//    //VG//using SpatialCoord = std::conditional_t<ddc::in_tags_v<GridPhi, ddc::to_type_seq_t<IdxRangeType>>, CoordTor3D, CoordTor2D>;
//TODO: EB//    using ToroidalToCartesianMetricTensorEvaluator = MetricTensorEvaluator<ToroidalToCartesianMapping, SpatialCoord>;
//TODO: EB//
//TODO: EB//    ToroidalToCartesianMapping const& m_mapping;
//TODO: EB//    ToroidalToCartesianMetricTensorEvaluator m_get_metric;
//TODO: EB//    LiePoissonBracket<ToroidalToCartesianMapping, SpatialCoord> m_calculate_poisson_bracket;
//TODO: EB//

template <class ToroidalToCartesianMapping, class ToroidalToCartesianMetricTensorEvaluator>
class AdvectionVparField
{
private:
    ToroidalToCartesianMapping const& m_mapping;
    ToroidalToCartesianMetricTensorEvaluator m_get_metric;
    LiePoissonBracket<ToroidalToCartesianMapping, CoordTor2D> m_calculate_poisson_bracket;

    DVectorFieldTor2D<Rho, Theta, Phi> const& m_B_contra;
    DVectorFieldSpTor2DVpar<Rho, Theta, Phi> const& m_Bstar_contra;
    DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const& m_gradB_cov;
    DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const& m_gradPhi_cov;

public:
    explicit AdvectionVparField(
            ToroidalToCartesianMapping const& mapping,
            DVectorFieldTor2D<Rho, Theta, Phi> const& B_contra,
            DVectorFieldSpTor2DVpar<Rho, Theta, Phi> const& Bstar_contra,
            DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const&
                    gradB_cov,
            DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const&
                    gradPhi_cov)
        : m_mapping(mapping)
        , m_get_metric(mapping)
        , m_calculate_poisson_bracket(mapping)
        , m_B_contra(B_contra)
        , m_Bstar_contra(Bstar_contra)
        , m_gradB_cov(gradB_cov)
        , m_gradPhi_cov(gradPhi_cov) {};

    KOKKOS_FUNCTION double operator()(IdxSpTor2DV2D const isptor2dv2d) const
    {
        IdxTor2D itor2d(isptor2dv2d);
        IdxSpTor2DVpar isptor2dvpar(isptor2dv2d);
        DVector<Rho_cov, Theta_cov, Phi_cov> const Identity_rho_cov(1., 0., 0.);
        DVector<Rho_cov, Theta_cov, Phi_cov> const Identity_theta_cov(0., 1., 0.);
        DVector<Rho_cov, Theta_cov, Phi_cov> const Identity_phi_cov(0., 0., 1.);
        DVector<Rho, Theta, Phi> Bstar_contra_point = m_Bstar_contra(isptor2dvpar);
        CoordTor1Tor2 coord_point = ddc::coordinate(itor2d);
        double Bstar_norm_point = norm(m_get_metric(coord_point), Bstar_contra_point);
        DVector<Rho, Theta, Phi> bstar_contra_point = Bstar_contra_point / Bstar_norm_point;
        DVector<Rho_cov, Theta_cov, Phi_cov> gradB_cov_point = m_gradB_cov(itor2d);
        double bstars_dot_gradB
                = tensor_mul(index<'i'>(bstar_contra_point), index<'i'>(gradB_cov_point));
        double vpars = ddc::coordinate(IdxVpar(isptor2dv2d));
        double mus = ddc::coordinate(IdxMu(isptor2dv2d));
        double qs = charge(IdxSp(isptor2dv2d));
        double ms = mass(IdxSp(isptor2dv2d));
        DVector<Rho_cov, Theta_cov, Phi_cov> gradPhi_cov_point = m_gradPhi_cov(itor2d);
        double bstars_dot_gradPhi
                = tensor_mul(index<'i'>(bstar_contra_point), index<'i'>(gradPhi_cov_point));
        // vE.gradx^i = 1/Bstars [Phi,x^i]
        DVector<Rho, Theta, Phi> B_contra_point = m_B_contra(itor2d);
        double vE_gradrho_point = m_calculate_poisson_bracket(
                gradPhi_cov_point,
                Identity_rho_cov,
                B_contra_point,
                coord_point);
        double vE_gradtheta_point = m_calculate_poisson_bracket(
                gradPhi_cov_point,
                Identity_theta_cov,
                B_contra_point,
                coord_point);
        double vE_gradphi_point = m_calculate_poisson_bracket(
                gradPhi_cov_point,
                Identity_phi_cov,
                B_contra_point,
                coord_point);
        DVector<Rho, Theta, Phi>
                vE_contra_point(vE_gradrho_point, vE_gradtheta_point, vE_gradphi_point);
        double vE_dot_gradB = tensor_mul(index<'i'>(vE_contra_point), index<'i'>(gradB_cov_point));
        double Bnorm_point = norm(m_get_metric(coord_point), m_B_contra(itor2d));
        return -mus * bstars_dot_gradB - qs * bstars_dot_gradPhi
               + ms * vpars * vE_dot_gradB / Bnorm_point;
    }


    void operator()(DFieldSpTor2DV2D advection_field_vpar) const
    {
        IdxRangeSpTor2DV2D idxrange_sptor2dv2d = get_idx_range(advection_field_vpar);
        ddc::parallel_for_each(
                Kokkos::DefaultExecutionSpace(),
                idxrange_sptor2dv2d,
                KOKKOS_LAMBDA(IdxSpTor2DV2D const isptor2dv2d) {
                    advection_field_vpar(isptor2dv2d) = (*this)(isptor2dv2d);
                });
    }
};

//VG//SplineVparBuilder spline_builder_adv_field_vpar(idxrange_sptor2Dv2D_tor2Dsplit);
//VG//SplineVparEvaluator spline_eval_adv_field_vpar(extrapol_vpar_min, extrapol_vpar_max);

//VG////-------------------------------------------------------------------
//VG//// Initialisation of the Advection field for vpar advection
//VG////-------------------------------------------------------------------
//VG//DFieldMemSpTor2DV2D advectionvpar_field_alloc(idxrange_sptor2Dv2D_tor2Dsplit);
//VG//DFieldSpTor2DV2D advectionvpar_field(get_field(advectionvpar_field_alloc));
//VG//using IdxRangeSpTor2DMuAdvecVpar
//VG//        = ddc::replace_dim_of_t<IdxRangeSpTor2DV2D, GridVpar, ddc::Deriv<Vpar>>;
//VG//DFieldMem<IdxRangeSpTor2DMuAdvecVpar> advectionvpar_field_deriv_vpar_min_alloc(
//VG//        spline_builder_adv_field_vpar.batched_derivs_xmin_domain(
//VG//                idxrange_sptor2Dv2D_tor2Dsplit));
//VG//DFieldMem<IdxRangeSpTor2DMuAdvecVpar> advectionvpar_field_deriv_vpar_max_alloc(
//VG//        spline_builder_adv_field_vpar.batched_derivs_xmax_domain(
//VG//                idxrange_sptor2Dv2D_tor2Dsplit));
//VG//DField<IdxRangeSpTor2DMuAdvecVpar> advectionvpar_field_deriv_vpar_min(
//VG//        advectionvpar_field_deriv_vpar_min_alloc);
//VG//DField<IdxRangeSpTor2DMuAdvecVpar> advectionvpar_field_deriv_vpar_max(
//VG//        advectionvpar_field_deriv_vpar_max_alloc);
//VG//// initialise the advection field A(vpar) = 0.0
//VG//ddc::parallel_fill(advectionvpar_field, 0.0);
//VG//// initialise the derivative of the advection field dA(vpar) = 0.0 at the boundaries
//VG//ddc::parallel_fill(advectionvpar_field_deriv_vpar_min, 0.0);
//VG//ddc::parallel_fill(advectionvpar_field_deriv_vpar_max, 0.0);

//VG//// Create a vpar advection operator
//VG//// --> Create a spline interpolator in vpar direction
//VG//// [TODO] Delete this unuseful interpolator (must be done in gyselalibxx)
//VG////        Must be replaced by spline_builder_vpar, spline_eval_vpar
//VG//PreallocatableSplineInterpolator const spline_interpolator_vpar(
//VG//        spline_builder_vpar,
//VG//        spline_eval_vpar,
//VG//        idxrange_sptor2Dv2D_tor2Dsplit);
//VG//AdvectionVpar vpar_advection(
//VG//        spline_interpolator_vpar,
//VG//        spline_builder_adv_field_vpar,
//VG//        spline_eval_adv_field_vpar,
//VG//        characteristic_timestepper);