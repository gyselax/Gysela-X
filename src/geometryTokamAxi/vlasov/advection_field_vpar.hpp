// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/ddc.hpp>

#include "ddc_alias_inline_functions.hpp"
#include "ddc_aliases.hpp"
#include "deriv_details.hpp"
#include "geometry.hpp"
#include "indexed_tensor.hpp"
#include "lie_poisson_bracket.hpp"
#include "toroidal_metric_tensor_evaluator.hpp"
#include "toroidal_to_cartesian.hpp"
#include "vector_index_tools.hpp"


template <class CurvilinearMapping, class IdxRangeB, class IdxRangeAdvecFieldVpar>
class AdvectionFieldVpar
{
    // Check that template parameters match expectations
    static_assert(is_mapping_v<CurvilinearMapping>);
    static_assert(
            (std::is_same_v<typename CurvilinearMapping::CoordArg, CoordTor2D>)&&(
                    std::is_same_v<typename CurvilinearMapping::CoordResult, Coord<R, Z>>),
            "Expecting a mapping from (rho, theta) to (R,Z)");
    static_assert(ddc::is_discrete_domain_v<IdxRangeAdvecFieldVpar>);

private:
    static constexpr bool is_axisymmetric
            = !ddc::in_tags_v<GridPhi, ddc::to_type_seq_t<IdxRangeAdvecFieldVpar>>;
    static constexpr bool is_B_3D = ddc::in_tags_v<GridPhi, ddc::to_type_seq_t<IdxRangeB>>;

    // Choose types based on whether this is the 5D or the axisymmetric case
    using CoordSpatial = std::conditional_t<is_axisymmetric, CoordTor2D, CoordTor3D>;
    using IdxRangeSpatial = std::conditional_t<is_axisymmetric, IdxRangeTor2D, IdxRangeTor3D>;
    using IdxRangeBstar = std::conditional_t<
            is_B_3D,
            IdxRange<Species, GridTor1, GridTor2, GridTor3, GridVpar>,
            IdxRange<
                    Species,
                    GridTor1,
                    GridTor2,
                    GridVpar>>; //VG [TODO] Replace as soon as corrected in `deriv_details.hpp` by
    //VG// using IdxRangeBstar = detail::combine_t<IdxRange<Species>, IdxRangeB, IdxRange<GridVpar>>;
    using IdxAdvecFieldVpar = typename IdxRangeAdvecFieldVpar::discrete_element_type;
    using IdxSpatial = typename IdxRangeSpatial::discrete_element_type;
    using IdxBstar = typename IdxRangeBstar::discrete_element_type;
    using IdxB = typename IdxRangeB::discrete_element_type;

    //VG//using IdxRangeFDistrib
    //VG//        = std::conditional_t<is_axisymmetric, IdxRangeSpTor2DV2D, IdxRangeSpTor3DV2D>;
    //VG:TODO DELETE//using IdxRangeFDistrib = IdxRangeSpTor2DV2D; //VG// TODO: DELETE
    //VG:TODO DELETE//using IdxFDistrib = typename IdxRangeFDistrib::discrete_element_type;

    using ToroidalToCartesianMapping = ToroidalToCartesian<CurvilinearMapping, Phi, X, Y>;
    using ToroidalToCartesianMetricTensorEvaluator
            = MetricTensorEvaluator<ToroidalToCartesianMapping, CoordSpatial>;

    ToroidalToCartesianMapping const& m_mapping;
    ToroidalToCartesianMetricTensorEvaluator m_get_metric;
    LiePoissonBracket<ToroidalToCartesianMapping, CoordSpatial> m_calculate_poisson_bracket;

    DVectorField<IdxRangeB, VectorIndexSet<Rho, Theta, Phi>> const& m_B_contra;
    DVectorField<IdxRangeBstar, VectorIndexSet<Rho, Theta, Phi>> const& m_Bstar_contra;
    DVectorField<IdxRangeB, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const& m_gradB_cov;
    DVectorField<IdxRangeSpatial, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const& m_gradPhi_cov;

public:
    explicit AdvectionFieldVpar(
            ToroidalToCartesianMapping const& mapping,
            DVectorField<IdxRangeB, VectorIndexSet<Rho, Theta, Phi>> const& B_contra,
            DVectorField<IdxRangeBstar, VectorIndexSet<Rho, Theta, Phi>> const& Bstar_contra,
            DVectorField<IdxRangeB, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const& gradB_cov,
            DVectorField<IdxRangeSpatial, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> const&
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
        CoordSpatial coord_point = ddc::coordinate(itor2d);
        //--> Bstar norm (by using the contravariant components of Bstar)
        double Bstar_norm_point = norm(m_get_metric(coord_point), Bstar_contra_point);
        //--> bstars.gradx^i
        DVector<Rho, Theta, Phi> bstar_contra_point = Bstar_contra_point / Bstar_norm_point;
        //--> bstar.gradB
        DVector<Rho_cov, Theta_cov, Phi_cov> gradB_cov_point = m_gradB_cov(itor2d);
        double bstars_dot_gradB
                = tensor_mul(index<'i'>(bstar_contra_point), index<'i'>(gradB_cov_point));
        //--> bstar.gradPhi
        DVector<Rho_cov, Theta_cov, Phi_cov> gradPhi_cov_point = m_gradPhi_cov(itor2d);
        double bstars_dot_gradPhi
                = tensor_mul(index<'i'>(bstar_contra_point), index<'i'>(gradPhi_cov_point));
        //--> vE.gradx^i = 1/Bstars [Phi,x^i]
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
        DVector<Rho, Theta, Phi> vE_contra_point(
                vE_gradrho_point,
                vE_gradtheta_point,
                vE_gradphi_point); //VG: [TODO] Could be simplified by (as soon as possible in gyselalibxx):
        //VG: [TODO] IdentityTensor<
        //VG: [TODO]     double,
        //VG: [TODO]     VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>,
        //VG: [TODO]     VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
        //VG: [TODO]     identity;
        //VG: [TODO] DVector<Rho_cov, Theta_cov, Phi_cov> gradPhi_cov_point = m_gradPhi_cov(itor2d);
        //VG: [TODO] DVector<Rho, Theta, Phi> B_contra_point = m_B_contra(itor2d);
        //VG: [TODO] DVector<Rho_cov, Theta_cov, Phi_cov> vE_contra_point = m_calculate_poisson_bracket(
        //VG: [TODO]         gradPhi_cov_point,
        //VG: [TODO]         identity,
        //VG: [TODO]         B_contra_point,
        //VG: [TODO]         coord_point);
        //--> vE.gradB
        double vE_dot_gradB = tensor_mul(index<'i'>(vE_contra_point), index<'i'>(gradB_cov_point));
        //--> Return:  -mus * bstars.gradB - qs * bstars.gradPhi + ms * vpars * vE.gradB / Bnorm
        double vpars = ddc::coordinate(IdxVpar(isptor2dv2d));
        double mus = ddc::coordinate(IdxMu(isptor2dv2d));
        double qs = charge(IdxSp(isptor2dv2d));
        double ms = mass(IdxSp(isptor2dv2d));
        double Bnorm_point = norm(m_get_metric(coord_point), m_B_contra(itor2d));
        return -mus * bstars_dot_gradB - qs * bstars_dot_gradPhi
               + ms * vpars * vE_dot_gradB / Bnorm_point;
    }


    void operator()(DFieldSpTor2DV2D advectionfield_vpar) const
    {
        IdxRangeAdvecFieldVpar idxrange_sptor2dv2d = get_idx_range(advectionfield_vpar);
        ddc::parallel_for_each(
                Kokkos::DefaultExecutionSpace(),
                idxrange_sptor2dv2d,
                KOKKOS_CLASS_LAMBDA(IdxAdvecFieldVpar const isptor2dv2d) {
                    advectionfield_vpar(isptor2dv2d) = (*this)(isptor2dv2d);
                });
    }
};


//VG [TODO] Create a class AdvectionVpar including the following steps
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
