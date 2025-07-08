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
    static_assert(is_accessible_v<Kokkos::DefaultExecutionSpace,
                                  CurvilinearMapping>);

private:
    static constexpr bool is_axisymmetric
            = !ddc::in_tags_v<GridPhi, ddc::to_type_seq_t<IdxRangeAdvecFieldVpar>>;
    static constexpr bool is_B_3D = ddc::in_tags_v<GridPhi, ddc::to_type_seq_t<IdxRangeB>>;

    // Choose types based on whether this is the 5D or the axisymmetric case
    using CoordSpatial = std::conditional_t<is_axisymmetric, CoordTor2D, CoordTor3D>;
    using IdxRangeSpatial = std::conditional_t<is_axisymmetric, IdxRangeTor2D, IdxRangeTor3D>;
    using IdxRangeBstar = ddc::cartesian_prod_t<IdxRange<Species>, IdxRangeB, IdxRange<GridVpar>>;
    using IdxAdvecFieldVpar = typename IdxRangeAdvecFieldVpar::discrete_element_type;
    using IdxSpatial = typename IdxRangeSpatial::discrete_element_type;
    using IdxBstar = typename IdxRangeBstar::discrete_element_type;
    using IdxB = typename IdxRangeB::discrete_element_type;

    using IdxRangeAdvecFieldVparWithoutTor1
            = ddc::remove_dims_of_t<IdxRangeAdvecFieldVpar, GridTor1>;
    //VG//using IdxRangeFDistrib
    //VG//        = std::conditional_t<is_axisymmetric, IdxRangeSpTor2DV2D, IdxRangeSpTor3DV2D>;
    //VG:TODO DELETE//using IdxRangeFDistrib = IdxRangeSpTor2DV2D; //VG// TODO: DELETE
    //VG:TODO DELETE//using IdxFDistrib = typename IdxRangeFDistrib::discrete_element_type;

    using ToroidalToCartesianMapping = ToroidalToCartesian<CurvilinearMapping, Phi, X, Y>;
    using ToroidalToCartesianMetricTensorEvaluator
            = MetricTensorEvaluator<ToroidalToCartesianMapping, CoordSpatial>;

    ToroidalToCartesianMapping m_mapping;
    ToroidalToCartesianMetricTensorEvaluator m_get_metric;
    LiePoissonBracket<ToroidalToCartesianMapping, CoordSpatial> m_calculate_poisson_bracket;

    DVectorField<IdxRangeB, VectorIndexSet<Rho, Theta, Phi>> m_B_contra;
    DVectorField<IdxRangeBstar, VectorIndexSet<Rho, Theta, Phi>> m_Bstar_contra;
    DVectorField<IdxRangeB, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> m_gradB_cov;
    DVectorField<IdxRangeSpatial, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> m_gradPhi_cov;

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
        //VG// [Question] Is the change at each iteration of gradPhi_cov taken into account in this case
        , m_gradPhi_cov(gradPhi_cov) {};

    KOKKOS_FUNCTION double operator()(IdxSpTor2DV2D const isptor2dv2d) const
    {
        IdxTor2D itor2d(isptor2dv2d);
        IdxSpTor2DVpar isptor2dvpar(isptor2dv2d);
        DVector<Rho_cov, Theta_cov, Phi_cov> const Identity_rho_cov(1., 0., 0.);
        DVector<Rho_cov, Theta_cov, Phi_cov> const Identity_theta_cov(0., 1., 0.);
        DVector<Rho_cov, Theta_cov, Phi_cov> const Identity_phi_cov(0., 0., 1.);
        DVector<Rho, Theta, Phi> Bstar_contra_point = m_Bstar_contra(isptor2dvpar);
        //VG//std::cout << ddcHelper::get<Rho>(m_Bstar_contra) << std::endl;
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
        //VG// [TODO] Simplify in one call with the new version of Lie Bracket available in Gyselalibxx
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
        double advecfield_point = -mus * bstars_dot_gradB - qs * bstars_dot_gradPhi
                                  + ms * vpars * vE_dot_gradB / Bnorm_point;
        return advecfield_point;
    }


    void operator()(DFieldSpTor2DV2D advectionfield_vpar) const
    {
        IdxRangeAdvecFieldVpar idxrange_advecvpar = get_idx_range(advectionfield_vpar);
        IdxRangeAdvecFieldVparWithoutTor1 const idxrange_advecvpar_notor1(idxrange_advecvpar);

        IdxRangeTor1 idxrange_tor1(idxrange_advecvpar);
        IdxTor1 idxtor1_firstpoint(idxrange_tor1.front());
        double coord_tor1_min = ddc::coordinate(idxtor1_firstpoint);
        //--> In the case of first point is equal to O-point, this point must be excluded
        // because it is a singular point (Jacobian=0)
        if (coord_tor1_min < 1.e-15) {
            IdxRangeAdvecFieldVpar const idxrange_advecvpar_no_Opoint(
                    idxrange_tor1.remove_first(IdxStepTor1(1)),
                    idxrange_advecvpar_notor1);
            idxrange_advecvpar = idxrange_advecvpar_no_Opoint;
        }
        ddc::parallel_for_each(
                Kokkos::DefaultExecutionSpace(),
                idxrange_advecvpar,
                KOKKOS_CLASS_LAMBDA(IdxAdvecFieldVpar const idx_advecfieldvpar) {
                    advectionfield_vpar(idx_advecfieldvpar) = (*this)(idx_advecfieldvpar);
                });
        //VG// [TODO] Add a specific treatment for Opoint. The advection field is currently fixed to 0.
        //VG// Anyway you will have to pay ATTENTION to MPI decomposition.
        if (coord_tor1_min < 1.e-15) {
            IdxRangeAdvecFieldVpar const idxrange_advecvpar_Opoint(
                    idxrange_tor1.take_first(IdxStepTor1(1)),
                    idxrange_advecvpar_notor1);
            ddc::parallel_for_each(
                    Kokkos::DefaultExecutionSpace(),
                    idxrange_advecvpar_Opoint,
                    KOKKOS_CLASS_LAMBDA(IdxAdvecFieldVpar const idx_advecfieldvpar) {
                        advectionfield_vpar(idx_advecfieldvpar) = 0.;
                    });
        }
    }
};


//VG [TODO] Create a class AdvectionVpar including the following steps
//VG//SplineVparBuilder spline_builder_adv_field_vpar(idxrange_sptor2Dv2D_tor2Dsplit);
//VG//SplineVparEvaluator spline_eval_adv_field_vpar(extrapol_vpar_min, extrapol_vpar_max);
