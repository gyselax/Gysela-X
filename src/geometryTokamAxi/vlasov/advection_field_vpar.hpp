// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/ddc.hpp>

#include "ddc_alias_inline_functions.hpp"
#include "ddc_aliases.hpp"
#include "deriv_details.hpp"
#include "geometry_tokamaxi.hpp"
#include "indexed_tensor.hpp"
#include "lie_poisson_bracket.hpp"
#include "static_tensors.hpp"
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
    static_assert(is_accessible_v<Kokkos::DefaultExecutionSpace, CurvilinearMapping>);

private:
    //VG//// Defined if axisymmetric or not (this could be used if we decide to generalise
    //VG//static constexpr bool is_axisymmetric
    //VG//        = !ddc::in_tags_v<GridTor3, ddc::to_type_seq_t<IdxRangeAdvecFieldVpar>>;
    //VG//static constexpr bool is_B_3D = ddc::in_tags_v<GridTor3, ddc::to_type_seq_t<IdxRangeB>>;
    //VG//using CoordSpatial = std::conditional_t<is_axisymmetric, CoordTor2D, CoordTor3D>;
    //VG//using IdxRangeSpatial = std::conditional_t<is_axisymmetric, IdxRangeTor2D, IdxRangeTor3D>;
    using CoordSpatial = CoordTor2D;
    using IdxRangeSpatial = IdxRangeTor2D;

    using IdxRangeBstar = ddc::cartesian_prod_t<IdxRange<Species>, IdxRangeB, IdxRange<GridVpar>>;
    using IdxAdvecFieldVpar = typename IdxRangeAdvecFieldVpar::discrete_element_type;
    using IdxSpatial = typename IdxRangeSpatial::discrete_element_type;
    using IdxBstar = typename IdxRangeBstar::discrete_element_type;
    using IdxB = typename IdxRangeB::discrete_element_type;

    using Tor3DBasis = VectorIndexSet<Rho, Theta, Phi>;
    using Tor3DBasis_cov = VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>;

    using IdxRangeAdvecFieldVparWithoutTor1
            = ddc::remove_dims_of_t<IdxRangeAdvecFieldVpar, GridTor1>;

    using ToroidalToCartesianMapping = ToroidalToCartesian<CurvilinearMapping, Phi, X, Y>;
    using ToroidalToCartesianMetricTensorEvaluator
            = MetricTensorEvaluator<ToroidalToCartesianMapping, CoordSpatial>;

    ToroidalToCartesianMapping m_mapping;
    ToroidalToCartesianMetricTensorEvaluator m_get_metric;
    LiePoissonBracket<ToroidalToCartesianMapping, CoordSpatial> m_calculate_poisson_bracket;

    DVectorConstField<IdxRangeB, Tor3DBasis> m_B_contra;
    DVectorConstField<IdxRangeBstar, Tor3DBasis> m_Bstar_contra;
    DVectorConstField<IdxRangeB, Tor3DBasis_cov> m_gradB_cov;

public:
    explicit AdvectionFieldVpar(
            ToroidalToCartesianMapping const& mapping,
            DVectorConstField<IdxRangeB, Tor3DBasis> const& B_contra,
            DVectorConstField<IdxRangeBstar, Tor3DBasis> const& Bstar_contra,
            DVectorConstField<IdxRangeB, Tor3DBasis_cov> const& gradB_cov)
        : m_mapping(mapping)
        , m_get_metric(mapping)
        , m_calculate_poisson_bracket(mapping)
        , m_B_contra(B_contra)
        , m_Bstar_contra(Bstar_contra)
        , m_gradB_cov(gradB_cov) {};

    KOKKOS_FUNCTION double operator()(
            IdxSpTor2DV2D const isptor2dv2d,
            DVectorConstField<IdxRangeSpatial, Tor3DBasis_cov> const gradPhi_cov) const
    {
        IdxTor2D itor2d(isptor2dv2d);
        IdxSpTor2DVpar isptor2dvpar(isptor2dv2d);
        IdentityTensor<double, Tor3DBasis, Tor3DBasis_cov> id;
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
        DVector<Rho_cov, Theta_cov, Phi_cov> gradPhi_cov_point = gradPhi_cov(itor2d);
        double bstars_dot_gradPhi
                = tensor_mul(index<'i'>(bstar_contra_point), index<'i'>(gradPhi_cov_point));
        //--> vE.gradx^i = 1/Bstars [Phi,x^i]
        DVector<Rho, Theta, Phi> vE_contra_point = m_calculate_poisson_bracket(
                gradPhi_cov_point,
                id,
                m_B_contra(itor2d),
                coord_point);
        //--> vE.gradB
        double vE_dot_gradB = tensor_mul(index<'i'>(vE_contra_point), index<'i'>(gradB_cov_point));
        //--> Return:  - mus / sqrt(hat_As) * bstars.gradB -
        //             hat_Zs / sqrt(hat_As) * bstars.gradPhi + vpars * vE.gradB / Bnorm
        double vpars = ddc::coordinate(IdxVpar(isptor2dv2d));
        double mus = ddc::coordinate(IdxMu(isptor2dv2d));
        double hat_Zs = charge(IdxSp(isptor2dv2d));
        double hat_As = mass(IdxSp(isptor2dv2d));
        double inv_sqrt_hatAs = 1. / Kokkos::sqrt(hat_As);
        double Bnorm_point = norm(m_get_metric(coord_point), m_B_contra(itor2d));
        double advecfield_point = -mus * inv_sqrt_hatAs * bstars_dot_gradB
                                  - hat_Zs * inv_sqrt_hatAs * bstars_dot_gradPhi
                                  + vpars * vE_dot_gradB / Bnorm_point;
        return advecfield_point;
    }


    void operator()(
            DFieldSpTor2DV2D advectionfield_vpar,
            DVectorConstField<IdxRangeSpatial, Tor3DBasis_cov> const gradPhi_cov) const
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
                    advectionfield_vpar(idx_advecfieldvpar)
                            = (*this)(idx_advecfieldvpar, gradPhi_cov);
                });
        //VG// [TODO] Add a specific treatment for Opoint. The advection field is currently fixed to 0.
        //VG// Anyway you will have to pay ATTENTION to MPI decomposition.
        if (coord_tor1_min < 1.e-15) {
            IdxRangeAdvecFieldVpar const idxrange_advecvpar_Opoint(
                    idxrange_tor1.take_first(IdxStepTor1(1)),
                    idxrange_advecvpar_notor1);
            ddc::parallel_fill(
                    Kokkos::DefaultExecutionSpace(),
                    advectionfield_vpar[idxrange_advecvpar_Opoint],
                    0.);
        }
    }
};


//VG [TODO] Create a class AdvectionVpar including the following steps
//VG//SplineVparBuilder spline_builder_adv_field_vpar(idxrange_sptor2Dv2D_tor2Dsplit);
//VG//SplineVparEvaluator spline_eval_adv_field_vpar(extrapol_vpar_min, extrapol_vpar_max);
