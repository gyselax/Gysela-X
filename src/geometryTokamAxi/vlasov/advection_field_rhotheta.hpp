// SPDX-License-Identifier: MIT
#pragma once
#include <ddc/ddc.hpp>

#include "ddc_alias_inline_functions.hpp"
#include "ddc_aliases.hpp"
#include "deriv_details.hpp"
#include "geometry_tokamaxi.hpp"
#include "indexed_tensor.hpp"
#include "lie_poisson_bracket.hpp"
#include "toroidal_metric_tensor_evaluator.hpp"
#include "toroidal_to_cartesian.hpp"
#include "vector_index_tools.hpp"


template <class CurvilinearMapping, class IdxRangeB, class IdxRangeAdvecFieldRhoTheta>
class AdvectionFieldRhoTheta
{
    // Check that template parameters match expectations
    static_assert(is_mapping_v<CurvilinearMapping>);
    static_assert(
            (std::is_same_v<typename CurvilinearMapping::CoordArg, CoordTor2D>)&&(
                    std::is_same_v<typename CurvilinearMapping::CoordResult, Coord<R, Z>>),
            "Expecting a mapping from (rho, theta) to (R,Z)");
    static_assert(ddc::is_discrete_domain_v<IdxRangeAdvecFieldRhoTheta>);

private:
    static constexpr bool is_axisymmetric
            = !ddc::in_tags_v<GridPhi, ddc::to_type_seq_t<IdxRangeAdvecFieldRhoTheta>>;
    static constexpr bool is_B_3D = ddc::in_tags_v<GridPhi, ddc::to_type_seq_t<IdxRangeB>>;

    // Choose types based on whether this is the 5D or the axisymmetric case
    using CoordSpatial = std::conditional_t<is_axisymmetric, CoordTor2D, CoordTor3D>;
    using IdxRangeSpatial = std::conditional_t<is_axisymmetric, IdxRangeTor2D, IdxRangeTor3D>;
    using IdxRangeBstar = ddc::cartesian_prod_t<IdxRange<Species>, IdxRangeB, IdxRange<GridVpar>>;
    using IdxAdvecFieldRhoTheta = typename IdxRangeAdvecFieldRhoTheta::discrete_element_type;
    using IdxSpatial = typename IdxRangeSpatial::discrete_element_type;
    using IdxBstar = typename IdxRangeBstar::discrete_element_type;
    using IdxB = typename IdxRangeB::discrete_element_type;

    using Tor3DBasis = VectorIndexSet<Rho, Theta, Phi>;
    using Tor3DBasis_cov = VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>;

    using IdxRangeAdvecFieldRhoThetaWithoutTor1
            = ddc::remove_dims_of_t<IdxRangeAdvecFieldRhoTheta, GridTor1>;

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
    explicit AdvectionFieldRhoTheta(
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

    KOKKOS_FUNCTION DVector<Rho, Theta> operator()(
            IdxSpV2DTor2D const ispv2dtor2d,
            DVectorConstField<IdxRangeSpatial, Tor3DBasis_cov> const gradPhi_cov) const
    {
        IdxTor2D itor2d(ispv2dtor2d);
        IdxSpTor2DVpar isptor2dvpar(ispv2dtor2d);
        IdentityTensor<double, Tor3DBasis, Tor3DBasis_cov> id;
        DVector<Rho, Theta, Phi> Bstar_contra_point = m_Bstar_contra(isptor2dvpar);
        CoordSpatial coord_point = ddc::coordinate(itor2d);
        //--> Bstar norm (by using the contravariant components of Bstar)
        double Bstar_norm_point = norm(m_get_metric(coord_point), Bstar_contra_point);
        //--> bstars.gradx^i with x^i = (rho,theta)
        DVector<Rho, Theta, Phi> bstar_contra_point = Bstar_contra_point / Bstar_norm_point;
        DVector<Rho, Theta> bstar_gradtor2d_point(
                ddcHelper::get<Rho>(bstar_contra_point),
                ddcHelper::get<Theta>(bstar_contra_point));
        //--> vE.gradx^i = 1/Bstars [Phi, x^i] with x^i = (rho,theta)
        DVector<Rho, Theta, Phi> vE_contra_point = m_calculate_poisson_bracket(
                                                           gradPhi_cov(itor2d),
                                                           id,
                                                           m_B_contra(itor2d),
                                                           coord_point)
                                                   / Bstar_norm_point;
        DVector<Rho, Theta> vE_gradtor2d_point(
                ddcHelper::get<Rho>(vE_contra_point),
                ddcHelper::get<Theta>(vE_contra_point));
        // --> Compute covariant coordinates of grad B
        DVector<Rho_cov, Theta_cov, Phi_cov> gradB_cov_point = m_gradB_cov(itor2d);
        //--> vD.gradx^i = (vpars^2 + mus B)/(hat_Zs * Bpars B) [B, x^i]
        double hat_As = mass(IdxSp(ispv2dtor2d));
        double hat_Zs = charge(IdxSp(ispv2dtor2d));
        double inv_sqrt_hatAs = 1. / Kokkos::sqrt(hat_As);
        double vpars = ddc::coordinate(IdxVpar(ispv2dtor2d));
        double mus = ddc::coordinate(IdxMu(ispv2dtor2d));
        double Bnorm_point = norm(m_get_metric(coord_point), m_B_contra(itor2d));
        double coeff_vD
                = (vpars * vpars + mus * Bnorm_point) / (hat_Zs * Bstar_norm_point * Bnorm_point);
        DVector<Rho, Theta, Phi> vD_contra_point
                = m_calculate_poisson_bracket(gradB_cov_point, id, m_B_contra(itor2d), coord_point);
        DVector<Rho, Theta> vD_gradtor2d_point(
                ddcHelper::get<Rho>(vD_contra_point),
                ddcHelper::get<Theta>(vD_contra_point));
        //--> Compute Adv(rho,theta) = 1/sqrt(hat_As) * vpars * bstars.gradxi + vE.gradxi + vD.gradxi
        //    with gradxi=(gradrho,gradtheta)
        DVector<Rho, Theta> advectionfield_rhotheta_point
	  = inv_sqrt_hatAs * vpars * bstar_gradtor2d_point;
	//                = inv_sqrt_hatAs * vpars * bstar_gradtor2d_point + vE_gradtor2d_point
        //          + coeff_vD * vD_gradtor2d_point;
        return advectionfield_rhotheta_point;
    }


    void operator()(
            DVectorFieldSpV2DTor2D<Rho, Theta> advectionfield_tor2d,
            DVectorConstField<IdxRangeSpatial, Tor3DBasis_cov> const gradPhi_cov) const
    {
        IdxRangeAdvecFieldRhoTheta idxrange_advector2d = get_idx_range(advectionfield_tor2d);
        IdxRangeAdvecFieldRhoThetaWithoutTor1 const idxrange_advector2d_notor1(idxrange_advector2d);

        IdxRangeTor1 idxrange_tor1(idxrange_advector2d);
        IdxTor1 idxtor1_firstpoint(idxrange_tor1.front());
        double coord_tor1_min = ddc::coordinate(idxtor1_firstpoint);
        //--> In the case of first point is equal to O-point, this point must be excluded
        // because it is a singular point (Jacobian=0)
        if (coord_tor1_min < 1.e-15) {
            IdxRangeAdvecFieldRhoTheta const idxrange_advector2d_no_Opoint(
                    idxrange_tor1.remove_first(IdxStepTor1(1)),
                    idxrange_advector2d_notor1);
            IdxRangeAdvecFieldRhoTheta const idxrange_advector2d_Opoint(
                    idxrange_tor1.take_first(IdxStepTor1(1)),
                    idxrange_advector2d_notor1);
            idxrange_advector2d = idxrange_advector2d_no_Opoint;
            ddc::parallel_fill(
                    Kokkos::DefaultExecutionSpace(),
                    ddcHelper::get<Rho>(advectionfield_tor2d)[idxrange_advector2d_Opoint],
                    0.);
            ddc::parallel_fill(
                    Kokkos::DefaultExecutionSpace(),
                    ddcHelper::get<Theta>(advectionfield_tor2d)[idxrange_advector2d_Opoint],
                    0.);
        }
        ddc::parallel_for_each(
                Kokkos::DefaultExecutionSpace(),
                idxrange_advector2d,
                KOKKOS_CLASS_LAMBDA(IdxAdvecFieldRhoTheta const idx_advector2d) {
                    auto advecfield_tor2d_point = (*this)(idx_advector2d, gradPhi_cov);
                    //VG: [TODO] See if possible to simplify
                    ddcHelper::get<Rho>(advectionfield_tor2d)(idx_advector2d)
                            = ddcHelper::get<Rho>(advecfield_tor2d_point);
                    ddcHelper::get<Theta>(advectionfield_tor2d)(idx_advector2d)
                            = ddcHelper::get<Theta>(advecfield_tor2d_point);
                });
    }
};
