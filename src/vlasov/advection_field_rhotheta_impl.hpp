// SPDX-License-Identifier: MIT
#pragma once
#include "advection_field_rhotheta.hpp"

template <
        class CurvilinearMapping,
        class IdxRangeB,
        class IdxRangeAdvecFieldRhoTheta,
        class IdxRangeSpatial>
KOKKOS_FUNCTION DVector<Tor1, Tor2> AdvectionFieldRhoTheta<
        CurvilinearMapping,
        IdxRangeB,
        IdxRangeAdvecFieldRhoTheta,
        IdxRangeSpatial>::
operator()(
        AdvectionFieldRhoTheta<
                CurvilinearMapping,
                IdxRangeB,
                IdxRangeAdvecFieldRhoTheta,
                IdxRangeSpatial>::IdxFull const ispv2dtor2d,
        DVectorConstField<IdxRangeSpatial, Tor3DBasis_cov> const gradPhi_cov) const
{
    IdxSpatial ispatial(ispv2dtor2d);
    IdxBstar idx_bstar(ispv2dtor2d);
    IdentityTensor<double, Tor3DBasis, Tor3DBasis_cov> id;
    DVector<Tor1, Tor2, Tor3> Bstar_contra_point = m_Bstar_contra(idx_bstar);
    CoordSpatial coord_point = ddc::coordinate(ispatial);
    //--> Bstar norm (by using the contravariant components of Bstar)
    double Bstar_norm_point = norm(m_get_metric(coord_point), Bstar_contra_point);
    //--> bstars.gradx^i with x^i = (rho,theta)
    DVector<Tor1, Tor2, Tor3> bstar_contra_point = Bstar_contra_point / Bstar_norm_point;
    DVector<Tor1, Tor2> bstar_gradtor2d_point(
            ddcHelper::get<Tor1>(bstar_contra_point),
            ddcHelper::get<Tor2>(bstar_contra_point));
    //--> vE.gradx^i = 1/Bstars [Tor3, x^i] with x^i = (rho,theta)
    DVector<Tor1, Tor2, Tor3> vE_contra_point = m_calculate_poisson_bracket(
                                                        gradPhi_cov(ispatial),
                                                        id,
                                                        m_B_contra(ispatial),
                                                        coord_point)
                                                / Bstar_norm_point;
    DVector<Tor1, Tor2> vE_gradtor2d_point(
            ddcHelper::get<Tor1>(vE_contra_point),
            ddcHelper::get<Tor2>(vE_contra_point));
    // --> Compute covariant coordinates of grad B
    DVector<Rho_cov, Theta_cov, Phi_cov> gradB_cov_point = m_gradB_cov(ispatial);
    //--> vD.gradx^i = (vpars^2 + mus B)/(hat_Zs * Bpars B) [B, x^i]
    double hat_As = mass(IdxSp(ispv2dtor2d));
    double hat_Zs = charge(IdxSp(ispv2dtor2d));
    double inv_sqrt_hatAs = 1. / Kokkos::sqrt(hat_As);
    double vpars = ddc::coordinate(IdxVpar(ispv2dtor2d));
    double mus = ddc::coordinate(IdxMu(ispv2dtor2d));
    double Bnorm_point = norm(m_get_metric(coord_point), m_B_contra(ispatial));
    double coeff_vD
            = (vpars * vpars + mus * Bnorm_point) / (hat_Zs * Bstar_norm_point * Bnorm_point);
    DVector<Tor1, Tor2, Tor3> vD_contra_point
            = m_calculate_poisson_bracket(gradB_cov_point, id, m_B_contra(ispatial), coord_point);
    DVector<Tor1, Tor2> vD_gradtor2d_point(
            ddcHelper::get<Tor1>(vD_contra_point),
            ddcHelper::get<Tor2>(vD_contra_point));
    //--> Compute Adv(rho,theta) = 1/sqrt(hat_As) * vpars * bstars.gradxi + vE.gradxi + vD.gradxi
    //    with gradxi=(gradrho,gradtheta)
    DVector<Tor1, Tor2> advectionfield_rhotheta_point
            = inv_sqrt_hatAs * vpars * bstar_gradtor2d_point + vE_gradtor2d_point
              + coeff_vD * vD_gradtor2d_point;
    return advectionfield_rhotheta_point;
}

template <
        class CurvilinearMapping,
        class IdxRangeB,
        class IdxRangeAdvecFieldRhoTheta,
        class IdxRangeSpatial>
void AdvectionFieldRhoTheta<
        CurvilinearMapping,
        IdxRangeB,
        IdxRangeAdvecFieldRhoTheta,
        IdxRangeSpatial>::
operator()(
        DVectorField<IdxRangeAdvecFieldRhoTheta, VectorIndexSet<Tor1, Tor2>> advectionfield,
        DVectorConstField<IdxRangeSpatial, Tor3DBasis_cov> const gradPhi_cov) const
{
    IdxRangeAdvecFieldRhoTheta idxrange_advector2d = get_idx_range(advectionfield);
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
                ddcHelper::get<Tor1>(advectionfield)[idxrange_advector2d_Opoint],
                0.);
        ddc::parallel_fill(
                Kokkos::DefaultExecutionSpace(),
                ddcHelper::get<Tor2>(advectionfield)[idxrange_advector2d_Opoint],
                0.);
    }
    ddc::parallel_for_each(
            Kokkos::DefaultExecutionSpace(),
            idxrange_advector2d,
            KOKKOS_CLASS_LAMBDA(IdxAdvecFieldRhoTheta const idx_advector2d) {
                auto advecfield_tor2d_point = (*this)(idx_advector2d, gradPhi_cov);
                //VG: [TODO] See if possible to simplify
                ddcHelper::get<Tor1>(advectionfield)(idx_advector2d)
                        = ddcHelper::get<Tor1>(advecfield_tor2d_point);
                ddcHelper::get<Tor2>(advectionfield)(idx_advector2d)
                        = ddcHelper::get<Tor2>(advecfield_tor2d_point);
            });
}
