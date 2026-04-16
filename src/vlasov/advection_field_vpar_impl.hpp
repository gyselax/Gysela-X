// SPDX-License-Identifier: MIT
#pragma once
#include "advection_field_vpar.hpp"

template <
        class Toroidal3DToCartesianMapping,
        class IdxRangeB,
        class IdxRangeAdvecFieldVpar,
        class IdxRangeSpatial>
KOKKOS_FUNCTION double AdvectionFieldVpar<
        Toroidal3DToCartesianMapping,
        IdxRangeB,
        IdxRangeAdvecFieldVpar,
        IdxRangeSpatial>::
operator()(
        typename AdvectionFieldVpar<
                Toroidal3DToCartesianMapping,
                IdxRangeB,
                IdxRangeAdvecFieldVpar,
                IdxRangeSpatial>::IdxFull const isp_spatial_v2d,
        DVectorConstField<IdxRangeSpatial, Tor3DBasis_cov> const gradPhi_cov) const
{
    IdxSpatial itor2d(isp_spatial_v2d);
    IdxBstar isp_spatial_vpar(isp_spatial_v2d);
    IdentityTensor<double, Tor3DBasis, Tor3DBasis_cov> id;
    DVector<Tor1, Tor2, Tor3> Bstar_contra_point = m_Bstar_contra(isp_spatial_vpar);
    CoordSpatial coord_point = ddc::coordinate(itor2d);
    //--> Bstar norm (by using the contravariant components of Bstar)
    double Bstar_norm_point = norm(m_get_metric(coord_point), Bstar_contra_point);
    //--> bstars.gradx^i
    DVector<Tor1, Tor2, Tor3> bstar_contra_point = Bstar_contra_point / Bstar_norm_point;
    //--> bstar.gradB
    DVector<Tor1_cov, Tor2_cov, Tor3_cov> gradB_cov_point = m_gradB_cov(itor2d);
    double bstars_dot_gradB
            = tensor_mul(index<'i'>(bstar_contra_point), index<'i'>(gradB_cov_point));
    //--> bstar.gradPhi
    DVector<Tor1_cov, Tor2_cov, Tor3_cov> gradPhi_cov_point = gradPhi_cov(itor2d);
    double bstars_dot_gradPhi
            = tensor_mul(index<'i'>(bstar_contra_point), index<'i'>(gradPhi_cov_point));
    //--> vE.gradx^i = 1/Bstars [Tor3,x^i]
    DVector<Tor1, Tor2, Tor3> vE_contra_point
            = m_calculate_poisson_bracket(gradPhi_cov_point, id, m_B_contra(itor2d), coord_point);
    //--> vE.gradB
    double vE_dot_gradB = tensor_mul(index<'i'>(vE_contra_point), index<'i'>(gradB_cov_point));
    //--> Return:  - mus / sqrt(hat_As) * bstars.gradB -
    //             hat_Zs / sqrt(hat_As) * bstars.gradPhi + vpars * vE.gradB / Bnorm
    double vpars = ddc::coordinate(IdxVpar(isp_spatial_vpar));
    double mus = ddc::coordinate(IdxMu(isp_spatial_v2d));
    double hat_Zs = charge(IdxSp(isp_spatial_vpar));
    double hat_As = mass(IdxSp(isp_spatial_vpar));
    double inv_sqrt_hatAs = 1. / Kokkos::sqrt(hat_As);
    double Bnorm_point = norm(m_get_metric(coord_point), m_B_contra(itor2d));
    double advecfield_point = -mus * inv_sqrt_hatAs * bstars_dot_gradB
                              - hat_Zs * inv_sqrt_hatAs * bstars_dot_gradPhi
                              + vpars * vE_dot_gradB / Bnorm_point;
    return advecfield_point;
}

template <
        class Toroidal3DToCartesianMapping,
        class IdxRangeB,
        class IdxRangeAdvecFieldVpar,
        class IdxRangeSpatial>
void AdvectionFieldVpar<
        Toroidal3DToCartesianMapping,
        IdxRangeB,
        IdxRangeAdvecFieldVpar,
        IdxRangeSpatial>::
operator()(
        Field<double, IdxRangeAdvecFieldVpar> advectionfield_vpar,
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
    const std::source_location location = std::source_location::current();
    ddc::parallel_for_each(
            location.function_name(),
            Kokkos::DefaultExecutionSpace(),
            idxrange_advecvpar,
            KOKKOS_CLASS_LAMBDA(IdxAdvecFieldVpar const idx_advecfieldvpar) {
                advectionfield_vpar(idx_advecfieldvpar) = (*this)(idx_advecfieldvpar, gradPhi_cov);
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
