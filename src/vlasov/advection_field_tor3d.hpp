// SPDX-License-Identifier: MIT
#pragma once

#include <ddc/ddc.hpp>

#include "Bstar.hpp"
#include "coordinates_cylindrical.hpp"
#include "coordinates_torus.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "ddc_aliases.hpp"
#include "geometry_torus.hpp"
#include "indexed_tensor.hpp"
#include "species_info.hpp"
#include "vector_index_tools.hpp"

template <
        class Toroidal3DToCartesianMapping,
        class ToroidalToCartesianMetricTensorEvaluator,
        class IdxRangeB,
        class IdxRangeAdvecField>
class AdvectionFieldTor3D
{
    // Check that template parameters match expectations
    static_assert(is_mapping_v<Toroidal3DToCartesianMapping>);
    using Toroidal2DToRZ = typename Toroidal3DToCartesianMapping::Toroidal2DToRZ;
    static_assert(
            (std::is_same_v<typename Toroidal2DToRZ::CoordArg, CoordTor2D>)&&(
                    std::is_same_v<typename Toroidal2DToRZ::CoordResult, Coord<R, Z>>),
            "Expecting a mapping from (rho, theta) to (R,Z)");
    static_assert(ddc::is_discrete_domain_v<IdxRangeAdvecField>);

private:
    using IdxRangeBstar = ddc::combine_t<IdxRange<Species>, IdxRangeB, IdxRange<GridVpar>>;
    using IdxRangeGradGryoPhi = ddc::remove_dims_of_t<IdxRangeAdvecField, GridVpar>;
    using IdxAdvecField = typename IdxRangeAdvecField::discrete_element_type;
    using IdxBstar = typename IdxRangeBstar::discrete_element_type;
    using IdxGradGryoPhi = typename IdxRangeGradGryoPhi::discrete_element_type;
    using IdxB = typename IdxRangeB::discrete_element_type;
    using BstarOp = Bstar<Toroidal3DToCartesianMapping, IdxRangeBstar>;

    using IdxRangeAdvecFieldBatched = ddc::remove_dims_of_t<IdxRangeAdvecField, GridTor1, GridTor2>;
    using IdxAdvecFieldBatched = typename IdxRangeAdvecFieldBatched::discrete_element_type;

    Toroidal3DToCartesianMapping m_mapping;
    ToroidalToCartesianMetricTensorEvaluator m_get_metric;
    DConstField<IdxRangeB> m_jacobian;

    DVectorConstField<IdxRangeB, Tor3DBasis> m_B_contra;
    DVectorConstField<IdxRangeB, Tor3DBasis> m_curlB_perp_contra;
    DConstField<IdxRangeB> m_B_norm;
    DVectorConstField<IdxRangeB, Tor3DBasis_cov> m_gradB_cov;
    BstarOp m_Bstar_op;

public:
    explicit AdvectionFieldTor3D(
            Toroidal3DToCartesianMapping const& mapping,
            ToroidalToCartesianMetricTensorEvaluator const& get_metric,
            DConstField<IdxRangeB> const& jacobian,
            DVectorConstField<IdxRangeB, Tor3DBasis> const& B_contra,
            DVectorConstField<IdxRangeB, Tor3DBasis> const& curlB_perp_contra,
            DConstField<IdxRangeB> const& B_norm,
            DVectorConstField<IdxRangeB, Tor3DBasis_cov> const& gradB_cov,
            BstarOp Bstar_op)
        : m_mapping(mapping)
        , m_get_metric(get_metric)
        , m_jacobian(jacobian)
        , m_B_contra(B_contra)
        , m_curlB_perp_contra(curlB_perp_contra)
        , m_B_norm(B_norm)
        , m_gradB_cov(gradB_cov)
        , m_Bstar_op(Bstar_op)
    {
        // Do not treat the case rhomin=0.
        assert(ddc::coordinate(get_idx_range<GridTor1>(B_contra).front()) > 1e-15);
    }

    /**
     * @brief Computes the parallel term of the spatial advection at a given mesh point.
     *
     * @param[in] idx_advecfield Index of the point.
     * @param[in] B_norm_point Norm of B at that point.
     *
     * @return vpar_gradtor3d_point Advection coefficient.
     */
    KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> compute_vpar_gradtor3d(
            IdxAdvecField const idx_advecfield,
            DVector<Tor1, Tor2, Tor3> const B_contra_point,
            double const B_norm_point) const
    {
        IdxB idx_B(idx_advecfield);
        //--> b.gradx^i with x^i = (rho, theta, phi)
        DVector<Tor1, Tor2, Tor3> b_gradtor3d_point = B_contra_point / B_norm_point;
        //--> Compute Adv(rho,theta,phi) = 1/sqrt(hat_As) * vpars * b.gradxi
        double hat_As = mass(IdxSp(idx_advecfield));
        double inv_sqrt_hatAs = 1. / Kokkos::sqrt(hat_As);
        double vpars = ddc::coordinate(IdxVpar(idx_advecfield));
        DVector<Tor1, Tor2, Tor3> vpar_gradtor3d_point = inv_sqrt_hatAs * vpars * b_gradtor3d_point;
        return vpar_gradtor3d_point;
    }

    /**
     * @brief Alternative without pre-computed values at the mesh point.
     *
     * @param[in] idx_advecfield Index of the point.
     *
     * @return vpar_gradtor3d_point Advection coefficient.
     */
    KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> compute_vpar_gradtor3d(
            IdxAdvecField const idx_advecfield) const
    {
        IdxB idx_B(idx_advecfield);
        DVector<Tor1, Tor2, Tor3> B_contra_point = m_B_contra(idx_B);
        double const B_norm_point = m_B_norm(idx_B);
        return compute_vpar_gradtor3d(idx_advecfield, B_contra_point, B_norm_point);
    }



    /**
     * @brief Computes the ExB term of the spatial advection at a given mesh point.
     *
     * @param[in] idx_advecfield Index of the point.
     * @param[in] grad_gyroPhi_cov_v2Dsplit Covariant gradient of the gyroaverage of Phi, distributed in velocity.
     * @param[in] B_cov_point Covariant gradient of B at that point.
     * @param[in] B_norm_point Norm of B at that point.
     * @param[in] Bstar_parallel_point Bstar parallel at that point.
     * @param[in] jacobian_point Jacobian at that point gradient of Phi.
     *
     * @return vExB_gradtor3d_point Advection coefficient.
     */
    KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> compute_vExB_gradtor3d(
            IdxAdvecField const idx_advecfield,
            DVectorConstField<IdxRangeGradGryoPhi, Tor3DBasis_cov> const grad_gyroPhi_cov_v2Dsplit,
            DVector<Tor1_cov, Tor2_cov, Tor3_cov> const B_cov_point,
            double const B_norm_point,
            double const Bstar_parallel_point,
            double const jacobian_point) const
    {
        IdxGradGryoPhi idx_gradPhi(idx_advecfield);

        DVector<Tor1_cov, Tor2_cov, Tor3_cov> const grad_gyroPhi_cov_point
                = grad_gyroPhi_cov_v2Dsplit(idx_gradPhi);

        //--> vE.gradx^i = 1/Bstars [Phi, x^i] with x^i = (rho,theta)
        double const coeff = 1. / (Bstar_parallel_point * B_norm_point * jacobian_point);
        DVector<Tor1, Tor2, Tor3> vExB_gradtor3d_point(
                coeff
                        * (ddcHelper::get<Tor2_cov>(B_cov_point)
                                   * ddcHelper::get<Tor3_cov>(grad_gyroPhi_cov_point)
                           - ddcHelper::get<Tor3_cov>(B_cov_point)
                                     * ddcHelper::get<Tor2_cov>(grad_gyroPhi_cov_point)),
                coeff
                        * (ddcHelper::get<Tor3_cov>(B_cov_point)
                                   * ddcHelper::get<Tor1_cov>(grad_gyroPhi_cov_point)
                           - ddcHelper::get<Tor1_cov>(B_cov_point)
                                     * ddcHelper::get<Tor3_cov>(grad_gyroPhi_cov_point)),
                coeff
                        * (ddcHelper::get<Tor1_cov>(B_cov_point)
                                   * ddcHelper::get<Tor2_cov>(grad_gyroPhi_cov_point)
                           - ddcHelper::get<Tor2_cov>(B_cov_point)
                                     * ddcHelper::get<Tor1_cov>(grad_gyroPhi_cov_point)));

        return vExB_gradtor3d_point;
    }

    /**
     * @brief Alternative without pre-computed values at the mesh point.
     *
     * @param[in] idx_advecfield Index of the point.
     * @param[in] grad_gyroPhi_cov_v2Dsplit Covariant gradient of the gyroaverage of Phi, distributed in velocity.
     *
     * @return vExB_gradtor3d_point Advection coefficient.
     */
    KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> compute_vExB_gradtor3d(
            IdxAdvecField const idx_advecfield,
            DVectorConstField<IdxRangeGradGryoPhi, Tor3DBasis_cov> const grad_gyroPhi_cov_v2Dsplit)
            const
    {
        IdxB idx_B(idx_advecfield);
        IdxBstar idx_Bstar(idx_advecfield);
        DTensor<Tor3DBasis_cov, Tor3DBasis_cov> const metric_point = m_get_metric(idx_B);
        DVector<Tor1_cov, Tor2_cov, Tor3_cov> const B_cov_point
                = tensor_mul(index<'i', 'j'>(metric_point), index<'j'>(m_B_contra(idx_B)));
        double const B_norm_point = m_B_norm(idx_B);
        double const Bstar_parallel_point = m_Bstar_op.get_Bstar_parallel(idx_Bstar);
        double const jacobian_point = m_jacobian(idx_B);

        return compute_vExB_gradtor3d(
                idx_advecfield,
                grad_gyroPhi_cov_v2Dsplit,
                B_cov_point,
                B_norm_point,
                Bstar_parallel_point,
                jacobian_point);
    }

    /**
     * @brief Computes the magnetic curvature drift term of the spatial advection at a given mesh point.
     *  \boldsymbol{v}_{ms}  = \boldsymbol{v}_{Ds} + coeff*v_{\parallel}^2}*\left(\boldsymbol{\nabla} \times \boldsymbol{B}\right)_\perp 
     *     where coeff = \frac{1}{\hatZs B B^\star_{\parallel s}}
     *     and \boldsymbol{v}_{Ds} \cdot \boldsymbol{\nabla} x^{i} = coeff * (v_{\parallel}^2 + \mmu B)\left[B, x^{i}\right]}}
     *
     * @param[in] idx_advecfield Index of the point.
     * @param[in] B_cov_point Covariant gradient of B at that point.
     * @param[in] B_norm_point Norm of B at that point.
     * @param[in] Bstar_parallel_point Bstar parallel at that point.
     * @param[in] jacobian_point Jacobian at that point gradient of Phi.
     *
     * @return vms_gradtor3d_point Advection coefficient.
     */
    KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> compute_vms_gradtor3d(
            IdxAdvecField const idx_advecfield,
            DVector<Tor1_cov, Tor2_cov, Tor3_cov> const B_cov_point,
            DVector<Tor1_cov, Tor2_cov, Tor3_cov> const gradB_cov_point,
            double const B_norm_point,
            double const Bstar_parallel_point,
            DVector<Tor1, Tor2, Tor3> const curlB_perp_contra_point,
            double const jacobian_point) const
    {
        IdxB idx_B(idx_advecfield);

        // --> Compute covariant coordinates of grad B
        //--> vD.gradx^i = (vpars^2 + mus B)/(hat_Zs * Bpars B) [B, x^i]
        double const hat_Zs = charge(IdxSp(idx_advecfield));
        double const vpars = ddc::coordinate(IdxVpar(idx_advecfield));
        double const mus = ddc::coordinate(IdxMu(idx_advecfield));
        double const coeff_inv = 1. / (hat_Zs * Bstar_parallel_point * B_norm_point);
        double const coeff_curlB_perp = vpars * vpars * coeff_inv;
        double coeff_vD = (vpars * vpars + mus * B_norm_point) * coeff_inv;
        double const coeff = coeff_vD / (B_norm_point * jacobian_point);
        DVector<Tor1, Tor2, Tor3> vD_gradtor3d_point(
                coeff
                        * (ddcHelper::get<Tor2_cov>(B_cov_point)
                                   * ddcHelper::get<Tor3_cov>(gradB_cov_point)
                           - ddcHelper::get<Tor3_cov>(B_cov_point)
                                     * ddcHelper::get<Tor2_cov>(gradB_cov_point)),
                coeff
                        * (ddcHelper::get<Tor3_cov>(B_cov_point)
                                   * ddcHelper::get<Tor1_cov>(gradB_cov_point)
                           - ddcHelper::get<Tor1_cov>(B_cov_point)
                                     * ddcHelper::get<Tor3_cov>(gradB_cov_point)),
                coeff
                        * (ddcHelper::get<Tor1_cov>(B_cov_point)
                                   * ddcHelper::get<Tor2_cov>(gradB_cov_point)
                           - ddcHelper::get<Tor2_cov>(B_cov_point)
                                     * ddcHelper::get<Tor1_cov>(gradB_cov_point)));
        //--> vms.gradx^i = coeff_vD [B, x^i] + coeff_inv * (curlB_perp . gradx^i) with x^i = (rho, theta, phi)
        DVector<Tor1, Tor2, Tor3> vms_gradtor3d_point(
                ddcHelper::get<Tor1>(vD_gradtor3d_point)
                        + coeff_curlB_perp * ddcHelper::get<Tor1>(curlB_perp_contra_point),
                ddcHelper::get<Tor2>(vD_gradtor3d_point)
                        + coeff_curlB_perp * ddcHelper::get<Tor2>(curlB_perp_contra_point),
                ddcHelper::get<Tor3>(vD_gradtor3d_point)
                        + coeff_curlB_perp * ddcHelper::get<Tor3>(curlB_perp_contra_point));

        return vms_gradtor3d_point;
    }

    /**
     * @brief Alternative without pre-computed values at the mesh point.
     *
     * @param[in] idx_advecfield Index of the point.
     *
     * @return compute_vms_gradtor3d Advection coefficient.
     */
    KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> compute_vms_gradtor3d(
            IdxAdvecField const idx_advecfield) const
    {
        IdxB idx_B(idx_advecfield);
        IdxBstar idx_Bstar(idx_advecfield);
        DTensor<Tor3DBasis_cov, Tor3DBasis_cov> const metric_point = m_get_metric(idx_B);
        DVector<Tor1_cov, Tor2_cov, Tor3_cov> const B_cov_point
                = tensor_mul(index<'i', 'j'>(metric_point), index<'j'>(m_B_contra(idx_B)));
        DVector<Tor1_cov, Tor2_cov, Tor3_cov> const gradB_cov_point = m_gradB_cov(idx_B);
        double const B_norm_point = m_B_norm(idx_B);
        double const Bstar_parallel_point = m_Bstar_op.get_Bstar_parallel(idx_Bstar);
        DVector<Tor1, Tor2, Tor3> const curlB_perp_contra_point = m_curlB_perp_contra(idx_B);
        double const jacobian_point = m_jacobian(idx_B);

        return compute_vms_gradtor3d(
                idx_advecfield,
                B_cov_point,
                gradB_cov_point,
                B_norm_point,
                Bstar_parallel_point,
                curlB_perp_contra_point,
                jacobian_point);
    }


    KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> compute_advecfield_tor3d(
            IdxAdvecField const idx_advecfield,
            DVectorConstField<IdxRangeGradGryoPhi, Tor3DBasis_cov> const grad_gyroPhi_cov_v2Dsplit)
            const
    {
        IdxB idx_B(idx_advecfield);
        IdxBstar idx_Bstar(idx_advecfield);
        DTensor<Tor3DBasis_cov, Tor3DBasis_cov> const metric_point = m_get_metric(idx_B);
        double const jacobian_point = m_jacobian(idx_B);
        DVector<Tor1, Tor2, Tor3> const B_contra_point = m_B_contra(idx_B);
        DVector<Tor1, Tor2, Tor3> const curlB_perp_contra_point = m_curlB_perp_contra(idx_B);
        DVector<Tor1_cov, Tor2_cov, Tor3_cov> const B_cov_point
                = tensor_mul(index<'i', 'j'>(metric_point), index<'j'>(B_contra_point));
        DVector<Tor1_cov, Tor2_cov, Tor3_cov> const gradB_cov_point = m_gradB_cov(idx_B);
        double const B_norm_point = m_B_norm(idx_B);
        double const Bstar_parallel_point = m_Bstar_op.get_Bstar_parallel(idx_Bstar);

        //--> vpar.gradx^i = 1/sqrt(hat_As) * vpars * bstars.gradx^i with x^i = (rho, theta, phi)
        DVector<Tor1, Tor2, Tor3> vpar_gradtor3d_point
                = compute_vpar_gradtor3d(idx_advecfield, B_contra_point, B_norm_point);

        //--> vE.gradx^i = 1/Bstars [Phi, x^i] with x^i = (rho, theta, phi)
        DVector<Tor1, Tor2, Tor3> vExB_gradtor3d_point = compute_vExB_gradtor3d(
                idx_advecfield,
                grad_gyroPhi_cov_v2Dsplit,
                B_cov_point,
                B_norm_point,
                Bstar_parallel_point,
                jacobian_point);
        //--> vms.gradx^i = vD.gradx^i + vpars^2/(hat_Zs Bpars B) (\boldsymbol{\nabla} \times \boldsymbol{B})_\perp.gradx^i
        // where vD.gradx^i = (vpars^2 + mus B)/(hat_Zs * Bpars B) [B, x^i]
        DVector<Tor1, Tor2, Tor3> vms_gradtor3d_point = compute_vms_gradtor3d(
                idx_advecfield,
                B_cov_point,
                gradB_cov_point,
                B_norm_point,
                Bstar_parallel_point,
                curlB_perp_contra_point,
                jacobian_point);
        //--> Compute Adv(rho,theta,phi) = vpar.gradxi + vE.gradxi + vms.gradxi
        //    with gradxi=(gradrho, gradtheta, gradphi)
        DVector<Tor1, Tor2, Tor3> advectionfield_tor3d_point
                = vpar_gradtor3d_point + vExB_gradtor3d_point + vms_gradtor3d_point;

        return advectionfield_tor3d_point;
    }


    KOKKOS_FUNCTION DVector<Tor1, Tor2> compute_advecfield_tor2d(
            IdxAdvecField const idx_advecfield,
            DVectorConstField<IdxRangeGradGryoPhi, Tor3DBasis_cov> const grad_gyroPhi_cov_v2Dsplit)
            const
    {
        DVector<Tor1, Tor2, Tor3> advectionfield_gradtor3d_point
                = compute_advecfield_tor3d(idx_advecfield, grad_gyroPhi_cov_v2Dsplit);
        DVector<Tor1, Tor2> advectionfield_tor2d_point(
                ddcHelper::get<Tor1>(advectionfield_gradtor3d_point),
                ddcHelper::get<Tor2>(advectionfield_gradtor3d_point));

        return advectionfield_tor2d_point;
    }


    KOKKOS_FUNCTION DVector<Tor3> compute_advecfield_tor3(
            IdxAdvecField const idx_advecfield,
            DVectorConstField<IdxRangeGradGryoPhi, Tor3DBasis_cov> const grad_gyroPhi_cov_v2Dsplit)
            const
    {
        DVector<Tor1, Tor2, Tor3> advectionfield_gradtor3d_point
                = compute_advecfield_tor3d(idx_advecfield, grad_gyroPhi_cov_v2Dsplit);
        DVector<Tor3> advectionfield_tor3_point(
                ddcHelper::get<Tor3>(advectionfield_gradtor3d_point));

        return advectionfield_tor3_point;
    }


    void operator()(
            DVectorField<IdxRangeAdvecField, VectorIndexSet<Tor1, Tor2, Tor3>> advecfield_tor3d,
            DVectorConstField<IdxRangeGradGryoPhi, Tor3DBasis_cov> const grad_gyroPhi_cov_v2Dsplit,
            bool const separated_parallel_advection) const
    {
        IdxRangeAdvecField idxrange_advecfield = get_idx_range(advecfield_tor3d);

        IdxRangeTor1 idxrange_tor1(idxrange_advecfield);

        const std::source_location location = std::source_location::current();
        ddc::parallel_for_each(
                location.function_name(),
                Kokkos::DefaultExecutionSpace(),
                idxrange_advecfield,
                KOKKOS_CLASS_LAMBDA(IdxAdvecField const idx_advecfield) {
                    ddcHelper::assign_vector_field_element(
                            advecfield_tor3d,
                            idx_advecfield,
                            compute_advecfield_tor3d(idx_advecfield, grad_gyroPhi_cov_v2Dsplit));
                });
    }


    void operator()(
            DVectorField<IdxRangeAdvecField, VectorIndexSet<Tor1, Tor2>> advecfield_tor2d,
            DVectorConstField<IdxRangeGradGryoPhi, Tor3DBasis_cov> const grad_gyroPhi_cov_v2Dsplit,
            bool const separated_parallel_advection) const
    {
        IdxRangeAdvecField idxrange_advecfield = get_idx_range(advecfield_tor2d);

        IdxRangeTor1 idxrange_tor1(idxrange_advecfield);

        const std::source_location location = std::source_location::current();
        ddc::parallel_for_each(
                location.function_name(),
                Kokkos::DefaultExecutionSpace(),
                idxrange_advecfield,
                KOKKOS_CLASS_LAMBDA(IdxAdvecField const idx_advecfield) {
                    ddcHelper::assign_vector_field_element(
                            advecfield_tor2d,
                            idx_advecfield,
                            compute_advecfield_tor2d(idx_advecfield, grad_gyroPhi_cov_v2Dsplit));
                });
    }


    void operator()(
            DVectorField<IdxRangeAdvecField, VectorIndexSet<Tor3>> advecfield_tor3,
            DVectorConstField<IdxRangeGradGryoPhi, Tor3DBasis_cov> const grad_gyroPhi_cov_v2Dsplit,
            bool const separated_parallel_advection) const
    {
        IdxRangeAdvecField idxrange_advecfield = get_idx_range(advecfield_tor3);

        IdxRangeTor1 idxrange_tor1(idxrange_advecfield);

        const std::source_location location = std::source_location::current();
        ddc::parallel_for_each(
                location.function_name(),
                Kokkos::DefaultExecutionSpace(),
                idxrange_advecfield,
                KOKKOS_CLASS_LAMBDA(IdxAdvecField const idx_advecfield) {
                    DVector<Tor3> const advecfield_tor3_point
                            = compute_advecfield_tor3(idx_advecfield, grad_gyroPhi_cov_v2Dsplit);
                    ddcHelper::get<Tor3>(advecfield_tor3)(idx_advecfield)
                            = ddcHelper::get<Tor3>(advecfield_tor3_point);
                });
    }
};
