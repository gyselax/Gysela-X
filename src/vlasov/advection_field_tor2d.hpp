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
    using IdxSpatial = typename IdxRangeSpatial::discrete_element_type;
    using CoordSpatial = ddc::coordinate_of_t<IdxSpatial>;

    using IdxRangeBstar = ddc::combine_t<IdxRange<Species>, IdxRangeB, IdxRange<GridVpar>>;
    using IdxRangeGradGryoPhi
            = ddc::combine_t<IdxRange<Species>, IdxRange<GridMu>, IdxRangeSpatial>;
    using IdxAdvecFieldRhoTheta = typename IdxRangeAdvecFieldRhoTheta::discrete_element_type;
    using IdxBstar = typename IdxRangeBstar::discrete_element_type;
    using IdxGradGryoPhi = typename IdxRangeGradGryoPhi::discrete_element_type;
    using IdxB = typename IdxRangeB::discrete_element_type;
    using BstarOp = Bstar<Toroidal3DToCartesianMapping, IdxRangeBstar>;


    using IdxRangeAdvecFieldBatched
            = ddc::remove_dims_of_t<IdxRangeAdvecFieldRhoTheta, GridTor1, GridTor2>;
    using IdxAdvecFieldBatched = typename IdxRangeAdvecFieldBatched::discrete_element_type;

    using ToroidalToCartesianMetricTensorEvaluator
            = MetricTensorEvaluator<Toroidal3DToCartesianMapping, CoordSpatial>;

public:
    using IdxFull = IdxAdvecFieldRhoTheta;

private:
    Toroidal3DToCartesianMapping m_mapping;
    ToroidalToCartesianMetricTensorEvaluator m_get_metric;

    DVectorConstField<IdxRangeB, Tor3DBasis> m_B_contra;
    DConstField<IdxRangeSpatial> m_jacobian;
    DVectorConstField<IdxRangeB, Tor3DBasis_cov> m_gradB_cov;
    BstarOp m_Bstar_op;

public:
    explicit AdvectionFieldTor2D(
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
     * @brief Computes the parallel term of the 2D advection at a given mesh point.
     *
     * @param[in] isptor2dv2d Index of the point.
     * @param[in] Bstar_parallel_point Bstar parallel at that point.
     *
     * @return vpar_gradtor3d_point Advection coefficient.
     */
    KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> compute_vpar_gradtor3d(
            IdxFull const ispv2dtor2d,
            double const Bstar_parallel_point) const
    {
        IdxB idx_B(ispv2dtor2d);
        IdxBstar idx_Bstar(ispv2dtor2d);
        DVector<Tor1, Tor2, Tor3> Bstar_contra_point = m_Bstar_op.get_Bstar_contra(idx_Bstar);
        //--> bstars.gradx^i with x^i = (rho,theta)
        DVector<Tor1, Tor2, Tor3> bstar_gradtor3d_point = Bstar_contra_point / Bstar_parallel_point;
        //--> Compute Adv(rho,theta) = 1/sqrt(hat_As) * vpars * bstars.gradxi
        double hat_As = mass(IdxSp(ispv2dtor2d));
        double inv_sqrt_hatAs = 1. / Kokkos::sqrt(hat_As);
        double vpars = ddc::coordinate(IdxVpar(ispv2dtor2d));
        DVector<Tor1, Tor2, Tor3> vpar_gradtor3d_point
                = inv_sqrt_hatAs * vpars * bstar_gradtor3d_point;
        return vpar_gradtor3d_point;
    }

    /**
     * @brief Alternative without pre-computed values at the mesh point.
     *
     * @param[in] isptor2dv2d Index of the point.
     *
     * @return vpar_gradtor3d_point Advection coefficient.
     */
    KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> compute_vpar_gradtor3d(
            IdxFull const ispv2dtor2d) const
    {
        IdxBstar idx_Bstar(ispv2dtor2d);
        double const Bstar_parallel_point = m_Bstar_op.get_Bstar_parallel(idx_Bstar);
        return compute_vpar_gradtor3d(ispv2dtor2d, Bstar_parallel_point);
    }



    /**
     * @brief Computes the ExB term of the 2D advection at a given mesh point.
     *
     * @param[in] isptor2dv2d Index of the point.
     * @param[in] grad_gyroPhi_cov_v2Dsplit Covariant gradient of the gyroaverage of Phi, distributed in velocity.
     * @param[in] B_cov_point Covariant gradient of B at that point.
     * @param[in] B_norm_point Norm of B at that point.
     * @param[in] Bstar_parallel_point Bstar parallel at that point.
     * @param[in] jacobian_point Jacobian at that point gradient of Phi.
     *
     * @return vExB_gradtor3d_point Advection coefficient.
     */
    KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> compute_vExB_gradtor3d(
            IdxFull const ispv2dtor2d,
            DVectorConstField<IdxRangeGradGryoPhi, Tor3DBasis_cov> const grad_gyroPhi_cov_v2Dsplit,
            DVector<Tor1_cov, Tor2_cov, Tor3_cov> const B_cov_point,
            double const B_norm_point,
            double const Bstar_parallel_point,
            double const jacobian_point) const
    {
        IdxSpatial idx_spatial(ispv2dtor2d);
        IdxGradGryoPhi idx_gradPhi(ispv2dtor2d);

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
     * @param[in] isptor2dv2d Index of the point.
     * @param[in] grad_gyroPhi_cov_v2Dsplit Covariant gradient of the gyroaverage of Phi, distributed in velocity.
     *
     * @return vExB_gradtor3d_point Advection coefficient.
     */
    KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> compute_vExB_gradtor3d(
            IdxFull const ispv2dtor2d,
            DVectorConstField<IdxRangeGradGryoPhi, Tor3DBasis_cov> const grad_gyroPhi_cov_v2Dsplit)
            const
    {
        IdxSpatial idx_spatial(ispv2dtor2d);
        IdxBstar idx_Bstar(ispv2dtor2d);
        DTensor<Tor3DBasis_cov, Tor3DBasis_cov> const metric_point = m_get_metric(idx_spatial);
        DVector<Tor1_cov, Tor2_cov, Tor3_cov> const B_cov_point
                = tensor_mul(index<'i', 'j'>(metric_point), index<'j'>(m_B_contra(idx_spatial)));
        double const B_norm_point = norm(metric_point, m_B_contra(idx_spatial));
        double const Bstar_parallel_point = m_Bstar_op.get_Bstar_parallel(idx_Bstar);
        double const jacobian_point = m_jacobian(idx_spatial);

        return compute_vExB_gradtor3d(
                ispv2dtor2d,
                grad_gyroPhi_cov_v2Dsplit,
                B_cov_point,
                B_norm_point,
                Bstar_parallel_point,
                jacobian_point);
    }

    /**
     * @brief Computes the curvature drift term of the 2D advection at a given mesh point.
     *
     * @param[in] isptor2dv2d Index of the point.
     * @param[in] B_cov_point Covariant gradient of B at that point.
     * @param[in] B_norm_point Norm of B at that point.
     * @param[in] Bstar_parallel_point Bstar parallel at that point.
     * @param[in] jacobian_point Jacobian at that point gradient of Phi.
     *
     * @return vD_gradtor3d_point Advection coefficient.
     */
    KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> compute_vD_gradtor3d(
            IdxFull const ispv2dtor2d,
            DVector<Tor1_cov, Tor2_cov, Tor3_cov> const B_cov_point,
            double const B_norm_point,
            double const Bstar_parallel_point,
            double const jacobian_point) const
    {
        IdxSpatial idx_spatial(ispv2dtor2d);

        // --> Compute covariant coordinates of grad B
        DVector<Tor1_cov, Tor2_cov, Tor3_cov> gradB_cov_point = m_gradB_cov(idx_spatial);
        //--> vD.gradx^i = (vpars^2 + mus B)/(hat_Zs * Bpars B) [B, x^i]
        double hat_Zs = charge(IdxSp(ispv2dtor2d));
        double vpars = ddc::coordinate(IdxVpar(ispv2dtor2d));
        double mus = ddc::coordinate(IdxMu(ispv2dtor2d));
        double coeff_vD = (vpars * vpars + mus * B_norm_point)
                          / (hat_Zs * Bstar_parallel_point * B_norm_point);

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

        return vD_gradtor3d_point;
    }

    /**
     * @brief Alternative without pre-computed values at the mesh point.
     *
     * @param[in] isptor2dv2d Index of the point.
     *
     * @return compute_vD_gradtor3d Advection coefficient.
     */
    KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> compute_vD_gradtor3d(IdxFull const ispv2dtor2d) const
    {
        IdxSpatial idx_spatial(ispv2dtor2d);
        IdxBstar idx_Bstar(ispv2dtor2d);
        DTensor<Tor3DBasis_cov, Tor3DBasis_cov> const metric_point = m_get_metric(idx_spatial);
        DVector<Tor1_cov, Tor2_cov, Tor3_cov> const B_cov_point
                = tensor_mul(index<'i', 'j'>(metric_point), index<'j'>(m_B_contra(idx_spatial)));
        double const B_norm_point = norm(metric_point, m_B_contra(idx_spatial));
        double const Bstar_parallel_point = m_Bstar_op.get_Bstar_parallel(idx_Bstar);
        double const jacobian_point = m_jacobian(idx_spatial);

        return compute_vD_gradtor3d(
                ispv2dtor2d,
                B_cov_point,
                B_norm_point,
                Bstar_parallel_point,
                jacobian_point);
    }

    KOKKOS_FUNCTION DVector<Tor1, Tor2> compute_advecfield_tor2d(
            IdxFull const ispv2dtor2d,
            DVectorConstField<IdxRangeGradGryoPhi, Tor3DBasis_cov> const grad_gyroPhi_cov_v2Dsplit)
            const
    {
        IdxSpatial idx_spatial(ispv2dtor2d);
        IdxBstar idx_Bstar(ispv2dtor2d);
        DTensor<Tor3DBasis_cov, Tor3DBasis_cov> const metric_point = m_get_metric(idx_spatial);
        DVector<Tor1_cov, Tor2_cov, Tor3_cov> const B_cov_point
                = tensor_mul(index<'i', 'j'>(metric_point), index<'j'>(m_B_contra(idx_spatial)));
        double const B_norm_point = norm(metric_point, m_B_contra(idx_spatial));
        double const Bstar_parallel_point = m_Bstar_op.get_Bstar_parallel(idx_Bstar);
        double const jacobian_point = m_jacobian(idx_spatial);

        //--> vpar.gradx^i = 1/sqrt(hat_As) * vpars * bstars.gradx^i with x^i = (rho,theta)
        DVector<Tor1, Tor2, Tor3> vpar_gradtor3d_point
                = compute_vpar_gradtor3d(ispv2dtor2d, Bstar_parallel_point);

        //--> vE.gradx^i = 1/Bstars [Phi, x^i] with x^i = (rho,theta)
        DVector<Tor1, Tor2, Tor3> vExB_gradtor3d_point = compute_vExB_gradtor3d(
                ispv2dtor2d,
                grad_gyroPhi_cov_v2Dsplit,
                B_cov_point,
                B_norm_point,
                Bstar_parallel_point,
                jacobian_point);
        //--> vD.gradx^i = (vpars^2 + mus B)/(hat_Zs * Bpars B) [B, x^i]
        DVector<Tor1, Tor2, Tor3> vD_gradtor3d_point = compute_vD_gradtor3d(
                ispv2dtor2d,
                B_cov_point,
                B_norm_point,
                Bstar_parallel_point,
                jacobian_point);
        //--> Compute Adv(rho,theta) = vpar.gradxi + vE.gradxi + vD.gradxi
        //    with gradxi=(gradrho,gradtheta)
        DVector<Tor1, Tor2, Tor3> advectionfield_gradtor3d_point
                = vpar_gradtor3d_point + vExB_gradtor3d_point + vD_gradtor3d_point;
        DVector<Tor1, Tor2> advectionfield_point(
                ddcHelper::get<Tor1>(advectionfield_gradtor3d_point),
                ddcHelper::get<Tor2>(advectionfield_gradtor3d_point));

        return advectionfield_point;
    }


    KOKKOS_FUNCTION DVector<Tor1, Tor2> compute_advecfield_tor2d_separated(
            IdxFull const ispv2dtor2d,
            DVectorConstField<IdxRangeGradGryoPhi, Tor3DBasis_cov> const grad_gyroPhi_cov_v2Dsplit)
            const
    {
        IdxSpatial idx_spatial(ispv2dtor2d);
        IdxBstar idx_Bstar(ispv2dtor2d);
        DTensor<Tor3DBasis_cov, Tor3DBasis_cov> const metric_point = m_get_metric(idx_spatial);
        DVector<Tor1_cov, Tor2_cov, Tor3_cov> const B_cov_point
                = tensor_mul(index<'i', 'j'>(metric_point), index<'j'>(m_B_contra(idx_spatial)));
        double const B_norm_point = norm(metric_point, m_B_contra(idx_spatial));
        double const Bstar_parallel_point = m_Bstar_op.get_Bstar_parallel(idx_Bstar);
        double const jacobian_point = m_jacobian(idx_spatial);

        //--> vE.gradx^i = 1/Bstars [Phi, x^i] with x^i = (rho,theta)
        DVector<Tor1, Tor2, Tor3> vExB_gradtor3d_point = compute_vExB_gradtor3d(
                ispv2dtor2d,
                grad_gyroPhi_cov_v2Dsplit,
                B_cov_point,
                B_norm_point,
                Bstar_parallel_point,
                jacobian_point);
        //--> vD.gradx^i = (vpars^2 + mus B)/(hat_Zs * Bpars B) [B, x^i]
        DVector<Tor1, Tor2, Tor3> vD_gradtor3d_point = compute_vD_gradtor3d(
                ispv2dtor2d,
                B_cov_point,
                B_norm_point,
                Bstar_parallel_point,
                jacobian_point);
        //--> mu0J_perp.gradxi
        DVector<Tor1, Tor2, Tor3> mu0Jperp_gradtor3d_point
                = m_Bstar_op.get_mu0Jperp_contra(idx_spatial);

        //--> Compute Adv(rho,theta) = vE.gradxi + vD.gradxi + \sqrt(As)/Zs * vpars^2/(B Bstar_parallel) * mu0J_perp.gradxi
        //    with gradxi=(gradrho,gradtheta)
        IdxSp idx_kinsp(idx_Bstar);
        IdxVpar idx_vpar(idx_Bstar);
        double const hat_Zs = charge(idx_kinsp);
        double const hat_As = mass(idx_kinsp);
        double const vpar = ddc::coordinate(idx_vpar);
        double const coeff_mu0J = Kokkos::sqrt(hat_As) * vpar * vpar
                                  / (hat_Zs * B_norm_point * Bstar_parallel_point);
        DVector<Tor1, Tor2, Tor3> advectionfield_gradtor3d_point
                = vExB_gradtor3d_point + vD_gradtor3d_point + coeff_mu0J * mu0Jperp_gradtor3d_point;
        DVector<Tor1, Tor2> advectionfield_point(
                ddcHelper::get<Tor1>(advectionfield_gradtor3d_point),
                ddcHelper::get<Tor2>(advectionfield_gradtor3d_point));

        return advectionfield_point;
    }


    void operator()(
            DVectorField<IdxRangeAdvecFieldRhoTheta, VectorIndexSet<Tor1, Tor2>> advectionfield,
            DVectorConstField<IdxRangeGradGryoPhi, Tor3DBasis_cov> const grad_gyroPhi_cov_v2Dsplit,
            bool const separated_parallel_advection) const
    {
        IdxRangeAdvecFieldRhoTheta idxrange_advector2d = get_idx_range(advectionfield);

        IdxRangeTor1 idxrange_tor1(idxrange_advector2d);

        if (separated_parallel_advection) {
            const std::source_location location = std::source_location::current();
            ddc::parallel_for_each(
                    location.function_name(),
                    Kokkos::DefaultExecutionSpace(),
                    idxrange_advector2d,
                    KOKKOS_CLASS_LAMBDA(IdxAdvecFieldRhoTheta const idx_advector2d) {
                        DVector<Tor1, Tor2> const advecfield_tor2d_point
                                = compute_advecfield_tor2d_separated(
                                        idx_advector2d,
                                        grad_gyroPhi_cov_v2Dsplit);
                        ddcHelper::get<Tor1>(advectionfield)(idx_advector2d)
                                = ddcHelper::get<Tor1>(advecfield_tor2d_point);
                        ddcHelper::get<Tor2>(advectionfield)(idx_advector2d)
                                = ddcHelper::get<Tor2>(advecfield_tor2d_point);
                    });
        } else {
            const std::source_location location = std::source_location::current();
            ddc::parallel_for_each(
                    location.function_name(),
                    Kokkos::DefaultExecutionSpace(),
                    idxrange_advector2d,
                    KOKKOS_CLASS_LAMBDA(IdxAdvecFieldRhoTheta const idx_advector2d) {
                        DVector<Tor1, Tor2> const advecfield_tor2d_point = compute_advecfield_tor2d(
                                idx_advector2d,
                                grad_gyroPhi_cov_v2Dsplit);
                        ddcHelper::get<Tor1>(advectionfield)(idx_advector2d)
                                = ddcHelper::get<Tor1>(advecfield_tor2d_point);
                        ddcHelper::get<Tor2>(advectionfield)(idx_advector2d)
                                = ddcHelper::get<Tor2>(advecfield_tor2d_point);
                    });
        }
    }
};
