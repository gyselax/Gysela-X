// SPDX-License-Identifier: MIT
#pragma once

#include <ddc/ddc.hpp>

#include "Bstar.hpp"
#include "coord_transformation_tools.hpp"
#include "coordinates_cylindrical.hpp"
#include "coordinates_torus.hpp"
#include "ddc_aliases.hpp"
#include "geometry_torus.hpp"
#include "geometry_velocity.hpp"
#include "species_info.hpp"
#include "toroidal_axi_to_cartesian.hpp"


template <
        class Toroidal3DToCartesianMapping,
        class ToroidalToCartesianMetricTensorEvaluator,
        class IdxRangeB,
        class IdxRangeAdvecField>
class AdvectionFieldVpar
{
    // Check that template parameters match expectations
    static_assert(is_mapping_v<Toroidal3DToCartesianMapping>);
    static_assert(ddc::is_discrete_domain_v<IdxRangeAdvecField>);
    static_assert(is_accessible_v<Kokkos::DefaultExecutionSpace, Toroidal3DToCartesianMapping>);

private:
    using IdxRangeBstar = ddc::combine_t<IdxRange<Species>, IdxRangeB, IdxRange<GridVpar>>;
    using IdxRangeGradGryoPhi = ddc::remove_dims_of_t<IdxRangeAdvecField, GridVpar>;
    using IdxAdvecField = typename IdxRangeAdvecField::discrete_element_type;
    using IdxBstar = typename IdxRangeBstar::discrete_element_type;
    using IdxGradGryoPhi = typename IdxRangeGradGryoPhi::discrete_element_type;
    using IdxB = typename IdxRangeB::discrete_element_type;
    using BstarOp = Bstar<Toroidal3DToCartesianMapping, IdxRangeBstar>;

    Toroidal3DToCartesianMapping m_mapping;

    DVectorConstField<IdxRangeB, Tor3DBasis> m_B_contra;
    DConstField<IdxRangeB> m_jacobian;
    DVectorConstField<IdxRangeB, Tor3DBasis_cov> m_gradB_cov;
    BstarOp m_Bstar_op;

public:
    explicit AdvectionFieldVpar(
            Toroidal3DToCartesianMapping const& mapping,
            DVectorConstField<IdxRangeB, Tor3DBasis> const& B_contra,
            DConstField<IdxRangeB> const& jacobian,
            DVectorConstField<IdxRangeB, Tor3DBasis_cov> const& gradB_cov,
            BstarOp Bstar_op)
        : m_mapping(mapping)
        , m_B_contra(B_contra)
        , m_jacobian(jacobian)
        , m_gradB_cov(gradB_cov)
        , m_Bstar_op(Bstar_op)
    {
        // Do not treat the case rhomin=0.
        assert(ddc::coordinate(get_idx_range<GridTor1>(B_contra).front()) > 1e-15);
    }

    /**
     * @brief Computes the advection field Avpar for the advection in vpar at a given mesh point, such that
     *  \frac{d v_{\parallel}}{dt} = Avpar
	 *  with Avpar = - \frac{1}{\sqrt{\hatAs} \frac{\mathbf{B}^\star_s}{B^\star_{\parallel s}} \cdot \boldsymbol{\nabla} \left(\mu  B + \hatZs \phi\right)} 
     * @param[in] idx_advecfield Index of that point.
     * @param[in] grad_gyroPhi_cov_tor2Dsplit Covariant gradient of the gyroaverage of Phi, distributed in space.
     *
     * @return advecfield_point Advection coefficient.
     */
    KOKKOS_FUNCTION double operator()(
            IdxAdvecField const idx_advecfield,
            DVectorConstField<IdxRangeGradGryoPhi, Tor3DBasis_cov> const
                    grad_gyroPhi_cov_tor2Dsplit) const
    {
        IdxB idx_B(idx_advecfield);
        IdxBstar idx_Bstar(idx_advecfield);
        IdxGradGryoPhi idx_gradPhi(idx_advecfield);

        double const Bstar_parallel_point = m_Bstar_op.get_Bstar_parallel(idx_Bstar);
        DVector<Tor1, Tor2, Tor3> Bstar_contra_point = m_Bstar_op.get_Bstar_contra(idx_Bstar);

        DVector<Tor1_cov, Tor2_cov, Tor3_cov> const gradB_cov_point = m_gradB_cov(idx_B);
        DVector<Tor1_cov, Tor2_cov, Tor3_cov> const grad_gyroPhi_cov_point
                = grad_gyroPhi_cov_tor2Dsplit(idx_gradPhi);

        double const mu = ddc::coordinate(IdxMu(idx_advecfield));
        double const hat_Zs = charge(IdxSp(idx_Bstar));
        double const hat_As = mass(IdxSp(idx_Bstar));

        DVector<Tor1_cov, Tor2_cov, Tor3_cov> grad_muB_plus_ZsPhi_cov_point
                = mu * gradB_cov_point + hat_Zs * grad_gyroPhi_cov_point;

        double const Bstar_dot_grad
                = scalar_product(Bstar_contra_point, grad_muB_plus_ZsPhi_cov_point);

        return -Bstar_dot_grad / (Kokkos::sqrt(hat_As) * Bstar_parallel_point);
    }


    /**
     * @brief Computes the coefficient for the advection in vpar on the whole mesh.
     *
     * @param[out] advectionfield_vpar Field to be filled.
     * @param[in] grad_gyroPhi_cov_tor2Dsplit Covariant gradient of the gyroaverage of Phi, distributed in space.
     */
    void operator()(
            Field<double, IdxRangeAdvecField> advectionfield_vpar,
            DVectorConstField<IdxRangeGradGryoPhi, Tor3DBasis_cov> const
                    grad_gyroPhi_cov_tor2Dsplit) const
    {
        IdxRangeAdvecField idxrange_advecvpar = get_idx_range(advectionfield_vpar);

        const std::source_location location = std::source_location::current();
        ddc::parallel_for_each(
                location.function_name(),
                Kokkos::DefaultExecutionSpace(),
                idxrange_advecvpar,
                KOKKOS_CLASS_LAMBDA(IdxAdvecField const idx_advecfieldvpar) {
                    advectionfield_vpar(idx_advecfieldvpar)
                            = (*this)(idx_advecfieldvpar, grad_gyroPhi_cov_tor2Dsplit);
                });
    }
};
