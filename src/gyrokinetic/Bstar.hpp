// SPDX-License-Identifier: MIT

#pragma once

#include "coordinates_torus.hpp"
#include "ddc_aliases_torus.hpp"
#include "geometry_velocity.hpp"
#include "math_tools.hpp"
#include "metric_tensor_evaluator.hpp"
#include "species_info.hpp"

/**
 * @brief
* 
* Bstar operator where Bstar_s(x,vpar) , with x representing the 2D or 3D spatial dimensions
* is defined for each species @f$ s @f$ as :
*  @f$\hatBparstar(x,\vpar) = \hatB(x) +
*     \frac{\sqrt{\hatAs}}{\hatZs}\frac{\hatvGpars}{\hatB} \vecb\cdot\hatvecJ @f$
*/
template <class Toroidal3DToCartesianMapping, class IdxRangeBstar>
class Bstar
{
    static_assert(is_mapping_v<Toroidal3DToCartesianMapping>);

private:
    using IdxBstar = typename IdxRangeBstar::discrete_element_type;
    using IdxRangeB = ddc::remove_dims_of_t<IdxRangeBstar, Species, GridVpar>;
    using IdxB = typename IdxRangeB::discrete_element_type;
    using IdxRangeSpatial = ddc::remove_dims_of_t<IdxRangeBstar, Species, GridVpar>;
    using IdxSpatial = typename IdxRangeSpatial::discrete_element_type;
    using CoordSpatial = ddc::coordinate_of_t<IdxSpatial>;
    using ToroidalToCartesianMetricTensorEvaluator
            = MetricTensorEvaluator<Toroidal3DToCartesianMapping, CoordSpatial>;

    // For mapping and metric definition
    Toroidal3DToCartesianMapping m_mapping;
    ToroidalToCartesianMetricTensorEvaluator m_get_metric;

    // Contravariant components of the magnetic field B
    DVectorConstField<IdxRangeB, Tor3DBasis> m_B_contra;

    // Magnetic field B on the 2D poloidal cross-section in toroidal coordinates
    DConstField<IdxRangeB> m_B_norm;

    // Contravariant components of the current density mu0_J
    DVectorConstField<IdxRangeB, Tor3DBasis> m_mu0J_contra;

public:
    using idxrange_Bstar = IdxRangeBstar;

    /**
     * @brief The constructor for the Bstar class.
     * @param[in] B_contra The magnetic field contravariant components
     * @param[in] B_norm The magnetic field
     * @param[in] mu0J_contra The current density contravariant components
     */
    Bstar(Toroidal3DToCartesianMapping const& mapping,
          ToroidalToCartesianMetricTensorEvaluator const& get_metric,
          DVectorConstField<IdxRangeB, Tor3DBasis> const& B_contra,
          DConstField<IdxRangeB> B_norm,
          DVectorConstField<IdxRangeB, Tor3DBasis> const& mu0J_contra)
        : m_mapping(mapping)
        , m_get_metric(get_metric)
        , m_B_contra(B_contra)
        , m_B_norm(B_norm)
        , m_mu0J_contra(mu0J_contra) {};

    ~Bstar() = default;

    /**
     * @return The magnetic field
     */
    KOKKOS_FUNCTION DConstField<IdxRangeB> get_B_norm() const
    {
        return m_B_norm;
    }


    /**
     * @return The magnetic field at a given position
     */
    KOKKOS_FUNCTION double get_B_norm(IdxB idx_B) const
    {
        return m_B_norm(idx_B);
    }


    /**
     * @brief Computes the contravariant components of mu0J_perp at a specific position
     * @param[in] idx_spatial Index of the spatial location where the components are computed.
     * @return Value of mu0J_perp contravariant components at the asked position.
     */
    KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> get_mu0Jperp_contra(IdxSpatial idx_spatial) const
    {
        IdxB idx_B(idx_spatial);
        double const inv_B_norm_point = 1. / m_B_norm(idx_B);
        //--> mu0J_parallel = mu0J.vec_b
        double const mu0Jparallel_contra_point = scalar_product(
                                                         m_get_metric(idx_spatial),
                                                         m_mu0J_contra(idx_spatial),
                                                         m_B_contra(idx_spatial))
                                                 * inv_B_norm_point;
        //--> mu0J_perp.gradxi = mu0J.gradxi - mu0J_parallel * b.gradxi
        DVector<Tor1, Tor2, Tor3> mu0Jperp_contra_point(
                ddcHelper::get<Tor1>(m_mu0J_contra(idx_B)),
                ddcHelper::get<Tor2>(m_mu0J_contra(idx_B))
                        - mu0Jparallel_contra_point * ddcHelper::get<Tor2>(m_B_contra(idx_B))
                                  * inv_B_norm_point,
                ddcHelper::get<Tor3>(m_mu0J_contra(idx_B))
                        - mu0Jparallel_contra_point * ddcHelper::get<Tor3>(m_B_contra(idx_B))
                                  * inv_B_norm_point);

        return mu0Jperp_contra_point;
    }


    /**
     * @brief Computes Bstar_parallel for each species @f$ s @f$ as,
     *  @f$\hatBparstar(x,\vpar) = \hatB(x) + 
     *      \frac{\sqrt{\hatAs}}{\hatZs}\frac{\hatvGpars}{\hatB} \vecb\cdot\hatvecJ @f$
     * @param[in] idx_Bstar Index where Bstar is computed.
     * @return Value of Bstar_parallel at asked position.
     */
    KOKKOS_FUNCTION double get_Bstar_parallel(IdxBstar idx_Bstar) const
    {
        IdxSp idx_kinsp(idx_Bstar);
        IdxSpatial idx_spatial(idx_Bstar);
        IdxVpar idx_vpar(idx_Bstar);
        double const hat_Zs = charge(idx_kinsp);
        double const hat_As = mass(idx_kinsp);
        double const vpar = ddc::coordinate(idx_vpar);
        double const B_norm_point = m_B_norm(idx_spatial);
        double const coeff_mu0J = Kokkos::sqrt(hat_As) * vpar / (hat_Zs * B_norm_point);
        double const mu0_vecb_cdot_vecJ_point = scalar_product(
                                                        m_get_metric(idx_spatial),
                                                        m_mu0J_contra(idx_spatial),
                                                        m_B_contra(idx_spatial))
                                                / m_B_norm(idx_spatial);
        // Bstar_parallel = B + sqrt(As)/Zs * vpar/B * b.mu0 J
        return B_norm_point + coeff_mu0J * mu0_vecb_cdot_vecJ_point;
    }


    /**
     * @brief Computes the contravariant components of Bstar at a specific position
     * @param[in] idx_Bstar Index where Bstar is computed.
     * @return Value of Bstar contravariant components at asked position.
     */
    KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> get_Bstar_contra(IdxBstar idx_Bstar) const
    {
        IdxB idx_B(idx_Bstar);
        IdxSp idx_kinsp(idx_Bstar);
        IdxVpar idx_vpar(idx_Bstar);
        double const hat_Zs = charge(idx_kinsp);
        double const hat_As = mass(idx_kinsp);
        double const vpar = ddc::coordinate(idx_vpar);
        double const B_norm_point = m_B_norm(idx_B);
        double const coeff_mu0J = Kokkos::sqrt(hat_As) * vpar / (hat_Zs * B_norm_point);
        DVector<Tor1, Tor2, Tor3> mu0J_contra_point = m_mu0J_contra(idx_B);
        DVector<Tor1, Tor2, Tor3> Bstar_contra_point;
        // Bstar_contra = B_contra + \sqrt(As)/Zs * vpar/B * mu0J_contra
        ddcHelper::get<Tor1>(Bstar_contra_point)
                = ddcHelper::get<Tor1>(m_B_contra)(idx_B)
                  + coeff_mu0J * ddcHelper::get<Tor1>(mu0J_contra_point);
        ddcHelper::get<Tor2>(Bstar_contra_point)
                = ddcHelper::get<Tor2>(m_B_contra)(idx_B)
                  + coeff_mu0J * ddcHelper::get<Tor2>(mu0J_contra_point);
        ddcHelper::get<Tor3>(Bstar_contra_point)
                = ddcHelper::get<Tor3>(m_B_contra)(idx_B)
                  + coeff_mu0J * ddcHelper::get<Tor3>(mu0J_contra_point);

        return Bstar_contra_point;
    }


    /**
     * @brief Computes Bstar_parallel for each species @f$ s @f$
     * @param[inout] Bstar_parallel Field containing Bstar_parallel = Bstar(species, tor2D, vpar).
     * @return A Field containing Bstar_parallel(species, tor2D, vpar).
     */
    void operator()(DField<IdxRangeBstar> Bstar_parallel) const
    {
        IdxRangeBstar idxrange_Bstar(get_idx_range(Bstar_parallel));
        const std::source_location location = std::source_location::current();
        ddc::parallel_for_each(
                location.function_name(),
                Kokkos::DefaultExecutionSpace(),
                idxrange_Bstar,
                KOKKOS_CLASS_LAMBDA(IdxBstar const idx_Bstar) {
                    Bstar_parallel(idx_Bstar) = get_Bstar_parallel(idx_Bstar);
                });
    }


    /**
     * @brief Computes Bstar contravariant components.
     * @param[inout] Bstar_contra Field containing Bstar contravariant components.
     */
    void operator()(DVectorField<IdxRangeBstar, Tor3DBasis> Bstar_contra) const
    {
        IdxRangeBstar idxrange_Bstar(get_idx_range(Bstar_contra));
        const std::source_location location = std::source_location::current();
        ddc::parallel_for_each(
                location.function_name(),
                Kokkos::DefaultExecutionSpace(),
                idxrange_Bstar,
                KOKKOS_CLASS_LAMBDA(IdxBstar const idx_Bstar) {
                    DVector<Tor1, Tor2, Tor3> Bstar_contra_point = get_Bstar_contra(idx_Bstar);
                    ddcHelper::get<Tor1>(Bstar_contra)(idx_Bstar)
                            = ddcHelper::get<Tor1>(Bstar_contra_point);
                    ddcHelper::get<Tor2>(Bstar_contra)(idx_Bstar)
                            = ddcHelper::get<Tor2>(Bstar_contra_point);
                    ddcHelper::get<Tor3>(Bstar_contra)(idx_Bstar)
                            = ddcHelper::get<Tor3>(Bstar_contra_point);
                });
    }


    /**
     * @brief Computes Bstar_parallel and Bstar contravariant components.
     * @param[inout] Bstar_contra Field containing Bstar contravariant components.
     * @param[inout] Bstar_parallel Field containing Bstar_parallel = Bstar(species, tor2D, vpar).
     */
    void operator()(
            DVectorField<IdxRangeBstar, Tor3DBasis> Bstar_contra,
            DField<IdxRangeBstar> Bstar_parallel) const
    {
        IdxRangeBstar idxrange_Bstar(get_idx_range(Bstar_parallel));
        const std::source_location location = std::source_location::current();
        ddc::parallel_for_each(
                location.function_name(),
                Kokkos::DefaultExecutionSpace(),
                idxrange_Bstar,
                KOKKOS_CLASS_LAMBDA(IdxBstar const idx_Bstar) {
                    Bstar_parallel(idx_Bstar) = get_Bstar_parallel(idx_Bstar);
                    DVector<Tor1, Tor2, Tor3> Bstar_contra_point = get_Bstar_contra(idx_Bstar);
                    ddcHelper::get<Tor1>(Bstar_contra)(idx_Bstar)
                            = ddcHelper::get<Tor1>(Bstar_contra_point);
                    ddcHelper::get<Tor2>(Bstar_contra)(idx_Bstar)
                            = ddcHelper::get<Tor2>(Bstar_contra_point);
                    ddcHelper::get<Tor3>(Bstar_contra)(idx_Bstar)
                            = ddcHelper::get<Tor3>(Bstar_contra_point);
                });
    }
};
