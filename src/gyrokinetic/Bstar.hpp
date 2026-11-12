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
 * is defined as:
 * \boldsymbol{B}^{\star}_{s} = \boldsymbol{B} + \frac{\sqrt{\hatAs}}{\hatZs}  v_\parallel \boldsymbol{\nabla} \times \boldsymbol{b}
 * and
 * B^{\star}_{\parallel s} = \boldsymbol{b} \cdot \boldsymbol{B}^\star_{s}
 *
 * where \boldsymbol{b} = \boldsymbol{B} / |\boldsymbol{B}| is the unit magnetic field vector.
 */
template <class Toroidal3DToCartesianMapping, class IdxRangeBstar, class MetricTensorType>
class Bstar
{
    static_assert(is_mapping_v<Toroidal3DToCartesianMapping>);

private:
    using IdxRangeB = ddc::remove_dims_of_t<IdxRangeBstar, Species, GridVpar>;
    using IdxRangeSpatial = ddc::remove_dims_of_t<IdxRangeBstar, Species, GridVpar>;
    using IdxSpatial = typename IdxRangeSpatial::discrete_element_type;
    using CoordSpatial = ddc::coordinate_of_t<IdxSpatial>;
    using ToroidalToCartesianMetricTensorEvaluator = MetricTensorType;

public:
    // The type of the Idx used to access an element of Bstar
    using IdxBstar = typename IdxRangeBstar::discrete_element_type;

    // The type of the Idx used to access an element of B
    using IdxB = typename IdxRangeB::discrete_element_type;

private:
    // For mapping and metric definition
    Toroidal3DToCartesianMapping m_mapping;
    ToroidalToCartesianMetricTensorEvaluator m_get_metric;

    // Contravariant components of the magnetic field B
    DVectorConstField<IdxRangeB, Tor3DBasis> m_B_contra;

    // Magnetic field B on the 2D poloidal cross-section in toroidal coordinates
    DConstField<IdxRangeB> m_B_norm;

    // Contravariant components of curl(b) where b = B/|B|
    DVectorConstField<IdxRangeB, Tor3DBasis> m_curlb_contra;

    // b · curl(b) where b = B/|B|
    DConstField<IdxRangeB> m_b_dot_curlb;

public:
    using idxrange_Bstar = IdxRangeBstar;

    /**
     * @brief The constructor for the Bstar class.
     * @param[in] mapping The mapping from toroidal to cartesian coordinates.
     * @param[in] get_metric The metric tensor evaluator.
     * @param[in] B_contra The magnetic field contravariant components.
     * @param[in] B_norm The magnetic field norm.
     * @param[in] curlb_contra The curl of unit magnetic field b contravariant components.
     * @param[in] b_dot_curlb The dot product of b and curl(b).
     */
    Bstar(Toroidal3DToCartesianMapping const& mapping,
          ToroidalToCartesianMetricTensorEvaluator const& get_metric,
          DVectorConstField<IdxRangeB, Tor3DBasis> const& B_contra,
          DConstField<IdxRangeB> B_norm,
          DVectorConstField<IdxRangeB, Tor3DBasis> const& curlb_contra,
          DConstField<IdxRangeB> b_dot_curlb)
        : m_mapping(mapping)
        , m_get_metric(get_metric)
        , m_B_contra(B_contra)
        , m_B_norm(B_norm)
        , m_curlb_contra(curlb_contra)
        , m_b_dot_curlb(b_dot_curlb) {};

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
     * @brief Computes Bstar_parallel for each species @f$ s @f$ as,
     * B^{\star}_{\parallel s} = \boldsymbol{b} \cdot \boldsymbol{B}^\star_{s}
     * where \boldsymbol{B}^\star_{s} = \boldsymbol{B} + \frac{\sqrt{\hatAs}}{\hatZs} v_\parallel \boldsymbol{\nabla} \times \boldsymbol{b}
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

        // Compute coefficient: sqrt(\hatAs) * v_parallel / \hatZs
        double const coeff = Kokkos::sqrt(hat_As) * vpar / hat_Zs;

        // Bstar_parallel = b · B + (sqrt(\hatAs) * v_parallel / \hatZs) * b · curl(b)
        return B_norm_point + coeff * m_b_dot_curlb(idx_spatial);
    }


    /**
     * @brief Computes the contravariant components of Bstar at a specific position
     * \boldsymbol{B}^\star_{s} = \boldsymbol{B} + \frac{\sqrt{\hatAs}}{\hatZs} v_\parallel \boldsymbol{\nabla} \times \boldsymbol{b}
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

        // Compute coefficient: sqrt(\hatAs) * v_parallel / \hatZs
        double const coeff = Kokkos::sqrt(hat_As) * vpar / hat_Zs;

        DVector<Tor1, Tor2, Tor3> Bstar_contra_point;

        // Bstar = B + (sqrt(\hatAs) * v_parallel / \hatZs) * curl(b)
        ddcHelper::get<Tor1>(Bstar_contra_point)
                = ddcHelper::get<Tor1>(m_B_contra)(idx_B)
                  + coeff * ddcHelper::get<Tor1>(m_curlb_contra)(idx_B);
        ddcHelper::get<Tor2>(Bstar_contra_point)
                = ddcHelper::get<Tor2>(m_B_contra)(idx_B)
                  + coeff * ddcHelper::get<Tor2>(m_curlb_contra)(idx_B);
        ddcHelper::get<Tor3>(Bstar_contra_point)
                = ddcHelper::get<Tor3>(m_B_contra)(idx_B)
                  + coeff * ddcHelper::get<Tor3>(m_curlb_contra)(idx_B);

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
