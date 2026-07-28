// SPDX-License-Identifier: MIT

#pragma once

#include "geometry_tokamaxi.hpp"
#include "species_info.hpp"

/**
 * @brief
* 
* Bstar operator where Bstar_parallel = B and Bstar_contra = B_contra
*/
template <class IdxRangeBstar>
class BstarEqB
{
private:
    using IdxBstar = typename IdxRangeBstar::discrete_element_type;
    using IdxRangeB = ddc::remove_dims_of_t<IdxRangeBstar, Species, GridVpar>;
    using IdxB = typename IdxRangeB::discrete_element_type;

    // Contravariant components of the magnetic field B
    DVectorConstField<IdxRangeB, Tor3DBasis> m_B_contra;

    // Magnetic field B on the 2D poloidal cross-section in toroidal coordinates
    DConstFieldTor2D m_B_norm;

public:
    /**
     * @brief The constructor for the Bstar class.
     * @param[in] B_contra The magnetic field contravariant components
     * @param[in] B_norm The magnetic field
     */
    BstarEqB(
            DVectorConstField<IdxRangeB, Tor3DBasis> const& B_contra,
            DConstField<IdxRangeB> const& B_norm)
        : m_B_contra(B_contra)
        , m_B_norm(B_norm) {};


    ~BstarEqB() = default;


    /**
     * @return The magnetic field
     */
    KOKKOS_FUNCTION DConstFieldTor2D get_B_norm() const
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
     *  @f$\Bparstar(r,\theta,\vpar) = B(r,\theta) @f$ 
     * @param[in] idx_Bstar Index where Bstar is computed.
     * @return Value of Bstar_parallel at asked position.
     */
    KOKKOS_FUNCTION double get_Bstar_parallel(IdxBstar idx_Bstar) const
    {
        IdxB idx_B(idx_Bstar);
        return get_B_norm(idx_B);
    }


    /**
     * @brief Computes the contravariant components of Bstar at a specific position
     * @param[in] idx_Bstar Index where Bstar is computed.
     * @return Value of Bstar contravariant components at asked position.
     */
    KOKKOS_FUNCTION DVector<Tor1, Tor2, Tor3> get_Bstar_contra(IdxBstar idx_Bstar) const
    {
        IdxB idx_B(idx_Bstar);
        DVector<Tor1, Tor2, Tor3> Bstar_contra_point;

        // Bstar_contra = B_contra
        ddcHelper::get<Tor1>(Bstar_contra_point) = ddcHelper::get<Tor1>(m_B_contra)(idx_B);
        ddcHelper::get<Tor2>(Bstar_contra_point) = ddcHelper::get<Tor2>(m_B_contra)(idx_B);
        ddcHelper::get<Tor3>(Bstar_contra_point) = ddcHelper::get<Tor3>(m_B_contra)(idx_B);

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
