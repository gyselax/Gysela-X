// SPDX-License-Identifier: MIT

#pragma once

#include <mpi.h>

#include <memory>

#include <ddc/ddc.hpp>

#include "Bstar.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "ddc_aliases.hpp"
#include "ddc_aliases_species.hpp"
#include "ddc_helper.hpp"
#include "geometry_torus.hpp"
#include "geometry_velocity.hpp"
#include "gyroaverage_operator.hpp"
#include "mpilayout.hpp"
#include "mpitools.hpp"
#include "mpitransposealltoall.hpp"
#include "quadrature.hpp"

/**
 * @brief A class which computes charges density required for RHS of Quasi-neutrality solver.
 *
 * A class which computes charges density at a spacial coordinate @f$z@f$ as:
 * @f$ \int_{\mu} \sum_s q_s <\int_{v_\parallel} J_v f_s(z,v_\parallel,\mu) dv_\parallel> d\mu @f$
 * where @f$ q_s @f$ is the charge of the species @f$ s @f$,
 * @f$ J_v @f$ is the velocity jacobian equal to @f$ 2\pi \Bparstar @f$,
 * @f$ f_s(z,v_\parallel,\mu) @f$ is the distribution function of species @f$ s @f$,
 * and @f$< >@f$ is the gyro-average operator.
 *
 * The class is shared by the TokamAxi simulation (4D distribution function, no phi dimension)
 * and the Tokamak simulation (5D, with a phi dimension). It is templated on the two index ranges
 * describing the distribution function decompositions, from which every other index range is
 * deduced. When GridTor3 is part of IdxRangeFDistribTor2DSplit, the phi-specific index-range adjustments
 * are compiled in; otherwise the axisymmetric code path is compiled.
 */
template <
        class IdxRangeFDistribTor2DSplit,
        class IdxRangeFDistribV2DSplit,
        class BstarOp,
        class GyroaverageOperatorType,
        class IdxRangeEquilMoments
        = ddc::remove_dims_of_t<IdxRangeFDistribTor2DSplit, GridVpar, GridMu>>
class ChargeDensity
{
private:
    /// The (r,theta[,phi]) index range of the electrostatic potential / charge density.
    using IdxRangeSpace
            = ddc::remove_dims_of_t<IdxRangeFDistribTor2DSplit, Species, GridVpar, GridMu>;
    /// The (sp,r,theta[,phi],mu) index range of the RHS, distributed in space.
    using IdxRangeSpSpaceMu = ddc::remove_dims_of_t<IdxRangeFDistribTor2DSplit, GridVpar>;
    /// The (sp,mu,r,theta[,phi]) index range of the RHS, distributed in mu.
    using IdxRangeSpMuSpace = ddc::remove_dims_of_t<IdxRangeFDistribV2DSplit, GridVpar>;
    using IdxRangeMuSpace = ddc::remove_dims_of_t<IdxRangeSpMuSpace, Species>;

    static bool constexpr has_tor3 = ddc::in_tags_v<GridTor3, ddc::to_type_seq_t<IdxRangeSpace>>;

    // IdxRange<GridTor3> or IdxRange<>
    using IdxRangeTor3 = ddc::remove_dims_of_t<IdxRangeSpace, GridTor1, GridTor2>;

    using LayoutMu_Tor2DSplit = MPILayout<IdxRangeSpSpaceMu, GridTor2, GridTor1>;
    using LayoutMu_MuTor3Split = std::conditional_t<
            has_tor3,
            MPILayout<IdxRangeSpMuSpace, GridMu, GridTor3>,
            MPILayout<IdxRangeSpMuSpace, GridMu>>;

    /// Discrete elements (the per-geometry generated Idx... aliases are not available here).
    using IdxFDistrib = typename IdxRangeFDistribTor2DSplit::discrete_element_type;
    using IdxSpSpaceMu = typename IdxRangeSpSpaceMu::discrete_element_type;
    using IdxSpMuSpace = typename IdxRangeSpMuSpace::discrete_element_type;
    using IdxMuSpace = typename IdxRangeMuSpace::discrete_element_type;
    using IdxEquilMoments = typename IdxRangeEquilMoments::discrete_element_type;

    using IdxBstar = typename BstarOp::IdxBstar;
    using IdxB = typename BstarOp::IdxB;

    MPI_Comm m_comm_tor3split;
    MPITransposeAllToAll<LayoutMu_Tor2DSplit, LayoutMu_MuTor3Split> m_transpose_tor2D_mutor3;
    Quadrature<IdxRangeVpar, IdxRangeFDistribTor2DSplit> m_quadrature_vpar;
    Quadrature<IdxRangeMu, IdxRangeMuSpace> m_quadrature_mu;
    DConstField<IdxRangeEquilMoments> m_density_equil;
    DConstField<IdxRangeEquilMoments> m_temperature_equil;
    DConstField<IdxRangeEquilMoments> m_parallel_momentum_equil;

    BstarOp m_Bstars_op;

    std::unique_ptr<GyroaverageOperatorType> const& m_gyroaverage_ptr;

public:
    /**
     * @brief Create a ChargeDensity object.
     * @param[in] comm MPI communicator across which the calculation is carried out.
     * @param[in] transpose_tor2D_mu MPI transposition between distribution in space and in mu.
     * @param[in] quadrature_coeffs_dvpar Coefficients of the quadrature in vpar.
     * @param[in] quadrature_coeffs_dmu Coefficients of the quadrature in mu.
     * @param[in] density_equil The Equilibrium density of the species.
     * @param[in] temperature_equil Equilibrium temperature of the species.
     * @param[in] parallel_momentum_equil Equilibrium parallel velocity of the species.
     * @param[in] Bstars_op Operator representing Bstar.
     * @param[in] gyroaverage_ptr Gyroaverage operator (or nullptr).
     */
    explicit ChargeDensity(
            MPI_Comm const& comm,
            MPITransposeAllToAll<LayoutMu_Tor2DSplit, LayoutMu_MuTor3Split> const&
                    transpose_tor2D_mutor3,
            DConstFieldVpar const& quadrature_coeffs_dvpar,
            DConstFieldMu const& quadrature_coeffs_dmu,
            DConstField<IdxRangeEquilMoments> const& density_equil,
            DConstField<IdxRangeEquilMoments> const& temperature_equil,
            DConstField<IdxRangeEquilMoments> const& parallel_momentum_equil,
            BstarOp const& Bstars_op,
            std::unique_ptr<GyroaverageOperatorType> const& gyroaverage_ptr)
        : m_transpose_tor2D_mutor3(transpose_tor2D_mutor3)
        , m_quadrature_vpar(quadrature_coeffs_dvpar)
        , m_quadrature_mu(quadrature_coeffs_dmu)
        , m_density_equil(density_equil)
        , m_temperature_equil(temperature_equil)
        , m_parallel_momentum_equil(parallel_momentum_equil)
        , m_Bstars_op(Bstars_op)
        , m_gyroaverage_ptr(gyroaverage_ptr)
    {
        if constexpr (has_tor3) {
            int rank;
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            IdxRangeTor3 idxrange_tor3_global(
                    transpose_tor2D_mutor3.template get_local_idx_range<LayoutMu_Tor2DSplit>());
            IdxRangeTor3 idxrange_tor3_split(
                    transpose_tor2D_mutor3.template get_local_idx_range<LayoutMu_MuTor3Split>());
            assert(idxrange_tor3_global.size() % idxrange_tor3_split.size() == 0);
            int tor3_rank = (idxrange_tor3_split.front() - idxrange_tor3_global.front()).value()
                            / idxrange_tor3_split.size();
            MPI_Comm_split(comm, tor3_rank, rank, &m_comm_tor3split);
        } else {
            m_comm_tor3split = comm;
        }
    }

    /**
     * @brief Computes the charge density from the distribution function.
     * @param[out] charge_density_tor3split Charge density distributed along tor3 if the dimension exists.
     * @param[in] allfdistribu_tor2Dsplit Distribution functions, distributed in space.
     */
    void operator()(
            DField<IdxRangeSpace> charge_density_tor3split,
            DConstField<IdxRangeFDistribTor2DSplit> const& allfdistribu_tor2Dsplit) const
    {
        IdxRangeSpSpaceMu idxrange_space_split
                = m_transpose_tor2D_mutor3.template get_local_idx_range<LayoutMu_Tor2DSplit>();
        IdxRangeSpMuSpace idxrange_tor3_mu_split
                = m_transpose_tor2D_mutor3.template get_local_idx_range<LayoutMu_MuTor3Split>();

        // Allocate working arrays for the RHS
        DFieldMem<IdxRangeSpSpaceMu>
                rhs_partial_sp_space_mu_alloc("rhs_partial_sp_space_mu", idxrange_space_split);
        DField<IdxRangeSpSpaceMu> rhs_partial_sp_space_mu
                = get_field(rhs_partial_sp_space_mu_alloc);
        DFieldMem<IdxRangeSpMuSpace>
                rhs_partial_sp_mu_space_alloc("rhs_partial_sp_mu_space", idxrange_tor3_mu_split);
        DField<IdxRangeSpMuSpace> rhs_partial_sp_mu_space
                = get_field(rhs_partial_sp_mu_space_alloc);

        ddc::parallel_fill(rhs_partial_sp_space_mu, 0.0);
        ddc::parallel_fill(rhs_partial_sp_mu_space, 0.0);

        // Integrate in vpar (while subtracting the equilibrium Maxwellian)
        // TODO(Kevin O): pre-compute Maxwellian or compute after reduction in vpar
        BstarOp const Bstars_op_proxy = m_Bstars_op;
        DConstField<IdxRangeEquilMoments> const density_equil_proxy
                = get_const_field(m_density_equil);
        DConstField<IdxRangeEquilMoments> const temperature_equil_proxy
                = get_const_field(m_temperature_equil);
        DConstField<IdxRangeEquilMoments> const parallel_momentum_equil_proxy
                = get_const_field(m_parallel_momentum_equil);
        m_quadrature_vpar(
                Kokkos::DefaultExecutionSpace(),
                rhs_partial_sp_space_mu,
                KOKKOS_LAMBDA(IdxFDistrib const idx_fdistribu) {
                    Idx<Species, GridTor1, GridTor2, GridVpar> const idx_sptor2dvpar(idx_fdistribu);
                    IdxEquilMoments const idx_equil_moments(idx_fdistribu);
                    IdxBstar const idx_bstar(idx_fdistribu);
                    IdxB const idx_b(idx_fdistribu);
                    Idx<GridTor1, GridTor2> const idx_tor2d(idx_fdistribu);
                    IdxVpar const idx_vpar(idx_fdistribu);
                    IdxMu const idx_mu(idx_fdistribu);
                    double const density_equil_s = density_equil_proxy(idx_equil_moments);
                    double const temperature_equil_s = temperature_equil_proxy(idx_equil_moments);
                    double const parallel_momentum_equil_s
                            = parallel_momentum_equil_proxy(idx_equil_moments);
                    double const vpar = ddc::coordinate(idx_vpar);
                    double const mu = ddc::coordinate(idx_mu);
                    double const inv_2piT = 1. / (2. * M_PI * temperature_equil_s);
                    double const coeff_maxw = Kokkos::sqrt(inv_2piT) * inv_2piT;
                    double const energy = (0.5 * (vpar - parallel_momentum_equil_s)
                                                   * (vpar - parallel_momentum_equil_s)
                                           + mu * Bstars_op_proxy.get_B_norm(idx_b))
                                          / temperature_equil_s;
                    double const fequil_s = coeff_maxw * density_equil_s * Kokkos::exp(-energy);

                    // Computation of sum_s int_{vpar} int_{mu} J_v q_s (f_s-f_{s,equil}) dvpar dmu
                    double const twopi_Bstar_s
                            = 2. * M_PI * Bstars_op_proxy.get_Bstar_parallel(idx_bstar);
                    return twopi_Bstar_s * (allfdistribu_tor2Dsplit(idx_fdistribu) - fequil_s);
                });

        // Transpose to have all the information in the cross-section
        m_transpose_tor2D_mutor3(
                Kokkos::DefaultExecutionSpace(),
                rhs_partial_sp_mu_space,
                get_const_field(rhs_partial_sp_space_mu));

        // Gyroaverage
        if (m_gyroaverage_ptr != nullptr)
            (*m_gyroaverage_ptr)(rhs_partial_sp_mu_space);

        ddc::parallel_fill(charge_density_tor3split, 0.0);

        // Integrate in mu (for the local values) and sum in species
        IdxRange<Species> const idx_range_kinspec = get_idx_range<Species>(allfdistribu_tor2Dsplit);
        m_quadrature_mu(
                Kokkos::DefaultExecutionSpace(),
                charge_density_tor3split,
                KOKKOS_LAMBDA(IdxMuSpace const idx_muspace) {
                    double sum = 0.0;
                    for (Idx<Species> const isp : idx_range_kinspec) {
                        IdxSpMuSpace idx_full(isp, idx_muspace);
                        sum += charge(isp) * rhs_partial_sp_mu_space(idx_full);
                    }
                    return sum;
                });

        Kokkos::fence();

        // Apply an MPI reduction to finish the integration in mu
        MPI_Allreduce(
                MPI_IN_PLACE,
                charge_density_tor3split.data_handle(),
                charge_density_tor3split.size(),
                MPI_type_descriptor_t<double>,
                MPI_SUM,
                m_comm_tor3split);
    }
};
