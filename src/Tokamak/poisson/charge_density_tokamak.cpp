// SPDX-License-Identifier: MIT

#include <ddc/ddc.hpp>

#include "charge_density_tokamak.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "ddc_helper.hpp"
#include "mpitools.hpp"
#include "species_info.hpp"

ChargeDensityTokamak::ChargeDensityTokamak(
        MPI_Comm const& comm,
        MPITransposeAllToAll<LayoutTor3DMu_Tor2DSplit, LayoutTor3DMu_MuSplit> const&
                transpose_tor2D_mu,
        DConstFieldVpar const& quadrature_coeffs_dvpar,
        DConstFieldMu const& quadrature_coeffs_dmu,
        DConstFieldSpTor2D const& density_equil,
        DConstFieldSpTor2D const& temperature_equil,
        DConstFieldSpTor2D const& Upar_equil,
        BstarOp const& Bstars_op,
        std::unique_ptr<GyroaverageOperatorType> const& gyroaverage_ptr)
    : m_comm(comm)
    , m_transpose_tor2D_mu(transpose_tor2D_mu)
    , m_quadrature_vpar(quadrature_coeffs_dvpar)
    , m_quadrature_mu(quadrature_coeffs_dmu)
    , m_density_equil(density_equil)
    , m_temperature_equil(temperature_equil)
    , m_Upar_equil(Upar_equil)
    , m_Bstars_op(Bstars_op)
    , m_gyroaverage_ptr(gyroaverage_ptr)
{
}

void ChargeDensityTokamak::operator()(
        DFieldTor3D charge_density_tor3split,
        DConstFieldSpTor3DV2D const& allfdistribu_tor2Dsplit) const
{
    IdxRangeTor3 idxrange_tor3split(get_idx_range<GridTor3>(charge_density_tor3split));
    IdxRangeSpTor3DMu idxrange_tor3Dsplit
            = m_transpose_tor2D_mu.get_local_idx_range<LayoutTor3DMu_Tor2DSplit>();
    ddc::select<GridTor3>(idxrange_tor3Dsplit) = idxrange_tor3split;
    IdxRangeSpMuTor3D idxrange_muTor3split
            = m_transpose_tor2D_mu.get_local_idx_range<LayoutTor3DMu_MuSplit>();
    ddc::select<GridTor3>(idxrange_muTor3split) = idxrange_tor3split;
    // Allocate working arrays for the RHS
    DFieldMemSpTor3DMu rhs_partial_tor3Dsplit_alloc("rhs_partial_tor3Dsplit", idxrange_tor3Dsplit);
    DFieldSpTor3DMu rhs_partial_tor3Dsplit = get_field(rhs_partial_tor3Dsplit_alloc);
    DFieldMemSpMuTor3D
            rhs_partial_muTor3split_alloc("rhs_partial_muTor3split", idxrange_muTor3split);
    DFieldSpMuTor3D rhs_partial_muTor3split = get_field(rhs_partial_muTor3split_alloc);

    ddc::parallel_fill(rhs_partial_tor3Dsplit, 0.0);
    ddc::parallel_fill(rhs_partial_muTor3split, 0.0);

    // Integrate in vpar (while subtracting the equilibrium Maxwellian)
    // TODO(Kevin O): pre-compute Maxwellian or compute after reduction in vpar
    BstarOp const Bstars_op_proxy = m_Bstars_op;
    DConstFieldSpTor2D const density_equil_proxy = get_const_field(m_density_equil);
    DConstFieldSpTor2D const temperature_equil_proxy = get_const_field(m_temperature_equil);
    DConstFieldSpTor2D const Upar_equil_proxy = get_const_field(m_Upar_equil);
    m_quadrature_vpar(
            Kokkos::DefaultExecutionSpace(),
            rhs_partial_tor3Dsplit,
            KOKKOS_LAMBDA(IdxSpTor3DV2D const idx_sptor3dv2d) {
                IdxSpTor2DVpar const idx_sptor2dvpar(idx_sptor3dv2d);
                IdxSpTor2D const idx_sptor2d(idx_sptor3dv2d);
                IdxTor2D const idx_tor2d(idx_sptor3dv2d);
                IdxVpar const idx_vpar(idx_sptor3dv2d);
                IdxMu const idx_mu(idx_sptor3dv2d);
                double const density_equil_s = density_equil_proxy(idx_sptor2d);
                double const temperature_equil_s = temperature_equil_proxy(idx_sptor2d);
                double const Upar_equil_s = Upar_equil_proxy(idx_sptor2d);
                double const vpar = ddc::coordinate(idx_vpar);
                double const mu = ddc::coordinate(idx_mu);
                double const inv_2piT = 1. / (2. * M_PI * temperature_equil_s);
                double const coeff_maxw = Kokkos::sqrt(inv_2piT) * inv_2piT;
                double const energy = (0.5 * (vpar - Upar_equil_s) * (vpar - Upar_equil_s)
                                       + mu * Bstars_op_proxy.get_B_norm(idx_tor2d))
                                      / temperature_equil_s;
                double const fequil_s = coeff_maxw * density_equil_s * Kokkos::exp(-energy);

                // Computation of sum_s int_{vpar} int_{mu} J_v q_s (f_s-f_{s,equil}) dvpar dmu
                double const twopi_Bstar_s
                        = 2. * M_PI * Bstars_op_proxy.get_Bstar_parallel(idx_sptor2dvpar);
                return twopi_Bstar_s * (allfdistribu_tor2Dsplit(idx_sptor3dv2d) - fequil_s);
            });

    // Transpose to have all the information in the cross-section
    m_transpose_tor2D_mu(
            Kokkos::DefaultExecutionSpace(),
            rhs_partial_muTor3split,
            get_const_field(rhs_partial_tor3Dsplit));

    // Gyroaverage
    if (m_gyroaverage_ptr != nullptr)
        (*m_gyroaverage_ptr)(rhs_partial_muTor3split);

    ddc::parallel_fill(charge_density_tor3split, 0.0);

    // Integrate in mu (for the local values) and sum in species
    IdxRangeSp const idx_range_kinspec = get_idx_range<Species>(allfdistribu_tor2Dsplit);
    m_quadrature_mu(
            Kokkos::DefaultExecutionSpace(),
            charge_density_tor3split,
            KOKKOS_LAMBDA(IdxMuTor3D const idx_mutor2d) {
                double sum = 0.0;
                for (IdxSp const isp : idx_range_kinspec) {
                    IdxSpMuTor3D idx_full(isp, idx_mutor2d);
                    sum += charge(isp) * rhs_partial_muTor3split(idx_full);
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
            m_comm);
}
