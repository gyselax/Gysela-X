// SPDX-License-Identifier: MIT

#include <ddc/ddc.hpp>

#include "charge_density_calculator_tokamaxi.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "ddc_helper.hpp"
#include "mpitools.hpp"
#include "species_info.hpp"

ChargeDensityCalculatorTokamAxi::ChargeDensityCalculatorTokamAxi(
        MPI_Comm comm,
        DConstFieldV2D quadrature_coeffs,
        BstarTokamAxi Bstars_op)
    : m_comm(comm)
    , m_quadrature(quadrature_coeffs)
    , m_Bstars_op(Bstars_op)
{
}


void ChargeDensityCalculatorTokamAxi::operator()(
        DFieldTor2D rho,
        DConstFieldSpV2DTor2D allfdistribu_v2Dsplit) const
{
    Kokkos::Profiling::pushRegion("MpiChargeDensityCalculator");

    DFieldMemTor2D rho_local_alloc(get_idx_range(rho));
    DFieldTor2D rho_local = get_field(rho_local_alloc);
    BstarTokamAxi Bstars_op_proxy = m_Bstars_op;

    IdxRangeSp const idx_range_kinspec = get_idx_range<Species>(allfdistribu_v2Dsplit);
    //[TODO] See if not possible to simplify the access to kinetic charge on GPU
    host_t<DConstFieldSp> const charges_host = ddc::host_discrete_space<Species>().charges();
    host_t<DConstFieldSp> const kinetic_charges_host
            = charges_host[get_idx_range<Species>(allfdistribu_v2Dsplit)];

    auto const kinetic_charges_alloc
            = create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), kinetic_charges_host);
    DConstFieldSp kinetic_charges = get_const_field(kinetic_charges_alloc);
    m_quadrature(
            Kokkos::DefaultExecutionSpace(),
            rho_local,
            KOKKOS_LAMBDA(IdxTor2DV2D idx_tor2dv2d) {
                double sum = 0.0;
                for (IdxSp isp : idx_range_kinspec) {
                    // [TODO] Add gyroaverage operator
                    IdxTor2DVpar idx_tor2dvpar(idx_tor2dv2d);
                    IdxSpTor2DVpar idx_sptor2dvpar(isp, idx_tor2dvpar);
                    double twopi_Bstar_s = 2. * M_PI * Bstars_op_proxy(idx_sptor2dvpar);
                    sum += kinetic_charges(isp) * twopi_Bstar_s
                           * allfdistribu_v2Dsplit(isp, idx_tor2dv2d);
                }
                return sum;
            });
    Kokkos::DefaultExecutionSpace().fence("Fence local ChargeDensityCalculator");

    MPI_Allreduce(
            rho_local.data_handle(),
            rho.data_handle(),
            rho.size(),
            MPI_type_descriptor_t<double>,
            MPI_SUM,
            m_comm);

    Kokkos::Profiling::popRegion();
}
