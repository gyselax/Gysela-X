// SPDX-License-Identifier: MIT

#include <ddc/ddc.hpp>

#include "ddc_alias_inline_functions.hpp"
#include "ddc_helper.hpp"
#include "mpichargedensitycalculator.hpp"
#include "mpitools.hpp"
#include "species_info.hpp"

MpiKineticChargeDensityCalculator::MpiKineticChargeDensityCalculator(
        MPI_Comm comm)
    : m_comm(comm)
{
}

void MpiKineticChargeDensityCalculator::operator()(DFieldTor2D rho, DConstFieldSpV2DTor2D allfdistribu) const
{
    Kokkos::Profiling::pushRegion("MpiChargeDensityCalculator");

    DFieldMemTor2D rho_local_alloc(get_idx_range(rho));
    DFieldTor2D rho_local = get_field(rho_local_alloc);

    IdxRangeSp const idx_range_kinspec = get_idx_range<Species>(allfdistribu);
    //[TODO] See if not possible to simplify the access to kinetic charge on GPU
    host_t<DConstFieldSp> const charges_host = ddc::host_discrete_space<Species>().charges();
    host_t<DConstFieldSp> const kinetic_charges_host
            = charges_host[get_idx_range<Species>(allfdistribu)];

    auto const kinetic_charges_alloc
            = create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), kinetic_charges_host);
    DConstFieldSp kinetic_charges = get_const_field(kinetic_charges_alloc);
    m_quadrature(
            Kokkos::DefaultExecutionSpace(),
            rho_local,
            KOKKOS_LAMBDA(IdxV2DTor2D idx_v2dtor2d) {
                double sum = 0.0;
                for (IdxSp isp : kin_species_idx_range) {
                    sum += kinetic_charges(isp) * allfdistribu(isp, idx_v2dtor2d);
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
