// SPDX-License-Identifier: MIT

#include <ddc/ddc.hpp>

#include "charge_density_calculator.hpp"
#include "ddc_alias_inline_functions.hpp"
#include "ddc_helper.hpp"
#include "mpitools.hpp"
#include "species_info.hpp"

ChargeDensityCalculator::ChargeDensityCalculator(
        MPI_Comm comm,
        DConstFieldV2D quadrature_coeffs,
        DConstFieldSpTor2D density_equil,
        DConstFieldSpTor2D temperature_equil,
        DConstFieldSpTor2D Upar_equil,
        BstarTokamAxi Bstars_op)
    : m_comm(comm)
    , m_quadrature(quadrature_coeffs)
    , m_density_equil(density_equil)
    , m_temperature_equil(temperature_equil)
    , m_Upar_equil(Upar_equil)
    , m_Bstars_op(Bstars_op)
{
}

void ChargeDensityCalculator::operator()(
        DFieldTor2D charge_density,
        DConstFieldSpTor2DV2D const& allfdistribu_tor2Dsplit) const
{
    DConstFieldTor2D magnetic_field_proxy = m_Bstars_op.get_magnetic_field();
    DConstFieldSpTor2D const density_equil_proxy = get_const_field(m_density_equil);
    DConstFieldSpTor2D const temperature_equil_proxy = get_const_field(m_temperature_equil);
    DConstFieldSpTor2D const Upar_equil_proxy = get_const_field(m_Upar_equil);

    IdxRangeSp const idx_range_kinspec = get_idx_range<Species>(allfdistribu_tor2Dsplit);
    //[TODO] See if not possible to simplify the access to kinetic charge on GPU
    host_t<DConstFieldSp> const charges_host = ddc::host_discrete_space<Species>().charges();
    host_t<DConstFieldSp> const kinetic_charges_host
            = charges_host[get_idx_range<Species>(allfdistribu_tor2Dsplit)];

    auto const kinetic_charges_alloc
            = create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace(), kinetic_charges_host);
    DConstFieldSp kinetic_charges = get_const_field(kinetic_charges_alloc);

    // Fill with 0s the whole domain
    ddc::parallel_fill(charge_density, 0.0);

    // Compute the quadrature for data in the local tor2D sub-domain
    IdxRangeTor2D tor2dsplit_idx_range(get_idx_range(allfdistribu_tor2Dsplit));
    m_quadrature(
            Kokkos::DefaultExecutionSpace(),
            charge_density[tor2dsplit_idx_range],
            KOKKOS_LAMBDA(IdxTor2DV2D idx_tor2dv2d) {
                double sum = 0.0;
                for (IdxSp isp : idx_range_kinspec) {
                    IdxTor2DVpar idx_tor2dvpar(idx_tor2dv2d);
                    IdxSpTor2DVpar idx_sptor2dvpar(isp, idx_tor2dvpar);
                    // Computation of the Maxwellian equilibrium distribution functions
                    IdxSpTor2D idx_sptor2d(idx_sptor2dvpar);
                    IdxTor2D idx_tor2d(idx_sptor2dvpar);
                    IdxVpar idx_vpar(idx_sptor2dvpar);
                    IdxMu idx_mu(idx_tor2dv2d);
                    double const density_equil_s = density_equil_proxy(idx_sptor2d);
                    double const temperature_equil_s = temperature_equil_proxy(idx_sptor2d);
                    double const Upar_equil_s = Upar_equil_proxy(idx_sptor2d);
                    double const vpar = ddc::coordinate(idx_vpar);
                    double const mu = ddc::coordinate(idx_mu);
                    double const inv_2piT = 1. / (2. * M_PI * temperature_equil_s);
                    double const coeff_maxw = Kokkos::sqrt(inv_2piT) * inv_2piT;
                    double const energy = (0.5 * (vpar - Upar_equil_s) * (vpar - Upar_equil_s)
                                           + mu * magnetic_field_proxy(idx_tor2d))
                                          / temperature_equil_s;
                    double const fequil_s = coeff_maxw * density_equil_s * Kokkos::exp(-energy);

                    // Computation of sum_s int_{vpar} int_{mu} J_v q_s (f_s-f_{s,equil}) dvpar dmu
                    // [TODO] Add gyroaverage operator
                    double const twopi_Bstar_s
                            = 2. * M_PI
                              * BstarTokamAxi::compute_bstar(idx_sptor2dvpar, magnetic_field_proxy);
                    sum += kinetic_charges(isp) * twopi_Bstar_s
                           * (allfdistribu_tor2Dsplit(isp, idx_tor2dv2d) - fequil_s);
                }
                return sum;
            });

    Kokkos::DefaultExecutionSpace().fence("Fence local ChargeDensityCalculator");

    // Reduce to get the whole tor2D domain (not optimal, but cheap enough)
    MPI_Allreduce(
            MPI_IN_PLACE,
            charge_density.data_handle(),
            charge_density.size(),
            MPI_type_descriptor_t<double>,
            MPI_SUM,
            m_comm);
}
