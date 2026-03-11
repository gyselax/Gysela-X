// SPDX-License-Identifier: MIT

#include "vpartor2dvpar_vlasovsolver.hpp"

using namespace vlasov_vpar2dvpar;

VparTor2DVparVlasovSolver::VparTor2DVparVlasovSolver(
        AdvecFieldVpar const& advectionfield_vpar,
        DConstField<IdxRangeSpTor2DMuAdvecVpar> const& advecfield_vpar_deriv_vpar_min,
        DConstField<IdxRangeSpTor2DMuAdvecVpar> const& advecfield_vpar_deriv_vpar_max,
        AdvectionVpar const& advection_vpar,
        MPITransposeAllToAll<Tor2DSplit, V2DSplit> const& transpose,
        AdvecFieldTor2D const& advectionfield_tor2d,
        AdvectionTor2D const& advection_tor2d)
    : m_advectionfield_vpar(advectionfield_vpar)
    , m_advecfield_vpar_deriv_vpar_min(advecfield_vpar_deriv_vpar_min)
    , m_advecfield_vpar_deriv_vpar_max(advecfield_vpar_deriv_vpar_min)
    , m_advection_vpar(advection_vpar)
    , m_transpose(transpose)
    , m_advectionfield_tor2d(advectionfield_tor2d)
    , m_advection_tor2d(advection_tor2d)
{
}
void VparTor2DVparVlasovSolver::operator()(
        DFieldSpTor2DV2D const fdistribu_sptor2Dv2D_tor2Dsplit,
        DFieldSpV2DTor2D const fdistribu_buffer_spv2Dtor2D_v2Dsplit,
        DConstFieldTor2D const electrostatic_potential,
        DVectorConstFieldTor2D_cov const gradPhi_cov,
        double const dt) const
{
    IdxRangeSpTor2DV2D idxrange_sptor2Dv2D_tor2Dsplit(
            get_idx_range(fdistribu_sptor2Dv2D_tor2Dsplit));
    DFieldMemSpTor2DV2D advecfield_vpar_alloc(idxrange_sptor2Dv2D_tor2Dsplit);
    DFieldSpTor2DV2D advecfield_vpar(get_field(advecfield_vpar_alloc));

    IdxRangeSpV2DTor2D idxrange_spv2Dtor2D_v2Dsplit(
            get_idx_range(fdistribu_buffer_spv2Dtor2D_v2Dsplit));
    DVectorFieldMemSpV2DTor2D<Rho, Theta> advecfield_tor2d_alloc(idxrange_spv2Dtor2D_v2Dsplit);
    DVectorFieldSpV2DTor2D<Rho, Theta> advecfield_tor2d(get_field(advecfield_tor2d_alloc));

    //------------------------------------------------------
    //  Advection in vpar direction on dt/0.5
    //------------------------------------------------------
    // --> Computation of the advection field for vpar advection
    m_advectionfield_vpar(advecfield_vpar, gradPhi_cov);
    //VG//ddc::print_type_info(std::cout << std::scientific, get_const_field(advecfield_vpar));
    //VG//IdxRangeTor2 idxrange_tor2_tmp(idxrange_sptor2Dv2D_tor2Dsplit);
    //VG//IdxRangeTor1 idxrange_tor1_tmp(idxrange_sptor2Dv2D_tor2Dsplit);
    //VG//DFieldMemTor1 field_tmp_tor1_alloc(idxrange_tor1_tmp);
    //VG//DFieldTor1 field_tmp_tor1(get_field(field_tmp_tor1_alloc));
    //VG//ddc::parallel_deepcopy(field_tmp_tor1,advecfield_vpar[IdxSp(0)][idxrange_tor2_tmp.front()][IdxVpar(0)][IdxMu(1)]);
    //VG//std::cout << std::scientific << "Advecfield_vpar theta end = " << get_const_field(field_tmp_tor1) << std::endl;
    //VG//ddc::parallel_deepcopy(field_tmp_tor1,advecfield_vpar[IdxSp(0)][IdxTor2(0)][IdxVpar(0)][IdxMu(1)]);
    //VG//std::cout << std::scientific << "Advecfield_vpar theta 0 = " << get_const_field(field_tmp_tor1) << std::endl;

    // --> Advection in vpar direction on dt/0.5
    m_advection_vpar(
            fdistribu_sptor2Dv2D_tor2Dsplit,
            advecfield_vpar,
            0.5 * dt,
            get_const_field(m_advecfield_vpar_deriv_vpar_min),
            get_const_field(m_advecfield_vpar_deriv_vpar_max));

    //---------------------------------------------------------------
    // Get the values of allfdistribu on the V2DDistributed layout
    //---------------------------------------------------------------
    m_transpose(
            Kokkos::DefaultExecutionSpace(),
            fdistribu_buffer_spv2Dtor2D_v2Dsplit,
            get_const_field(fdistribu_sptor2Dv2D_tor2Dsplit));

    //---------------------------------------------------------------
    // Advection in (r,theta) direction on dt
    //---------------------------------------------------------------
    //--> Computation of the advection field for (r,theta) advection
    m_advectionfield_tor2d(advecfield_tor2d, gradPhi_cov);

    // ---> Advection in (r,theta) direction on dt
    m_advection_tor2d(fdistribu_buffer_spv2Dtor2D_v2Dsplit, advecfield_tor2d, dt);

    //---------------------------------------------------------------
    // Get the values of allfdistribu on the Tor2DDistributed layout
    //---------------------------------------------------------------
    m_transpose(
            Kokkos::DefaultExecutionSpace(),
            fdistribu_sptor2Dv2D_tor2Dsplit,
            get_const_field(fdistribu_buffer_spv2Dtor2D_v2Dsplit));

    //---------------------------------------------------------------
    // Advection in vpar direction on dt/0.5
    //---------------------------------------------------------------
    m_advection_vpar(
            fdistribu_sptor2Dv2D_tor2Dsplit,
            advecfield_vpar,
            0.5 * dt,
            get_const_field(m_advecfield_vpar_deriv_vpar_min),
            get_const_field(m_advecfield_vpar_deriv_vpar_max));
}
