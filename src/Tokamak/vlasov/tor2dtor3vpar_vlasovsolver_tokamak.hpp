// SPDX-License-Identifier: MIT
#pragma once

#include "ivlasovsolver_tokamak.hpp"
#include "mpi_layout_tokamak.hpp"
#include "mpitransposealltoall.hpp"
#include "operators_tokamak.hpp"

/**
 * @brief A class that solves a Vlasov equation using Strang's splitting
 * on an MPI distributed mesh.
 *
 * The Vlasov equation is split into five steps
 *   - dt/2 vpar advection
 *   - dt/2 phi advection
 *   - dt tor2d (tor1,tor2) advection
 *   - dt/2 phi advection
 *   - dt/2 vpar advection
 */
class Tor2DTor3VparVlasovSolver : public IVlasovSolverTokamak
{
    tokamak_operators::AdvecFieldVpar const& m_advectionfield_vpar;
    tokamak_operators::AdvectionVpar const& m_advection_vpar;
    MPITransposeAllToAll<Tor2DSplit, V2DSplit> const& m_transpose;
    tokamak_operators::AdvecFieldTor2D const& m_advectionfield_tor2d;
    tokamak_operators::AdvecFieldTor3 const& m_advectionfield_tor3;
    tokamak_operators::AdvectionTor2D const& m_advection_tor2d;
    tokamak_operators::AdvectionTor3 const& m_advection_tor3;
    IdxRangeTor1 m_idx_range_tor1adv;

public:
    /**
     * @brief Creates an instance of the split vlasov solver class.
     * @param[in] advectionfield_vpar Advection field operator in vpar direction.
     * @param[in] advection_vpar Advection operator in vpar direction.
     * @param[in] transpose A MPI transpose operator to move between layouts.
     * @param[in] advectionfield_tor2d Advection field operator in (tor1,tor2,tor3) direction.
     * @param[in] advection_tor2d Advection operator in (tor1,tor2) direction.
     * @param[in] advection_tor3 Advection operator in tor3 direction.
     */
    Tor2DTor3VparVlasovSolver(
            tokamak_operators::AdvecFieldVpar const& advectionfield_vpar,
            tokamak_operators::AdvectionVpar const& advection_vpar,
            MPITransposeAllToAll<Tor2DSplit, V2DSplit> const& transpose,
            tokamak_operators::AdvecFieldTor2D const& advectionfield_tor2d,
            tokamak_operators::AdvecFieldTor3 const& advectionfield_tor3,
            tokamak_operators::AdvectionTor2D const& advection_tor2d,
            tokamak_operators::AdvectionTor3 const& advection_tor3,
            IdxRangeTor1 idx_range_tor1adv);

    ~Tor2DTor3VparVlasovSolver() override = default;

    /**
     * @brief Solves a Vlasov equation on a timestep dt.
     *
     * @param[in, out] fdistribu_sptor3Dv2D_tor2Dsplit value of the distribution function distributed in tor3D direction.
     * @param[in, out] fdistribu_buffer_sptv2Dtor3D_v2Dsplit buffer used to temporary store the distribution function distributed in v2D direction.
     * @param[in] gradPhi_cov_tor2Dsplit The gradient of the electrostatic potential, distributed in space.
     * @param[in] grad_gyroPhi_cov_v2Dsplit The gradient of the electrostatic potential, distributed in velocity.
     * @param[in] dt The timestep.
     * @param[in, out] timers An object containing timers.
     *
     */
    void operator()(
            DFieldSpTor3DV2D const fdistribu_sptor3Dv2D_tor2Dsplit,
            DFieldSpV2DTor3D const fdistribu_buffer_spv2Dtor3D_v2Dsplit,
            DVectorConstFieldSpTor3DMu_cov const grad_gyroPhi_cov_tor2Dsplit,
            DVectorConstFieldSpMuTor3D_cov const grad_gyroPhi_cov_v2Dsplit,
            double dt,
            Timers& timers) const override;
};
