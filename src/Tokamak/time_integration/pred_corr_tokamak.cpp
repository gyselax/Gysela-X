// SPDX-License-Identifier: MIT
#include <ddc/pdi.hpp>

#include <pdi.h>

#include "pred_corr_tokamak.hpp"
#include "timers.hpp"

using std::cout;
using std::endl;

PredCorrTokamak::PredCorrTokamak(
        std::unique_ptr<CollisionOperatorType> const& collision_operator,
        IVlasovSolverTokamak const& vlasov_solver,
        IQNSolverTokamak const& qn_solver,
        Diagnostics<BstarOp, AdvecFieldSpatialOp, IdxRangeSpTor3DV2D>& diagnostics,
        double deltat,
        int64_t nbstep_collisions,
        int64_t max_iter_pred_corr)
    : m_max_iter_pred_corr(max_iter_pred_corr)
    , m_nbstep_collisions(nbstep_collisions)
    , m_deltat(deltat)
    , m_collision_operator(collision_operator)
    , m_vlasov_solver(vlasov_solver)
    , m_qn_solver(qn_solver)
    , m_diagnostics(diagnostics)
{
    assert((collision_operator == nullptr) || (m_nbstep_collisions != -1));
}

void PredCorrTokamak::operator()(
        DFieldSpTor3DV2D fdistribu_tn_sptor3Dv2D_tor2Dsplit,
        DFieldSpTor3DV2D fdistribu_tnp1_sptor3Dv2D_tor2Dsplit,
        DFieldSpV2DTor3D fdistribu_buffer_spv2Dtor3D_v2Dsplit,
        DFieldTor3D electrostatic_potential,
        int64_t& iter_globsimu,
        double& time_globsimu,
        int64_t const nbiter,
        Timers& timers_timestepper,
        Timers& timers_diagnostics)
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    IdxRangeSpV2DTor3D idxrange_spv2Dtor3D_v2Dsplit(
            get_idx_range(fdistribu_buffer_spv2Dtor3D_v2Dsplit));
    IdxRangeTor2D idxrange_tor2D(idxrange_spv2Dtor3D_v2Dsplit);
    IdxRangeSpTor2D idxrange_glob_sptor2d(idxrange_spv2Dtor3D_v2Dsplit);

    //---------------------------------------------------------------------
    //-- Allocate data
    //---------------------------------------------------------------------
    // Electric potential distributed in space
    IdxRangeSpTor3DMu idxrange_sptor3dmu_tor2Dsplit(
            get_idx_range(fdistribu_tn_sptor3Dv2D_tor2Dsplit));
    DVectorFieldMem<IdxRangeSpTor3DMu, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
            gradPhi_cov_tor2Dsplit_alloc("gradPhi_cov_tor2Dsplit", idxrange_sptor3dmu_tor2Dsplit);
    DVectorField<IdxRangeSpTor3DMu, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
            gradPhi_cov_tor2Dsplit = get_field(gradPhi_cov_tor2Dsplit_alloc);
    // Electric potential distributed in velocity
    IdxRangeSpMuTor3D idxrange_spmutor3d_v2Dsplit(
            get_idx_range(fdistribu_buffer_spv2Dtor3D_v2Dsplit));
    DVectorFieldMem<IdxRangeSpMuTor3D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
            gradPhi_cov_v2Dsplit_alloc("gradPhi_cov_v2Dsplit", idxrange_spmutor3d_v2Dsplit);
    DVectorField<IdxRangeSpMuTor3D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>>
            gradPhi_cov_v2Dsplit = get_field(gradPhi_cov_v2Dsplit_alloc);

    //---------------------------------------------------------------------
    //-- Step 0 : Compute electrostatic potential and its derivatives
    //---------------------------------------------------------------------

    //--> Poisson solver
    auto wtime = Timers::get_time();
    m_qn_solver(
            electrostatic_potential,
            gradPhi_cov_tor2Dsplit,
            gradPhi_cov_v2Dsplit,
            get_const_field(fdistribu_tn_sptor3Dv2D_tor2Dsplit),
            timers_timestepper);
    timers_timestepper.log("QN equation", wtime);

    //--> Diagnostics which do not write restart data
    m_diagnostics(
            0,
            iter_globsimu,
            time_globsimu,
            get_const_field(fdistribu_tn_sptor3Dv2D_tor2Dsplit),
            get_const_field(electrostatic_potential),
            get_const_field(gradPhi_cov_tor2Dsplit),
            false,
            timers_diagnostics);

    for (int64_t iter_run = 1; iter_run < nbiter + 1; ++iter_run) {
        time_globsimu = time_globsimu + m_deltat;
        iter_globsimu = iter_globsimu + 1;

        if (rank == 0) {
            cout << "iter_run = " << iter_run << " / " << nbiter
                 << " ; iter_simu = " << iter_globsimu << "; time_simu = " << time_globsimu << endl;
        }

        // --> Predictor-corrector iteration
        for (int iter_predcorr = m_max_iter_pred_corr; iter_predcorr >= 1; --iter_predcorr) {
            int is_final_substep = (iter_predcorr == 1);
            double const predratio = 1. / pow(2., (iter_predcorr - 1));
            double const effectivedt = predratio * m_deltat;

            //--> Copy f(tn) into f(tn+1)
            ddc::parallel_deepcopy(
                    fdistribu_tnp1_sptor3Dv2D_tor2Dsplit,
                    fdistribu_tn_sptor3Dv2D_tor2Dsplit);
            timers_timestepper.log("Copy of f", wtime);

            // --> Collision operator on nbstep_collision * dt
            if (m_nbstep_collisions != -1) {
                if (is_final_substep && iter_run % m_nbstep_collisions == 0) {
                    if (rank == 0) {
                        std::cout << iter_run << "- Collision operator" << std::endl;
                    }
                    (*m_collision_operator)(
                            fdistribu_tnp1_sptor3Dv2D_tor2Dsplit,
                            m_nbstep_collisions * m_deltat);
                    timers_timestepper.log("Collisions", wtime);
                }
            }

            // --> Solve Vlasov
            m_vlasov_solver(
                    fdistribu_tnp1_sptor3Dv2D_tor2Dsplit,
                    fdistribu_buffer_spv2Dtor3D_v2Dsplit,
                    get_const_field(gradPhi_cov_tor2Dsplit),
                    get_const_field(gradPhi_cov_v2Dsplit),
                    effectivedt,
                    timers_timestepper);
            timers_timestepper.log("Vlasov equation", wtime);

            //--> Poisson solver
            m_qn_solver(
                    electrostatic_potential,
                    gradPhi_cov_tor2Dsplit,
                    gradPhi_cov_v2Dsplit,
                    get_const_field(fdistribu_tnp1_sptor3Dv2D_tor2Dsplit),
                    timers_timestepper);
            timers_timestepper.log("QN equation", wtime);
        }

        //--> Copy f(tn) into f(tn+1)
        ddc::parallel_deepcopy(
                fdistribu_tn_sptor3Dv2D_tor2Dsplit,
                fdistribu_tnp1_sptor3Dv2D_tor2Dsplit);
        timers_timestepper.log("Copy of f", wtime);

        //----------------------------------------------
        // Save in I/O file
        //----------------------------------------------

        //--> Diagnostics (forcing restart data if `iter_run == nbiter`)
        m_diagnostics(
                iter_run,
                iter_globsimu,
                time_globsimu,
                get_const_field(fdistribu_tn_sptor3Dv2D_tor2Dsplit),
                get_const_field(electrostatic_potential),
                get_const_field(gradPhi_cov_tor2Dsplit),
                (iter_run == nbiter),
                timers_diagnostics);

        //--> In situ diagnostics: deisa_ready is set by the pycall once the analytics
        //    are done with the last f send
        int deisa_ready = 0;
        ddc::PdiEvent("deisa_poll").with("deisa_ready", deisa_ready);
        if (deisa_ready) {
            auto fdistribu_host_alloc
                    = ddc::create_mirror_view_and_copy(fdistribu_tn_sptor3Dv2D_tor2Dsplit);
            //--> In situ diagnostics: send fdistribu and the corresponding iteration int
            ddc::PdiEvent("deisa_send")
                    .with("iter_glob", iter_globsimu)
                    .with("fdistribu", get_const_field(fdistribu_host_alloc));
        }
    }
    ddc::PdiEvent("deisa_close").with("iter_glob", iter_globsimu);
}
