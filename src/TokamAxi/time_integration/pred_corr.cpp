// SPDX-License-Identifier: MIT
#include <ddc/pdi.hpp>

#include <pdi.h>

#include "pred_corr.hpp"

using std::cerr;
using std::cout;
using std::endl;
using std::chrono::steady_clock;

PredCorr::PredCorr(
        std::unique_ptr<CollisionOperatorType> const& collision_operator,
        IVlasovSolver const& vlasov_solver,
        IQNSolver const& qn_solver,
        MPITransposeAllToAll<Tor2DSplit, V2DSplit> const& transpose,
        Diagnostics& diagnostics,
        double deltat,
        int32_t nbstep_collisions,
        int32_t max_iter_pred_corr)
    : m_max_iter_pred_corr(max_iter_pred_corr)
    , m_nbstep_collisions(nbstep_collisions)
    , m_deltat(deltat)
    , m_collision_operator(collision_operator)
    , m_vlasov_solver(vlasov_solver)
    , m_qn_solver(qn_solver)
    , m_transpose(transpose)
    , m_diagnostics(diagnostics)
{
    assert((collision_operator == nullptr) || (m_nbstep_collisions != -1));
}

void PredCorr::operator()(
        DFieldSpTor2DV2D fdistribu_tn_sptor2Dv2D_tor2Dsplit,
        DFieldSpTor2DV2D fdistribu_tnp1_sptor2Dv2D_tor2Dsplit,
        DFieldSpV2DTor2D fdistribu_buffer_spv2Dtor2D_v2Dsplit,
        DFieldTor2D electrostatic_potential,
        int64_t& iter_globsimu,
        double& time_globsimu,
        int32_t const nbiter,
        std::unordered_map<std::string, double>& timers_timestepper,
        std::unordered_map<std::string, double>& timers_diagnostics)
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    IdxRangeSpTor2DV2D idx_range_sptor2Dv2D_tor2Dsplit(
            get_idx_range(fdistribu_tn_sptor2Dv2D_tor2Dsplit));
    IdxRangeSpV2DTor2D idxrange_spv2Dtor2D_v2Dsplit(
            get_idx_range(fdistribu_buffer_spv2Dtor2D_v2Dsplit));
    IdxRangeTor2D idxrange_tor2D(idxrange_spv2Dtor2D_v2Dsplit);
    IdxRangeSpTor2D idxrange_glob_sptor2d(idxrange_spv2Dtor2D_v2Dsplit);

    //---------------------------------------------------------------------
    //-- Allocate data
    //---------------------------------------------------------------------
    DVectorFieldMem<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradPhi_cov_alloc(
            idxrange_tor2D);
    DVectorField<IdxRangeTor2D, VectorIndexSet<Rho_cov, Theta_cov, Phi_cov>> gradPhi_cov
            = get_field(gradPhi_cov_alloc);

    //---------------------------------------------------------------------
    //-- Step 0 : Compute electrostatic potential and its derivatives
    //---------------------------------------------------------------------

    //--> Poisson solver
    steady_clock::time_point start_timer = steady_clock::now();
    m_qn_solver(
            electrostatic_potential,
            gradPhi_cov,
            get_const_field(fdistribu_tn_sptor2Dv2D_tor2Dsplit),
            timers_timestepper);
    timers_timestepper["QN equation"]
            += std::chrono::duration<double>(steady_clock::now() - start_timer).count();

    //--> Diagnostics which do not write restart data
    m_diagnostics(
            0,
            iter_globsimu,
            time_globsimu,
            get_const_field(fdistribu_tnp1_sptor2Dv2D_tor2Dsplit),
            get_const_field(electrostatic_potential),
            false,
            timers_diagnostics);

    for (int32_t iter_run = 1; iter_run < nbiter + 1; ++iter_run) {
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
            start_timer = steady_clock::now();
            ddc::parallel_deepcopy(
                    fdistribu_tnp1_sptor2Dv2D_tor2Dsplit,
                    fdistribu_tn_sptor2Dv2D_tor2Dsplit);
            timers_timestepper["Copy of f"]
                    += std::chrono::duration<double>(steady_clock::now() - start_timer).count();

            // --> Collision operator on nbstep_collision * dt
            if (m_nbstep_collisions != -1) {
                if (is_final_substep && iter_run % m_nbstep_collisions == 0) {
                    if (rank == 0) {
                        std::cout << iter_run << "- Collision operator" << std::endl;
                    }
                    start_timer = steady_clock::now();
                    (*m_collision_operator)(
                            fdistribu_tnp1_sptor2Dv2D_tor2Dsplit,
                            m_nbstep_collisions * m_deltat);
                    timers_timestepper["Collisions"]
                            += std::chrono::duration<double>(steady_clock::now() - start_timer)
                                       .count();
                }
            }

            // --> Solve Vlasov
            start_timer = steady_clock::now();
            m_vlasov_solver(
                    fdistribu_tnp1_sptor2Dv2D_tor2Dsplit,
                    fdistribu_buffer_spv2Dtor2D_v2Dsplit,
                    get_const_field(electrostatic_potential),
                    get_const_field(gradPhi_cov),
                    effectivedt,
                    timers_timestepper);
            timers_timestepper["Vlasov equation"]
                    += std::chrono::duration<double>(steady_clock::now() - start_timer).count();

            //--> Poisson solver
            start_timer = steady_clock::now();
            m_qn_solver(
                    electrostatic_potential,
                    gradPhi_cov,
                    get_const_field(fdistribu_tnp1_sptor2Dv2D_tor2Dsplit),
                    timers_timestepper);
            timers_timestepper["QN equation"]
                    += std::chrono::duration<double>(steady_clock::now() - start_timer).count();
        }

        //--> Copy f(tn) into f(tn+1)
        start_timer = steady_clock::now();
        ddc::parallel_deepcopy(
                fdistribu_tn_sptor2Dv2D_tor2Dsplit,
                fdistribu_tnp1_sptor2Dv2D_tor2Dsplit);
        timers_timestepper["Copy of f"]
                += std::chrono::duration<double>(steady_clock::now() - start_timer).count();

        //----------------------------------------------
        // Save in I/O file
        //----------------------------------------------

        //--> Diagnostics (forcing restart data if `iter_run == nbiter`)
        m_diagnostics(
                iter_run,
                iter_globsimu,
                time_globsimu,
                get_const_field(fdistribu_tnp1_sptor2Dv2D_tor2Dsplit),
                get_const_field(electrostatic_potential),
                (iter_run == nbiter),
                timers_diagnostics);
    }
}
