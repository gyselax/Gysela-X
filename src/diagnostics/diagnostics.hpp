// SPDX-License-Identifier: MIT

#pragma once

#include <mpi.h>

#include <iostream>

#include <ddc/ddc.hpp>

#include "Bstar.hpp"
#include "fluid_moments.hpp"
#include "timers.hpp"

/**
 * @brief A class that computes and writes the diagnostics and checkpointing data.
 */
template <class BstarOp>
class Diagnostics
{
private:
    FluidMoments<BstarOp, IdxRangeSpTor2DV2D> m_fluid_moments;
    int64_t m_id_run;
    int64_t m_id_diag_fluid_moments;
    double m_dt_diag_fluid_moments;
    double m_next_diag_fluid_moments;
    int64_t m_id_checkpointing;
    double m_dt_checkpointing;
    double m_next_checkpointing;

public:
    /**
     * The constructor for the operator.
     *
     * @param[in] fluid_moments An operator which can compute fluid moments.
     * @param[in] id_run Number of the current run.
     * @param[in] time_start_run Time at the start of the run.
     * @param[in] id_diag_fluid_moments Staring index of the main diagnostics.
     * @param[in] dt_diag_fluid_moments Simulation time between calls to the main diagnostics.
     * @param[in] id_checkpointing Staring index of the checkpointing.
     * @param[in] dt_checkpointing Simulation time between calls to the checkpointing.
     */
    Diagnostics(
            FluidMoments<BstarOp, IdxRangeSpTor2DV2D> fluid_moments,
            int64_t const id_run,
            double const time_start_run,
            int64_t const id_diag_fluid_moments,
            double const dt_diag_fluid_moments,
            int64_t const id_checkpointing,
            double const dt_checkpointing)
        : m_fluid_moments(fluid_moments)
        , m_id_run(id_run)
        , m_id_diag_fluid_moments(id_diag_fluid_moments)
        , m_dt_diag_fluid_moments(dt_diag_fluid_moments)
        , m_id_checkpointing(id_checkpointing)
        , m_dt_checkpointing(dt_checkpointing)
    {
        // Time of the nearest diagnostics
        m_next_diag_fluid_moments
                = dt_diag_fluid_moments * std::round(time_start_run / dt_diag_fluid_moments);
        // If in the past, move forward by `dt_diag_fluid_moments` and increase id
        if (m_next_diag_fluid_moments < time_start_run - 1e-6 * dt_diag_fluid_moments) {
            m_next_diag_fluid_moments += dt_diag_fluid_moments;
            m_id_diag_fluid_moments++;
        }

        // Time of the nearest checkpointing
        m_next_checkpointing = dt_checkpointing * std::round(time_start_run / dt_checkpointing);
        // If in the past or current time, move forward by `dt_checkpointing`
        if (m_next_checkpointing < time_start_run + 1e-6 * dt_checkpointing)
            m_next_checkpointing += dt_checkpointing;
        // Increase id regardless to avoid erasing
        m_id_checkpointing++;
    }

    ~Diagnostics() = default;

    /**
     * Check periodicity and call the relevant diagnostics.
     *
     * @param[in] iter_run Number of the current iteration in the current run.
     * @param[in] iter_globsimu Number of the current iteration including all past restarts.
     * @param[in] time_globsimu Time of the current iteration including all past restarts.
     * @param[in] fdistribu_sptor2Dv2D_tor2Dsplit The distribution function of all species, distributed in space.
     * @param[in] electrostatic_potential The electrostatic potential.
     * @param[in] is_forced_checkpoint A flag used to force checkpointing after the last iteration of a run.
     * @param[in, out] timers An object containing timers.
     */
    template <class IdxRangeFdistribu>
    void operator()(
            int64_t const iter_run,
            int64_t const iter_globsimu,
            double const time_globsimu,
            ConstField<double, IdxRangeFdistribu> const fdistribu_sptor2Dv2D_tor2Dsplit,
            ConstField<double, IdxRangeTor2D> const electrostatic_potential,
            bool const force_save,
            Timers& timers)
    {
        // Write fluid moment diagnostics every `m_dt_diag_fluid_moments` iterations
        if (time_globsimu >= m_next_diag_fluid_moments - 1e-6 * m_dt_diag_fluid_moments) {
            diag_fluid_moments(
                    iter_globsimu,
                    time_globsimu,
                    fdistribu_sptor2Dv2D_tor2Dsplit,
                    electrostatic_potential,
                    timers);
            m_id_diag_fluid_moments += 1;
            m_next_diag_fluid_moments += m_dt_diag_fluid_moments;
        }

        // Write restart data every `m_dt_checkpointing`, unless it is a forced save
        if (time_globsimu >= m_next_checkpointing - 1e-6 * m_dt_checkpointing || force_save) {
            diag_checkpointing(
                    iter_globsimu,
                    time_globsimu,
                    fdistribu_sptor2Dv2D_tor2Dsplit,
                    timers);
            m_id_checkpointing += 1;
            m_next_checkpointing += m_dt_checkpointing;
        }
    }

private:
    /**
     * Diagnostics saving fluid moments and the electrostatic potential.
     *
     * @param[in] iter_run Number of the current iteration in the current run.
     * @param[in] iter_globsimu Number of the current iteration including all past restarts.
     * @param[in] time_globsimu Time of the current iteration including all past restarts.
     * @param[in] fdistribu_sptor2Dv2D_tor2Dsplit The distribution function of all species, distributed in space.
     * @param[in] electrostatic_potential The electrostatic potential.
     * @param[in, out] timers An object containing timers.
     */
    template <class IdxRangeFdistribu>
    void diag_fluid_moments(
            int64_t const iter_globsimu,
            double const time_globsimu,
            ConstField<double, IdxRangeFdistribu> const fdistribu_sptor2Dv2D_tor2Dsplit,
            ConstField<double, IdxRangeTor2D> const electrostatic_potential,
            Timers& timers)
    {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        auto wtime = Timers::get_time();

        IdxRangeSpTor2D idxrange_glob_sptor2d(
                IdxRangeSp(get_idx_range(fdistribu_sptor2Dv2D_tor2Dsplit)),
                get_idx_range(electrostatic_potential));

        DFieldMemSpTor2D density_sptor2D_alloc(
                "density_sptor2D (Diagnostics::operator())",
                idxrange_glob_sptor2d);
        DFieldMemSpTor2D temperature_sptor2D_alloc(
                "temperature_sptor2D (Diagnostics::operator())",
                idxrange_glob_sptor2d);
        DFieldMemSpTor2D
                Upar_sptor2D_alloc("Upar_sptor2D (Diagnostics::operator())", idxrange_glob_sptor2d);
        DFieldSpTor2D density_sptor2D(density_sptor2D_alloc);
        DFieldSpTor2D temperature_sptor2D(temperature_sptor2D_alloc);
        DFieldSpTor2D Upar_sptor2D(Upar_sptor2D_alloc);

        auto wtime_step = Timers::get_time();

        Kokkos::Profiling::pushRegion("(GX) ComputeDiagnostics");
        // --> Compute Fluid moments and transfer them to Host
        m_fluid_moments.compute_all_moments(
                MPI_COMM_WORLD,
                density_sptor2D,
                Upar_sptor2D,
                temperature_sptor2D,
                get_const_field(fdistribu_sptor2Dv2D_tor2Dsplit));
        timers.log("Moments/computation", wtime_step);

        // --> Transfer the fluid moments
        auto density_sptor2D_host_alloc = ddc::create_mirror_view_and_copy(density_sptor2D);
        auto temperature_sptor2D_host_alloc = ddc::create_mirror_view_and_copy(temperature_sptor2D);
        auto Upar_sptor2D_host_alloc = ddc::create_mirror_view_and_copy(Upar_sptor2D);
        DFieldSpTor2D_host density_sptor2D_host(density_sptor2D_host_alloc);
        DFieldSpTor2D_host temperature_sptor2D_host(temperature_sptor2D_host_alloc);
        DFieldSpTor2D_host Upar_sptor2D_host(Upar_sptor2D_host_alloc);

        // --> Transfer the electrostatic potential
        auto electrostatic_potential_host_alloc
                = ddc::create_mirror_view_and_copy(electrostatic_potential);
        DConstFieldTor2D_host electrostatic_potential_host(electrostatic_potential_host_alloc);

        timers.log("Moments/GPU-CPU transfers", wtime_step);
        Kokkos::Profiling::popRegion();

        Kokkos::Profiling::pushRegion("(GX) WriteDiagnostics");

        if (rank == 0) {
            std::cout << " ---> Save diagnostic " << m_id_diag_fluid_moments << " at iteration "
                      << iter_globsimu << " for time " << time_globsimu << std::endl;
            std::cout << " -----> Not distributed quantities " << std::endl;
            ddc::PdiEvent("write_notdistrib_changed_quantities")
                    .with("id_diag", m_id_diag_fluid_moments)
                    .with("time_diag", time_globsimu)
                    .with("density", density_sptor2D_host)
                    .with("temperature", temperature_sptor2D_host)
                    .with("Upar", Upar_sptor2D_host)
                    .with("electrostatic_potential", electrostatic_potential_host);
        }

        timers.log("Moments/file writing", wtime_step);
        Kokkos::Profiling::popRegion();

        timers.log("Moments", wtime);
    }

    /**
     * Diagnostics saving checkpointing data.
     *
     * @param[in] iter_globsimu Number of the current iteration including all past restarts.
     * @param[in] time_globsimu Time of the current iteration including all past restarts.
     * @param[in] fdistribu_sptor2Dv2D_tor2Dsplit The distribution function of all species, distributed in space.
     * @param[in, out] timers An object containing timers.
     */
    template <class IdxRangeFdistribu>
    void diag_checkpointing(
            int64_t const iter_globsimu,
            double const time_globsimu,
            ConstField<double, IdxRangeFdistribu> const fdistribu_sptor2Dv2D_tor2Dsplit,
            Timers& timers)
    {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        auto wtime = Timers::get_time();
        auto wtime_step = Timers::get_time();

        // --> Transfer the distribution function
        Kokkos::Profiling::pushRegion("(GX) ComputeCheckpointing");
        auto fdistribu_sptor2Dv2D_tor2Dsplit_host_alloc
                = ddc::create_mirror_view_and_copy(fdistribu_sptor2Dv2D_tor2Dsplit);
        DConstFieldSpTor2DV2D_host fdistribu_sptor2Dv2D_tor2Dsplit_host(
                fdistribu_sptor2Dv2D_tor2Dsplit_host_alloc);

        timers.log("Checkpointing/GPU-CPU transfers", wtime_step);
        Kokkos::Profiling::popRegion();

        if (rank == 0) {
            std::cout << " ---> Save distribution function at iteration " << iter_globsimu
                      << " for time " << time_globsimu << std::endl;
        }

        Kokkos::Profiling::pushRegion("(GX) WriteCheckpointing");

        // ID of the last diagnostics
        int64_t const id_diag_last_fluid_moments = m_id_diag_fluid_moments - 1;
        ddc::PdiEvent("write_changed_quantities")
                .with("id_fdistribu", m_id_checkpointing)
                .with("iter_glob", iter_globsimu)
                .with("time_fdistribu", time_globsimu)
                .with("id_diag", id_diag_last_fluid_moments)
                .with("id_run", m_id_run)
                .with("fdistribu", fdistribu_sptor2Dv2D_tor2Dsplit_host);

        timers.log("Checkpointing/file writing", wtime_step);
        Kokkos::Profiling::popRegion();

        timers.log("Checkpointing", wtime);
    }
};
