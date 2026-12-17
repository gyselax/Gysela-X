// SPDX-License-Identifier: MIT

#pragma once

#include <mpi.h>

#include <filesystem>
#include <iostream>

#include <ddc/ddc.hpp>
#include <ddc/pdi.hpp>

#include "deriv_details.hpp"
#include "fluid_moments.hpp"
#include "fluxes.hpp"
#include "geometry_velocity.hpp"
#include "species_info.hpp"
#include "timers.hpp"

/**
 * @brief A class that computes and writes the diagnostics and checkpointing data.
 */
template <class BstarOp, class AdvectionFieldSpatialOp, class IdxRangeFdistribu>
class Diagnostics
{
    using IdxRangeSpSpatial = ddc::remove_dims_of_t<IdxRangeFdistribu, GridVpar, GridMu>;
    using IdxRangeSpatial = ddc::remove_dims_of_t<IdxRangeSpSpatial, Species>;
    using IdxRangeFlux = ddc::remove_dims_of_t<IdxRangeFdistribu, GridVpar, GridMu>;
    using DConstFieldFDistribu_host = host_t<DConstField<IdxRangeFdistribu>>;
    using DFieldMemSpSpatial = DFieldMem<IdxRangeSpSpatial>;
    using DFieldSpSpatial = typename DFieldMemSpSpatial::span_type;
    using DFieldSpSpatial_host = host_t<DFieldSpSpatial>;
    using DConstFieldSpatial_host = host_t<DConstField<IdxRangeSpatial>>;
    using DVectorFieldFluxMem = DVectorFieldMem<IdxRangeFlux, Tor3DBasis>;
    using DVectorFieldFlux = typename DVectorFieldFluxMem::span_type;
    using DVectorFieldFlux_host = host_t<DVectorFieldFlux>;

private:
    using IdxRangeGradGryoPhi = ddc::remove_dims_of_t<IdxRangeFdistribu, GridVpar>;
    using DVectorConstFieldGradGryoPhi = DVectorConstField<IdxRangeGradGryoPhi, Tor3DBasis_cov>;

    FluidMoments<BstarOp, IdxRangeFdistribu> m_fluid_moments;
    Fluxes<BstarOp, AdvectionFieldSpatialOp, IdxRangeFdistribu> m_fluxes;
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
     * @param[in] fluxes An operator which can compute fluxes.
     * @param[in] id_run Number of the current run.
     * @param[in] time_start_run Time at the start of the run.
     * @param[in] id_diag_fluid_moments Staring index of the main diagnostics.
     * @param[in] dt_diag_fluid_moments Simulation time between calls to the main diagnostics.
     * @param[in] id_checkpointing Staring index of the checkpointing.
     * @param[in] dt_checkpointing Simulation time between calls to the checkpointing.
     */
    Diagnostics(
            FluidMoments<BstarOp, IdxRangeFdistribu> fluid_moments,
            Fluxes<BstarOp, AdvectionFieldSpatialOp, IdxRangeFdistribu> fluxes,
            int64_t const id_run,
            double const time_start_run,
            int64_t const id_diag_fluid_moments,
            double const dt_diag_fluid_moments,
            int64_t const id_checkpointing,
            double const dt_checkpointing)
        : m_fluid_moments(fluid_moments)
        , m_fluxes(fluxes)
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

        // Create the output directories
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank == 0) {
            std::filesystem::create_directories("diagnostics");
            std::filesystem::create_directories("fdistribu");
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }

    ~Diagnostics() = default;

    /**
     * Check periodicity and call the relevant diagnostics.
     *
     * @param[in] iter_run Number of the current iteration in the current run.
     * @param[in] iter_globsimu Number of the current iteration including all past restarts.
     * @param[in] time_globsimu Time of the current iteration including all past restarts.
     * @param[in] fdistribu The distribution function of all species, distributed in space.
     * @param[in] electrostatic_potential The electrostatic potential.
     * @param[in] grad_gyroPhi_cov Covariant gradient of the gyroaverage of Phi.
     * @param[in] is_forced_checkpoint A flag used to force checkpointing after the last iteration of a run.
     * @param[in, out] timers An object containing timers.
     */
    void operator()(
            int64_t const iter_run,
            int64_t const iter_globsimu,
            double const time_globsimu,
            ConstField<double, IdxRangeFdistribu> const fdistribu,
            ConstField<double, IdxRangeSpatial> const electrostatic_potential,
            DVectorConstFieldGradGryoPhi const& grad_gyroPhi_cov,
            bool const force_save,
            Timers& timers)
    {
        // Write fluid moment diagnostics every `m_dt_diag_fluid_moments` iterations
        if (time_globsimu >= m_next_diag_fluid_moments - 1e-6 * m_dt_diag_fluid_moments) {
            diag_fluid_moments(
                    iter_globsimu,
                    time_globsimu,
                    fdistribu,
                    electrostatic_potential,
                    grad_gyroPhi_cov,
                    timers);
            m_id_diag_fluid_moments += 1;
            m_next_diag_fluid_moments += m_dt_diag_fluid_moments;
        }

        // Write restart data every `m_dt_checkpointing`, unless it is a forced save
        if (time_globsimu >= m_next_checkpointing - 1e-6 * m_dt_checkpointing || force_save) {
            diag_checkpointing(iter_globsimu, time_globsimu, fdistribu, timers);
            m_id_checkpointing += 1;
            m_next_checkpointing += m_dt_checkpointing;
        }
    }

private:
    /**
     * Diagnostics saving fluid moments and the electrostatic potential.
     *
     * @param[in] iter_globsimu Number of the current iteration including all past restarts.
     * @param[in] time_globsimu Time of the current iteration including all past restarts.
     * @param[in] fdistribu The distribution function of all species, distributed in space.
     * @param[in] electrostatic_potential The electrostatic potential.
     * @param[in] grad_gyroPhi_cov Covariant gradient of the gyroaverage of Phi.
     * @param[in, out] timers An object containing timers.
     */
    void diag_fluid_moments(
            int64_t const iter_globsimu,
            double const time_globsimu,
            ConstField<double, IdxRangeFdistribu> const fdistribu,
            ConstField<double, IdxRangeSpatial> const electrostatic_potential,
            DVectorConstFieldGradGryoPhi const& grad_gyroPhi_cov,
            Timers& timers)
    {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        auto wtime = Timers::get_time();

        IdxRangeSpSpatial idxrange_glob_sp_spatial(
                IdxRangeSp(get_idx_range(fdistribu)),
                get_idx_range(electrostatic_potential));

        DFieldMemSpSpatial
                density_GC_alloc("density_GC (Diagnostics::operator())", idxrange_glob_sp_spatial);
        DFieldMemSpSpatial parallel_momentum_GC_alloc(
                "parallel_momentum_GC (Diagnostics::operator())",
                idxrange_glob_sp_spatial);
        DFieldMemSpSpatial parallel_pressure_GC_alloc(
                "parallel_pressure_GC (Diagnostics::operator())",
                idxrange_glob_sp_spatial);
        DFieldMemSpSpatial perpendicular_pressure_GC_alloc(
                "perpendicular_pressure_GC (Diagnostics::operator())",
                idxrange_glob_sp_spatial);
        DFieldSpSpatial density_GC(density_GC_alloc);
        DFieldSpSpatial parallel_momentum_GC(parallel_momentum_GC_alloc);
        DFieldSpSpatial parallel_pressure_GC(parallel_pressure_GC_alloc);
        DFieldSpSpatial perpendicular_pressure_GC(perpendicular_pressure_GC_alloc);

        auto wtime_step = Timers::get_time();

        Kokkos::Profiling::pushRegion("(GX) ComputeDiagnostics");
        // --> Compute Fluid moments and transfer them to Host
        m_fluid_moments.compute_density_parallelmomentum_pressures(
                MPI_COMM_WORLD,
                density_GC,
                parallel_momentum_GC,
                parallel_pressure_GC,
                perpendicular_pressure_GC,
                get_const_field(fdistribu));

        // --> Compute Fluxes and transfer them to Host
        DFieldMemSpSpatial particle_flux_GC_alloc(
                "particle_flux_GC (Diagnostics::diag_fluid_moments)",
                idxrange_glob_sp_spatial);
        DFieldMemSpSpatial parallel_momentum_flux_GC_alloc(
                "parallel_momentum_flux_GC (Diagnostics::diag_fluid_moments)",
                idxrange_glob_sp_spatial);
        DFieldMemSpSpatial kinetic_energy_flux_GC_alloc(
                "kinetic_energy_flux_GC (Diagnostics::diag_fluid_moments)",
                idxrange_glob_sp_spatial);
        DFieldSpSpatial particle_flux_GC(particle_flux_GC_alloc);
        DFieldSpSpatial parallel_momentum_flux_GC(parallel_momentum_flux_GC_alloc);
        DFieldSpSpatial kinetic_energy_flux_GC(kinetic_energy_flux_GC_alloc);

        m_fluxes.compute_all_fluxes_GC_gradtor1(
                particle_flux_GC,
                parallel_momentum_flux_GC,
                kinetic_energy_flux_GC,
                MPI_COMM_WORLD,
                get_const_field(fdistribu),
                grad_gyroPhi_cov);

        timers.log("Diagnostics/computation", wtime_step);

        // --> Transfer the fluid moments
        wtime_step = Timers::get_time();
        auto density_GC_host_alloc = ddc::create_mirror_view_and_copy(density_GC);
        auto parallel_momentum_GC_host_alloc
                = ddc::create_mirror_view_and_copy(parallel_momentum_GC);
        auto parallel_pressure_GC_host_alloc
                = ddc::create_mirror_view_and_copy(parallel_pressure_GC);
        auto perpendicular_pressure_GC_host_alloc
                = ddc::create_mirror_view_and_copy(perpendicular_pressure_GC);
        DFieldSpSpatial_host density_GC_host(density_GC_host_alloc);
        DFieldSpSpatial_host parallel_momentum_GC_host(parallel_momentum_GC_host_alloc);
        DFieldSpSpatial_host parallel_pressure_GC_host(parallel_pressure_GC_host_alloc);
        DFieldSpSpatial_host perpendicular_pressure_GC_host(perpendicular_pressure_GC_host_alloc);

        // --> Transfer the fluxes
        auto particle_flux_GC_host_alloc = ddc::create_mirror_view_and_copy(particle_flux_GC);
        auto parallel_momentum_flux_GC_host_alloc
                = ddc::create_mirror_view_and_copy(parallel_momentum_flux_GC);
        auto kinetic_energy_flux_GC_host_alloc
                = ddc::create_mirror_view_and_copy(kinetic_energy_flux_GC);
        DFieldSpSpatial_host particle_flux_GC_host(particle_flux_GC_host_alloc);
        DFieldSpSpatial_host parallel_momentum_flux_GC_host(parallel_momentum_flux_GC_host_alloc);
        DFieldSpSpatial_host kinetic_energy_flux_GC_host(kinetic_energy_flux_GC_host_alloc);

        // --> Transfer the electrostatic potential
        auto electrostatic_potential_host_alloc
                = ddc::create_mirror_view_and_copy(electrostatic_potential);
        DConstFieldSpatial_host electrostatic_potential_host(electrostatic_potential_host_alloc);

        timers.log("Diagnostics/GPU-CPU transfers", wtime_step);

        Kokkos::Profiling::popRegion();

        Kokkos::Profiling::pushRegion("(GX) WriteDiagnostics");

        if (rank == 0) {
            std::cout << " ---> Save diagnostic " << m_id_diag_fluid_moments << " at iteration "
                      << iter_globsimu << " for time " << time_globsimu << std::endl;
            std::cout << " -----> Not distributed quantities " << std::endl;
            ddc::PdiEvent("write_notdistrib_changed_quantities")
                    .with("id_diag", m_id_diag_fluid_moments)
                    .with("time_diag", time_globsimu)
                    .with("density_GC", density_GC_host)
                    .with("parallel_momentum_GC", parallel_momentum_GC_host)
                    .with("parallel_pressure_GC", parallel_pressure_GC_host)
                    .with("perpendicular_pressure_GC", perpendicular_pressure_GC_host)
                    .with("particle_flux_GC_gradtor1", particle_flux_GC_host)
                    .with("parallel_momentum_flux_GC_gradtor1", parallel_momentum_flux_GC_host)
                    .with("kinetic_energy_flux_GC_gradtor1", kinetic_energy_flux_GC_host)
                    .with("electrostatic_potential", electrostatic_potential_host);
        }

        timers.log("Diagnostics/file writing", wtime_step);

        Kokkos::Profiling::popRegion();

        timers.log("Diagnostics", wtime);
    }

    /**
     * Diagnostics saving checkpointing data.
     *
     * @param[in] iter_globsimu Number of the current iteration including all past restarts.
     * @param[in] time_globsimu Time of the current iteration including all past restarts.
     * @param[in] fdistribu The distribution function of all species, distributed in space.
     * @param[in, out] timers An object containing timers.
     */
    void diag_checkpointing(
            int64_t const iter_globsimu,
            double const time_globsimu,
            ConstField<double, IdxRangeFdistribu> const fdistribu,
            Timers& timers)
    {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        auto wtime = Timers::get_time();
        auto wtime_step = Timers::get_time();

        // --> Transfer the distribution function
        Kokkos::Profiling::pushRegion("(GX) ComputeCheckpointing");
        auto fdistribu_host_alloc = ddc::create_mirror_view_and_copy(fdistribu);
        DConstFieldFDistribu_host fdistribu_host(fdistribu_host_alloc);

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
                .with("fdistribu", fdistribu_host);

        timers.log("Checkpointing/file writing", wtime_step);
        Kokkos::Profiling::popRegion();

        timers.log("Checkpointing", wtime);
    }
};
