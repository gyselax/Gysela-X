// SPDX-License-Identifier: MIT
/**
 * @file timers.cpp
 * Simple timer class allowing fencing / barriers in timed mode
 */

#pragma once


#include <mpi.h>

#include <unordered_map>

#include <ddc/ddc.hpp>

/**
 * @brief A class that provides the time and records timers.
 */
class Timers
{
private:
    /// A flag specifying if a GPU fence and an MPI barrier should be used.
    inline static bool m_always_sync = false;

    /// A map cotaining the timers.
    std::unordered_map<std::string, double> m_timers;

public:
    /**
     * Set the (static) flag m_use_timer_sync.
     */
    static void set_sync_mode(bool always_sync)
    {
        m_always_sync = always_sync;
    }

    /**
     * Get the (static) flag m_use_timer_sync.
     */
    static bool get_sync_mode()
    {
        return m_always_sync;
    }

    /**
     * Get the current time.
     */
    static double get_time()
    {
        return MPI_Wtime();
    }

    /**
     * Wait for GPU kernels and other MPI processes.
     */
    static void sync_point()
    {
        Kokkos::fence();
        MPI_Barrier(MPI_COMM_WORLD);
    }

    /**
     * Record the time for a given timer.
     *
     * @param[in] name Name of the timer.
     * @param[in, out] time Time the timer was started.
     * @param[in] reset Whether to reset start_time to the current time.
     */
    void log(std::string const& name, double& time, bool reset = true);

    /**
     * Return the "TOTAL" timer or compute it by summing all the timers.
     */
    double total() const;

    /**
     * Operator to access one of the timers.
     *
     * @param[in] name Name of the timer.
     */
    double& operator()(std::string const& name);

    auto begin() const
    {
        return m_timers.begin();
    }

    auto end() const
    {
        return m_timers.end();
    }
};
