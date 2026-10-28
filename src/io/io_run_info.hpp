// SPDX-License-Identifier: MIT

#pragma once

#include <iomanip>
#include <iostream>
#include <string>

#include "timers.hpp"

/**
 * @brief Get git branch and commit for a repository.
 *
 * @param repo_path Path to the git repository.
 * @param branch Output parameter for branch name.
 * @param commit Output parameter for commit hash.
 */
void get_git_info(const std::string& repo_path, std::string& branch, std::string& commit);

/**
 * @brief Extract the gysela_magnet_conf commit hash from processing/pyproject.toml.
 *
 * @return std::string The commit hash, or "Unknown" if not found.
 */
std::string get_gysela_magnet_conf_commit();

/**
 * @brief Get the gyselalibxx commit hash.
 *
 * @return std::string The commit hash, or "Unknown" if not found.
 */
std::string get_gyselalibxx_commit();

/**
 * @brief Get the hostname of the machine.
 *
 * @return std::string The hostname, or "Unknown" if not available.
 */
std::string get_hostname();

/**
 * @brief Get the current username.
 *
 * @return std::string The username, or "Unknown" if not available.
 */
std::string get_username();

/**
 * @brief Get the current timestamp as a string.
 *
 * @return std::string The timestamp, or "Unknown" if not available.
 */
std::string get_timestamp();

/**
 * @brief Get the absolute path to the repository root.
 *
 * @return std::string The repository root path, or "Unknown" if not found.
 */
std::string get_repo_root();

/**
 * @brief Get the compiler information.
 *
 * @return std::string The compiler version, or "Unknown" if not available.
 */
std::string get_compiler_info();

/**
 * @brief Get the processor information.
 *
 * @return std::string The processor info, or "Unknown" if not available.
 */
std::string get_processor_info();

/**
 * @brief Write version information to stdout and a file.
 *
 * @param rank The MPI rank of the current process.
 * @param nmpi The total number of MPI processes.
 * @param nmpi_subcomm The number of MPI processes in the 1st level of sub-decomposition.
 * @param output_file The name of the file to write to (default: "Gysela_info.out").
 */
void write_run_info(int rank, int nmpi, int nmpi_subcomm, const std::string& output_file = "Gysela_info.out");

/**
 * @brief Write all timer results for a run to the info file.
 *
 * @param rank The MPI rank of the current process.
 * @param run_number The current run number.
 * @param nbiter The number of iterations.
 * @param timers_init Initialisation timers.
 * @param timers_timestepper Timestepper timers.
 * @param timers_diagnostics Diagnostics timers.
 * @param output_file The name of the file to append to (default: "Gysela_info.out").
 */
void write_timers_to_file(
        int rank,
        int64_t run_number,
        int64_t nbiter,
        Timers const& timers_init,
        Timers const& timers_timestepper,
        Timers const& timers_diagnostics,
        std::string const& output_file = "Gysela_info.out");

/**
 * @brief Write results for a given timer in a stream.
 *
 * @param sout Out stream to write in.
 * @param section_name Name of the timer section.
 * @param timers Timers object.
 */
void print_timers(auto& sout, std::string const& section_name, Timers const& timers)
{
    // Get the total time for the section
    double total = timers.total();

    sout << "Time for " << section_name << " = " << total << " s" << std::endl;
    for (auto const& [name, time] : timers) {
        // Exclude TOTAL for the section
        if (name.compare("TOTAL") == 0)
            continue;
        // Only count first-level timers (not xxx/yyy)
        if (name.find("/") == std::string::npos) {
            sout << " - " << std::setw(25) << std::left << name << " = " << time << " s"
                 << std::endl;
            // Look for second-level timers (xxx/yyy) for the current timer
            for (auto const& [name_sub, time_sub] : timers) {
                if (name_sub.find(name + "/") == 0) {
                    size_t istart = name.length() + 1;
                    sout << "    | " << std::setw(25) << std::left << name_sub.substr(istart)
                         << " = " << time_sub << " s" << std::endl;
                }
            }
        }
    }
}
