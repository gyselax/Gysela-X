// SPDX-License-Identifier: MIT

#pragma once

#include <string>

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
 * @param output_file The name of the file to write to (default: "Gysela_info.out").
 */
void write_run_info(int rank, int nmpi, const std::string& output_file = "Gysela_info.out");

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
        const std::unordered_map<std::string, double>& timers_init,
        const std::unordered_map<std::string, double>& timers_timestepper,
        const std::unordered_map<std::string, double>& timers_diagnostics,
        const std::string& output_file = "Gysela_info.out");
