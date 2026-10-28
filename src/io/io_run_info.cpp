// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

#include <libgen.h>
#include <limits.h>
#include <unistd.h>

#include "io_run_info.hpp"
#include "version.hpp"

namespace {
std::string cached_repo_root;
bool repo_root_cached = false;

std::string get_repo_root_from_executable()
{
    // Get executable path
    char exe_path[PATH_MAX];
    ssize_t len = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
    if (len == -1) {
        return "Unknown";
    }
    exe_path[len] = '\0';

    // Get directory of executable
    char* exe_dir_cstr = dirname(exe_path);
    std::string test_dir = exe_dir_cstr;

    // Search upward for .git directory (up to 10 levels)
    for (int i = 0; i < 10; ++i) {
        std::string git_dir = test_dir + "/.git";
        if (access(git_dir.c_str(), F_OK) == 0) {
            // Found .git directory - this is the repository root
            char normalised_path[PATH_MAX];
            if (realpath(test_dir.c_str(), normalised_path) != nullptr) {
                return std::string(normalised_path);
            }
            return test_dir;
        }
        // Go up one level
        size_t last_slash = test_dir.find_last_of('/');
        if (last_slash == std::string::npos || last_slash == 0) {
            break;
        }
        test_dir = test_dir.substr(0, last_slash);
    }

    return "Unknown";
}
} // namespace

std::string get_repo_root()
{
    if (repo_root_cached) {
        return cached_repo_root;
    }

    // Method 1: Try to find repo from executable path (most reliable)
    std::string exe_root = get_repo_root_from_executable();
    if (exe_root != "Unknown") {
        cached_repo_root = exe_root;
        repo_root_cached = true;
        return exe_root;
    }

    // Method 2: Try git rev-parse --show-toplevel
    std::string command = "git rev-parse --show-toplevel 2>/dev/null";
    std::array<char, 1024> buffer;
    std::string result;
    std::unique_ptr<FILE, int (*)(FILE*)> pipe(popen(command.c_str(), "r"), pclose);

    if (pipe) {
        while (fgets(buffer.data(), buffer.size(), pipe.get()) != nullptr) {
            result += buffer.data();
        }
        result.erase(::std::remove(result.begin(), result.end(), '\n'), result.end());
        if (!result.empty()) {
            // Verify this is actually a git repository
            std::string git_dir = result + "/.git";
            if (access(git_dir.c_str(), F_OK) == 0) {
                cached_repo_root = result;
                repo_root_cached = true;
                return result;
            }
        }
    }

    // Method 3: Check if current directory is in 'wk' with symlinks
    char current_path[PATH_MAX];
    if (getcwd(current_path, sizeof(current_path)) != nullptr) {
        std::string cwd = current_path;

        // Check if cwd contains "/wk/"
        if (cwd.find("/wk/") != std::string::npos) {
            // We're in wk directory - go up to find the git repo
            std::string test_dir = cwd + "/../..";
            std::string git_dir = test_dir + "/.git";
            if (access(git_dir.c_str(), F_OK) == 0) {
                cached_repo_root = test_dir;
                repo_root_cached = true;
                return test_dir;
            }
        }
    }

    // Method 4: Search upward from current directory for .git (fallback)
    if (getcwd(current_path, sizeof(current_path)) != nullptr) {
        std::string test_dir = current_path;
        for (int i = 0; i < 20; ++i) {
            std::string git_dir = test_dir + "/.git";
            if (access(git_dir.c_str(), F_OK) == 0) {
                cached_repo_root = test_dir;
                repo_root_cached = true;
                return test_dir;
            }
            // Go up one level
            size_t last_slash = test_dir.find_last_of('/');
            if (last_slash == std::string::npos || last_slash == 0) {
                break;
            }
            test_dir = test_dir.substr(0, last_slash);
        }
    }

    cached_repo_root = "Unknown";
    repo_root_cached = true;
    return "Unknown";
}

std::string get_gysela_magnet_conf_commit()
{
    std::string root = get_repo_root();
    if (root == "Unknown") {
        return "Unknown";
    }

    std::string pyproject_path = root + "/processing/pyproject.toml";
    std::ifstream file(pyproject_path);
    if (!file.is_open()) {
        return "Unknown";
    }

    std::string line;
    while (std::getline(file, line)) {
        if (line.find("gysela_magnet_conf.git@") != std::string::npos) {
            size_t start = line.find_last_of('@') + 1;
            size_t end = line.find_first_of('"', start);
            if (end == std::string::npos) {
                end = line.length();
            }
            std::string commit = line.substr(start, end - start);
            if (!commit.empty()) {
                return commit;
            }
        }
    }
    return "Unknown";
}

std::string get_hostname()
{
    std::array<char, 256> buffer;
    if (gethostname(buffer.data(), buffer.size()) != 0) {
        return "Unknown";
    }
    return std::string(buffer.data());
}

std::string get_username()
{
    const char* user = std::getenv("USER");
    if (user) {
        return std::string(user);
    }
    return "Unknown";
}

std::string get_timestamp()
{
    std::time_t now = std::time(nullptr);
    std::string timestamp = std::ctime(&now);
    timestamp.erase(::std::remove(timestamp.begin(), timestamp.end(), '\n'), timestamp.end());
    return timestamp;
}

std::string get_compiler_info()
{
    return CMAKE_COMPILER_ID " " CMAKE_COMPILER_VERSION;
}

std::string get_processor_info()
{
    std::string command = "uname -m 2>/dev/null";
    std::array<char, 128> buffer;
    std::string result;
    std::unique_ptr<FILE, int (*)(FILE*)> pipe(popen(command.c_str(), "r"), pclose);
    if (!pipe) {
        return "Unknown";
    }
    while (fgets(buffer.data(), buffer.size(), pipe.get()) != nullptr) {
        result += buffer.data();
    }
    result.erase(::std::remove(result.begin(), result.end(), '\n'), result.end());
    return result.empty() ? "Unknown" : result;
}

void write_run_info(int rank, int nmpi, int nmpi_subcomm, const std::string& output_file)
{
    if (rank != 0) {
        return;
    }

    std::string gysela_magnet_conf_commit = get_gysela_magnet_conf_commit();

    std::string hostname = get_hostname();
    std::string username = get_username();
    std::string timestamp = get_timestamp();
    std::string compiler = get_compiler_info();
    std::string processor = get_processor_info();

    std::ostringstream version_info;
    version_info << "============================================================" << std::endl;
    version_info << "GyselaX Simulation - Version Information" << std::endl;
    version_info << "============================================================" << std::endl;
    version_info << "Date: " << timestamp << std::endl;
    version_info << "Hostname: " << hostname << std::endl;
    version_info << "User: " << username << std::endl;
    version_info << "MPI Processes: " << nmpi << "(" << int(nmpi/nmpi_subcomm) << " x " << nmpi_subcomm << ")" << std::endl;
    version_info << "C++ Compiler: " << compiler << std::endl;
    version_info << "Processor: " << processor << std::endl;
    version_info << std::endl;
    version_info << "Git Branch: " << gyselax_branch << std::endl;
    version_info << std::endl;
    version_info << "Git Commits:" << std::endl;
    version_info << "- GyselaX: " << gyselax_commit << std::endl;
    version_info << "- gyselalibxx: " << gyselalibxx_commit << std::endl;
    version_info << "- gysela_magnet_conf: " << gysela_magnet_conf_commit << std::endl;
    version_info << "============================================================" << std::endl;

    std::cout << version_info.str() << std::flush;

    std::ofstream info_file(output_file, std::ios::app);
    if (info_file.is_open()) {
        info_file << version_info.str();
    }
}

void write_timers_to_file(
        int rank,
        int64_t run_number,
        int64_t nbiter,
        Timers const& timers_init,
        Timers const& timers_timestepper,
        Timers const& timers_diagnostics,
        std::string const& output_file)
{
    if (rank != 0) {
        return;
    }

    std::ofstream info_file(output_file, std::ios::app);
    if (!info_file.is_open()) {
        return;
    }

    info_file << std::endl;
    info_file << "--- Run " << run_number << " (" << nbiter << " iterations) ---";
    info_file << std::endl;

    print_timers(info_file, "initialisation", timers_init);
    print_timers(info_file, "timestepper", timers_timestepper);
    print_timers(info_file, "diagnostics", timers_diagnostics);

    double total = timers_init.total() + timers_timestepper.total() + timers_diagnostics.total();
    info_file << "============================================================" << std::endl;
    info_file << "Total runtime = " << total << " s" << std::endl;
    info_file << "============================================================" << std::endl;
}
