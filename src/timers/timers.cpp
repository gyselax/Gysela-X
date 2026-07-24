// SPDX-License-Identifier: MIT
/**
 * @file timers.cpp
 * Simple timer class allowing fencing / barriers in timed mode
 */

#include "timers.hpp"



void Timers::log(std::string const& name, double& time_start, bool reset)
{
    if (m_always_sync)
        sync_point();

    double time_now = get_time();
    m_timers[name] += time_now - time_start;
    if (reset)
        time_start = time_now;
}

double Timers::total() const
{
    double total = 0.;
    if (m_timers.find("TOTAL") != m_timers.end())
        total = m_timers.at("TOTAL");
    else {
        // Compute it if not available
        for (auto const& [name, time] : m_timers) {
            // Only consider first-level timers (not xxx/yyy)
            if (name.find("/") == std::string::npos)
                total += time;
        }
    }
    return total;
}

double& Timers::operator()(std::string const& name)
{
    return m_timers[name];
}
