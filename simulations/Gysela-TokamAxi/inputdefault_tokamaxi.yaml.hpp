// SPDX-License-Identifier: MIT

#pragma once

constexpr char const* const params_yaml = R"PDI_CFG(
FileNames:
  quantities_file : quantities

Collisions:
  interspecies : true
  nu_ref : 0.

Algorithm:
  deltat: 0.125
  nbiter: 2

Output:
  time_diag: 0.25
)PDI_CFG";
