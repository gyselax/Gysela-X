// SPDX-License-Identifier: MIT

#pragma once

constexpr char const* const params_yaml = R"PDI_CFG(
FileNames:
  gysela_io_filename : input_gyselax

Collisions:
  nbstep_coll : 1
  interspecies : true
  nu_ref : 0.

Algorithm:
  deltat: 0.1
  nbiter: 10

Output:
  time_diag: 1.0
)PDI_CFG";
