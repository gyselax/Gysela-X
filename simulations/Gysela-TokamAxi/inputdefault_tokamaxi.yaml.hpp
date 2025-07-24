// SPDX-License-Identifier: MIT

#pragma once

constexpr char const* const params_yaml = R"PDI_CFG(
FileNames:
  read_input : GyselaX_TokamAxi_00000.h5
  write_output : GyselaX_TokamAxi_00001.h5

Collisions:
  nbstep_coll : 1
  interspecies : true
  nu_ref : 0.

Algorithm:
  deltat: 0.125
  nbiter: 2

Output:
  time_diag: 0.25
)PDI_CFG";
