// SPDX-License-Identifier: MIT

#pragma once

constexpr char const* const params_yaml = R"PDI_CFG(
FileNames:
  gysela_io_filename : GyselaX_io.h5

Collisions:
  nbstep_coll : 1
  interspecies : true
  nu_ref : 0.

Algorithm:
  deltat: 0.1
  nbiter: 4

Output:
  time_diag: 0.2
  time_fdistribu: 0.4
)PDI_CFG";
