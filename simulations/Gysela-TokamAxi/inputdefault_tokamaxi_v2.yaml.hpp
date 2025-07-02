// SPDX-License-Identifier: MIT

#pragma once

constexpr char const* const params_yaml_2 = R"PDI_CFG(
FileNames:
  read_input : GyselaX_TokamAxi_00000.h5
  read_input_density : density_sptor2D.h5
  read_input_temperature : temperature_sptor2D.h5
  read_input_Upar : Upar_sptor2D.h5
  read_input_fdistribu : fdistribu_sptor2Dv2D.h5

Collisions:
  interspecies : true
  nu_ref : 0.

Algorithm:
  deltat: 0.125
  nbiter: 2

Output:
  time_diag: 0.25
)PDI_CFG";
