// SPDX-License-Identifier: MIT

#pragma once

constexpr char const* const params_yaml = R"PDI_CFG(
FileNames:
  read_input : input_gyselax
  read_input_density : density_sptor2D
  read_input_temperature : temperature_sptor2D
  read_input_Upar : Upar_sptor2D
  read_input_fdistribu : fdistribu_sptor2Dv2D
  read_input_time_saved : time_saved

Collisions:
  interspecies : true
  nu_ref : 0.

Algorithm:
  deltat: 0.1
  nbiter: 10

Output:
  time_diag: 1.0
)PDI_CFG";
