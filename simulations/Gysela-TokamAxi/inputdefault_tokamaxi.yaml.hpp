// SPDX-License-Identifier: MIT

#pragma once

constexpr char const* const params_yaml = R"PDI_CFG(
FileNames:
  read_input : input_gyselax.h5
  read_input_density : density_sptor2D.h5
  read_input_temperature : temperature_sptor2D.h5
  read_input_Upar : Upar_sptor2D.h5
  read_input_fdistribu : fdistribu_sptor2Dv2D.h5
  read_input_time_saved : time_saved.h5

Collisions:
  interspecies : true
  nu_ref : 0.

Algorithm:
  deltat: 0.125
  nbiter: 2

Output:
  time_diag: 0.25
)PDI_CFG";
