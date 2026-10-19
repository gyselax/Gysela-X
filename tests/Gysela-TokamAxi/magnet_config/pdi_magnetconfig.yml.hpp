// SPDX-License-Identifier: MIT
#pragma once

constexpr char const* const PDI_CFG = R"PDI_CFG(
types:
  tor1_double: &tor1_double
    type: array
    subtype: double
    size: &tor1_size [ '$tor1_extents[0]' ]
  
  tor2_double: &tor2_double
    type: array
    subtype: double
    size: &tor2_size [ '$tor2_extents[0]' ]
  
  tor1tor2_double: &tor1tor2_double
    type: array
    subtype: double
    size: &tor1tor2_size [ '$tor1_extents[0]', '$tor2_extents[0]' ]

metadata:
  initconfig_filename_size: size_t
  initconfig_filename: {type: array, subtype: char, size: "$initconfig_filename_size"}
  write_output_filename_size: size_t
  write_output_filename: {type: array, subtype: char, size: "$write_output_filename_size"}

  #-- Mesh: breakpoints and grid
  breakpoints_tor1_extents: { type: array, subtype: size_t, size: 1 }
  breakpoints_tor2_extents: { type: array, subtype: size_t, size: 1 }
  tor1_extents: { type: array, subtype: size_t, size: 1 }
  tor2_extents: { type: array, subtype: size_t, size: 1 }
  breakpoints_tor1:
    type: array
    subtype: double
    size: [ '$breakpoints_tor1_extents[0]' ]
  breakpoints_tor2:
    type: array
    subtype: double
    size: [ '$breakpoints_tor2_extents[0]' ]
  tor1: tor1_double
  tor2: tor2_double

  #-- Magnetic config: R_coord and Z_coord
  R_coord: tor1tor2_double
  Z_coord: tor1tor2_double

  #-- Metric tensor:
  CovariantMetricTensor_11: tor1tor2_double
  CovariantMetricTensor_12: tor1tor2_double
  CovariantMetricTensor_21: tor1tor2_double
  CovariantMetricTensor_22: tor1tor2_double
  CovariantMetricTensor_33: tor1tor2_double
  ContravariantMetricTensor_11: tor1tor2_double
  ContravariantMetricTensor_12: tor1tor2_double
  ContravariantMetricTensor_21: tor1tor2_double
  ContravariantMetricTensor_22: tor1tor2_double
  ContravariantMetricTensor_33: tor1tor2_double
  
  #-- Magnetic config: B_contra
  B_tor1_contra: tor1tor2_double
  B_tor2_contra: tor1tor2_double
  B_tor3_contra: tor1tor2_double

  #-- Magnetic config: mu0J_contra
  mu0J_tor1_contra: tor1tor2_double
  mu0J_tor2_contra: tor1tor2_double
  mu0J_tor3_contra: tor1tor2_double

  #-- Magnetic config: B_norm
  B_norm: tor1tor2_double

data:
  #-- Data placeholder
  data_tor2D: tor1tor2_double

  #-- Magnetic config: B_norm
  B_norm_computed: tor1tor2_double

plugins:
  mpi:
  pycall:
     on_event:
       Plot_CS:
         with: {data_tor2D: $data_tor2D, R_coord: $R_coord, Z_coord: $Z_coord, data_name: $field_name}
         exec: |
           from gyselax.insitu import plot_poloidal_CS
           plot_poloidal_CS(data_tor2D, R_coord, Z_coord, data_name)
       Save_CS:
         with: {data_tor2D: $data_tor2D, R_coord: $R_coord, Z_coord: $Z_coord, data_name: $field_name}
         exec: |
           from gyselax.insitu.sim_utils import save_poloidal_CS
           save_poloidal_CS(data_tor2D, R_coord, Z_coord, data_name)
  decl_hdf5:
    #-- Read mesh
    - file: '${initconfig_filename}'
      on_event: [read_tor1_extents]
      read:
        breakpoints_tor1_extents: {size_of: breakpoints_tor1}
        tor1_extents: {size_of: tor1}
    - file: '${initconfig_filename}'
      on_event: [read_tor1]
      read:
        breakpoints_tor1: ~
        tor1: ~
    - file: '${initconfig_filename}'
      on_event: [read_tor2_extents]
      read:
        breakpoints_tor2_extents: {size_of: breakpoints_tor2}
        tor2_extents: {size_of: tor2}
    - file: '${initconfig_filename}'
      on_event: [read_tor2]
      read:
        breakpoints_tor2: ~
        tor2: ~

    #-- Read mapping
    - file: '${initconfig_filename}'
      on_event: [read_mapping]
      read:
        R_coord: ~
        Z_coord: ~
        
    #-- Read metric tensor
    - file: '${initconfig_filename}'
      on_event: [read_metric_tensor]
      read:
        CovariantMetricTensor_11: ~
        CovariantMetricTensor_12: ~
        CovariantMetricTensor_22: ~
        CovariantMetricTensor_21: ~
        CovariantMetricTensor_33: ~
        ContravariantMetricTensor_11: ~
        ContravariantMetricTensor_12: ~
        ContravariantMetricTensor_22: ~
        ContravariantMetricTensor_21: ~
        ContravariantMetricTensor_33: ~
    
    #-- Read magnetic field contravariant components
    - file: '${initconfig_filename}'
      on_event: [read_B_contra]
      read:
        B_tor1_contra: ~
        B_tor2_contra: ~
        B_tor3_contra: ~

    #-- Read norm of B
    - file: '${initconfig_filename}'
      on_event: [read_B_norm]
      read:
        B_norm: ~

    #-- Read mu0J contravariant components
    - file: '${initconfig_filename}'
      on_event: [read_mu0J_contra]
      read:
        mu0J_tor1_contra: ~
        mu0J_tor2_contra: ~
        mu0J_tor3_contra: ~

    ##-- Write mesh in the output file
    - file: '${write_output_filename}'
      on_event: [write_mesh]
      collision_policy: replace_and_warn
      communicator: $MPI_COMM_WORLD
      write:
      #--> Write mesh info
       breakpoints_tor1: ~
       breakpoints_tor2: ~
       tor1: ~
       tor2: ~
      #--> Write (R,Z) info
       R_coord: ~
       Z_coord: ~

    ##-- Write metric tensor in the output file
    - file: '${write_output_filename}'
      on_event: [write_metric_tensor]
      collision_policy: write_into
      communicator: $MPI_COMM_WORLD
      write:
      #--> Write Covariant and contravariant metric tensor info
       CovariantMetricTensor_11: ~
       CovariantMetricTensor_12: ~
       CovariantMetricTensor_22: ~
       CovariantMetricTensor_21: ~
       CovariantMetricTensor_33: ~
       ContravariantMetricTensor_11: ~
       ContravariantMetricTensor_12: ~
       ContravariantMetricTensor_22: ~
       ContravariantMetricTensor_21: ~
       ContravariantMetricTensor_33: ~

    ##-- Write magnetic config in the output file
    - file: '${write_output_filename}'
      on_event: [write_magnetic_config]
      collision_policy: write_into
      communicator: $MPI_COMM_WORLD
      write:
      #--> Write magnetic configuration info
       B_tor1_contra: ~
       B_tor2_contra: ~
       B_tor3_contra: ~
       mu0J_tor1_contra: ~
       mu0J_tor2_contra: ~
       mu0J_tor3_contra: ~

    ##-- Write computed values in the output file
    - file: '${write_output_filename}'
      on_event: [write_computed_values]
      collision_policy: write_into
      communicator: $MPI_COMM_WORLD
      write:
      #--> Write magnetic configuration info
       B_norm_computed: ~

trace: ~
)PDI_CFG";
