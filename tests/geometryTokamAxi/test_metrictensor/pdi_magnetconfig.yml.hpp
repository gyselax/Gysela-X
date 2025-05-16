// SPDX-License-Identifier: MIT
#pragma once

constexpr char const* const PDI_CFG = R"PDI_CFG(
metadata:
  read_input_filename_size: size_t
  read_input_filename: {type: array, subtype: char, size: "$read_input_filename_size"}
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
  tor1:
    type: array
    subtype: double
    size: [ '$tor1_extents[0]' ]
  tor2:
    type: array
    subtype: double
    size: [ '$tor2_extents[0]' ]

  #-- Magnetic config: R_coord and Z_coord
  R0: double
  R_coord:
    type: array
    subtype: double
    size: [ '$tor1_extents[0]', '$tor2_extents[0]' ]
  Z_coord:
    type: array
    subtype: double
    size: [ '$tor1_extents[0]', '$tor2_extents[0]' ]

  #-- Metric tensor:
  CovariantMetricTensor_11:
    type: array
    subtype: double
    size: ['$tor1_extents[0]', '$tor2_extents[0]' ]
  CovariantMetricTensor_12:
    type: array
    subtype: double
    size: ['$tor1_extents[0]', '$tor2_extents[0]' ]
  CovariantMetricTensor_21:
    type: array
    subtype: double
    size: ['$tor1_extents[0]', '$tor2_extents[0]' ]
  CovariantMetricTensor_22:
    type: array
    subtype: double
    size: ['$tor1_extents[0]', '$tor2_extents[0]' ]
  CovariantMetricTensor_33:
    type: array
    subtype: double
    size: ['$tor1_extents[0]', '$tor2_extents[0]' ]
  ContravariantMetricTensor_11:
    type: array
    subtype: double
    size: ['$tor1_extents[0]', '$tor2_extents[0]' ]
  ContravariantMetricTensor_12:
    type: array
    subtype: double
    size: ['$tor1_extents[0]', '$tor2_extents[0]' ]
  ContravariantMetricTensor_21:
    type: array
    subtype: double
    size: ['$tor1_extents[0]', '$tor2_extents[0]' ]
  ContravariantMetricTensor_22:
    type: array
    subtype: double
    size: ['$tor1_extents[0]', '$tor2_extents[0]' ]
  ContravariantMetricTensor_33:
    type: array
    subtype: double
    size: ['$tor1_extents[0]', '$tor2_extents[0]' ]
  
  #-- Magnetic config: B_contra
  B_tor1_contra:
    type: array
    subtype: double
    size: ['$tor1_extents[0]', '$tor2_extents[0]' ]

  B_tor2_contra:
    type: array
    subtype: double
    size: ['$tor1_extents[0]', '$tor2_extents[0]' ]

  B_tor3_contra:
    type: array
    subtype: double
    size: ['$tor1_extents[0]', '$tor2_extents[0]' ]
  
  #-- Magnetic config: B_norm
  B_norm:
    type: array
    subtype: double
    size: [ '$tor1_extents[0]', '$tor2_extents[0]' ]

  #-- Magnetic config: safety_factor_tor1
  safety_factor_tor1:
    type: array
    subtype: double
    size: [ '$tor1_extents[0]' ]

plugins:
  mpi:
  decl_hdf5:
    
    #-- Read mesh
    - file: '${read_input_filename}'
      on_event: [read_tor1_extents]
      read:
        breakpoints_tor1_extents: {size_of: breakpoints_tor1}
        tor1_extents: {size_of: tor1}
    - file: '${read_input_filename}'
      on_event: [read_tor1]
      read:
        breakpoints_tor1: ~
        tor1: ~
    - file: '${read_input_filename}'
      on_event: [read_tor2_extents]
      read:
        breakpoints_tor2_extents: {size_of: breakpoints_tor2}
        tor2_extents: {size_of: tor2}
    - file: '${read_input_filename}'
      on_event: [read_tor2]
      read:
        breakpoints_tor2: ~
        tor2: ~

    #-- Read magnetic config
    - file: '${read_input_filename}'
      on_event: [read_magnetic_config]
      read:
        R0: ~
        R_coord: ~
        Z_coord: ~
        B_tor1_contra: ~
        B_tor2_contra: ~
        B_tor3_contra: ~
        B_norm: ~
        safety_factor_tor1: ~

    #-- Read metric tensor
    - file: '${read_input_filename}'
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
    
    ##-- Write fixed quantities in the output file
    - file: '${write_output_filename}'
      on_event: [write_fixed_quantities]
      collision_policy: replace_and_warn
      communicator: $MPI_COMM_WORLD
      write:
      #--> Write mesh info
       breakpoints_tor1: ~
       breakpoints_tor2: ~
       tor1: ~
       tor2: ~
      #--> Write Covariant and contravariant metric tensor info
       R0: ~
       R_coord: ~
       Z_coord: ~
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
      #--> Write magnetic configuration info
       R_coord: ~
       Z_coord: ~
       B_tor1_contra: ~
       B_tor2_contra: ~
       B_tor3_contra: ~
       B_norm: ~
       safety_factor_tor1: ~
trace: ~
)PDI_CFG";
