// SPDX-License-Identifier: MIT
#pragma once

constexpr char const* const PDI_CFG = R"PDI_CFG(
metadata:
  read_filename_size: size_t
  read_filename: {type: array, subtype: char, size: "$read_filename_size"}
  write_filename_size: size_t
  write_filename: {type: array, subtype: char, size: "$write_filename_size"}

  #-- Mesh: breakpoints and grid
  breakpoints_tor1_extents: { type: array, subtype: size_t, size: 1 }
  breakpoints_tor2_extents: { type: array, subtype: size_t, size: 1 }
  grid_tor1_extents: { type: array, subtype: size_t, size: 1 }
  grid_tor2_extents: { type: array, subtype: size_t, size: 1 }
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
  grid_tor1:
    type: array
    subtype: double
    size: [ '$grid_tor1_extents[0]' ]
  grid_tor2:
    type: array
    subtype: double
    size: [ '$grid_tor2_extents[0]' ]
  tor1:
    type: array
    subtype: double
    size: [ '$tor1_extents[0]' ]
  tor2:
    type: array
    subtype: double
    size: [ '$tor2_extents[0]' ]

  R_coord:
    type: array
    subtype: double
    size: [ '$tor1_extents[0]', '$tor2_extents[0]' ]

  Z_coord:
    type: array
    subtype: double
    size: [ '$tor1_extents[0]', '$tor2_extents[0]' ]

data:

plugins:
  mpi:
  decl_netcdf:
  #decl_hdf5:
    #-- Read mesh
    - file: '${read_filename}'
      on_event: [read_tor1_extents]
      read:
        breakpoints_tor1_extents: {size_of: breakpoints_tor1}
        grid_tor1_extents: {size_of: grid_tor1}
        tor1_extents: {size_of: tor1}
    - file: '${read_filename}'
      on_event: [read_tor1]
      read:
        breakpoints_tor1: ~
        grid_tor1: ~
        tor1: ~
    - file: '${read_filename}'
      on_event: [read_tor2_extents]
      read:
        breakpoints_tor2_extents: {size_of: breakpoints_tor2}
        grid_tor2_extents: {size_of: grid_tor2}
        tor2_extents: {size_of: tor2}
    - file: '${read_filename}'
      on_event: [read_tor2]
      read:
        breakpoints_tor2: ~
        grid_tor2: ~
        tor2: ~

    #-- Read R and Z
    - file: '${read_filename}'
      on_event: [read_RZ]
      read:
        R_coord: ~
        Z_coord: ~
    
    #-- Write R(tor1,tor2) and Z(tor1,tor2)
    - file: '${write_filename}'
      on_event: [write_mesh]
      collision_policy: write_into
      communicator: $MPI_COMM_WORLD
      variables:
        breakpoints_tor1:
          dimensions: ["breakpoints_tor1"]
        breakpoints_tor2:
          dimensions: ["breakpoints_tor2"]
        tor1:
          dimensions: ["tor1"]
        tor2:
          dimensions: ["tor2"]
        grid_tor1:
          dimensions: ["tor1"]
        grid_tor2:
          dimensions: ["tor2"]
        R_coord:
          dimensions: ["tor1","tor2"]
        Z_coord:
          dimensions: ["tor1","tor2"]
      write:
       breakpoints_tor1: ~
       breakpoints_tor2: ~
       grid_tor1: ~
       grid_tor2: ~
       tor1: ~
       tor2: ~
       R_coord: ~
       Z_coord: ~

trace: ~
)PDI_CFG";
