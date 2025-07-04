// SPDX-License-Identifier: MIT
#pragma once

constexpr char const* const PDI_CFG = R"PDI_CFG(
types:
  tor1tor2_double: &tor1tor2_double 
    type: array
    subtype: double
    size: &tor1tor2_size [ '$tor1_extents[0]', '$tor2_extents[0]' ]

  sptor1tor2_double: &sptor1tor2_double 
    type: array
    subtype: double
    size: [ '$species_extents[0]', '$tor1_extents[0]', '$tor2_extents[0]' ]
    
metadata:
  read_input_filename_size: size_t
  read_input_filename: {type: array, subtype: char, size: "$read_input_filename_size"}
  read_input_density_size: size_t
  read_input_density: {type: array, subtype: char, size: "$read_input_density_size"}
  read_input_temperature_size: size_t
  read_input_temperature: {type: array, subtype: char, size: "$read_input_temperature_size"}
  read_input_Upar_size: size_t
  read_input_Upar: {type: array, subtype: char, size: "$read_input_Upar_size"}
  read_input_fdistribu_size: size_t
  read_input_fdistribu: {type: array, subtype: char, size: "$read_input_fdistribu_size"}
  read_input_time_saved_size: size_t
  read_input_time_saved: {type: array, subtype: char, size: "$read_input_time_saved_size"}
  iter_start : int
  iter_saved : int
  time_saved : double

  #-- Parallel data
  local_fdistribu_starts: { type: array, subtype: size_t, size: 5 }
  local_fdistribu_extents: { type: array, subtype: size_t, size: 5 }

  #-- Species info
  species:
    type: array
    subtype: int
    size: [ '$species_extents[0]' ]
  masses:
    type: array
    subtype: double
    size: [ '$masses_extents[0]' ]
  charges:
    type: array
    subtype: double
    size: [ '$charges_extents[0]' ]
  species_extents: { type: array, subtype: size_t, size: 1 }
  masses_extents: { type: array, subtype: size_t, size: 1 }
  charges_extents: { type: array, subtype: size_t, size: 1 }

  #-- Mesh: breakpoints and grid
  breakpoints_tor1_extents: { type: array, subtype: size_t, size: 1 }
  breakpoints_tor2_extents: { type: array, subtype: size_t, size: 1 }
  breakpoints_vpar_extents: { type: array, subtype: size_t, size: 1 }
  breakpoints_mu_extents: { type: array, subtype: size_t, size: 1 }
  tor1_extents: { type: array, subtype: size_t, size: 1 }
  tor2_extents: { type: array, subtype: size_t, size: 1 }
  vpar_extents: { type: array, subtype: size_t, size: 1 }
  mu_extents: { type: array, subtype: size_t, size: 1 }
  breakpoints_tor1:
    type: array
    subtype: double
    size: [ '$breakpoints_tor1_extents[0]' ]
  breakpoints_tor2:
    type: array
    subtype: double
    size: [ '$breakpoints_tor2_extents[0]' ]
  breakpoints_vpar:
    type: array
    subtype: double
    size: [ '$breakpoints_vpar_extents[0]' ]
  breakpoints_mu:
    type: array
    subtype: double
    size: [ '$breakpoints_mu_extents[0]' ]
  tor1:
    type: array
    subtype: double
    size: [ '$tor1_extents[0]' ]
  tor2:
    type: array
    subtype: double
    size: [ '$tor2_extents[0]' ]
  vpar:
    type: array
    subtype: double
    size: [ '$vpar_extents[0]' ]
  mu:
    type: array
    subtype: double
    size: [ '$mu_extents[0]' ]

  #-- Magnetic config: R_coord and Z_coord
  R_coord: tor1tor2_double
  Z_coord: tor1tor2_double
  
  #-- Magnetic config: B_contra
  B_tor1_contra: tor1tor2_double
  B_tor2_contra: tor1tor2_double
  B_tor3_contra: tor1tor2_double

  #-- Magnetic config: B_norm
  B_norm: tor1tor2_double

  #-- Magnetic config: safety_factor_tor1
  safety_factor_tor1:
    type: array
    subtype: double
    size: [ '$tor1_extents[0]' ]

data:
  density_sptor2D: sptor1tor2_double
  temperature_sptor2D: sptor1tor2_double
  Upar_sptor2D: sptor1tor2_double
  fdistribu_sptor2Dv2D:
    type: array
    subtype: double
    size: [ '$local_fdistribu_extents[0]', '$local_fdistribu_extents[1]', '$local_fdistribu_extents[2]', '$local_fdistribu_extents[3]', '$local_fdistribu_extents[4]' ]
 
plugins:
  mpi:
  decl_hdf5:
    #-- Read species info
    - file: '${read_input_filename}'
      on_event: [read_species_extents]
      read:
        species_extents: {size_of: species}
        masses_extents: {size_of: masses}
        charges_extents: {size_of: charges}
    - file: '${read_input_filename}'
      on_event: [read_species]
      read:
        species: ~
        masses: ~
        charges: ~
    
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
    - file: '${read_input_filename}'
      on_event: [read_vpar_extents]
      read:
        breakpoints_vpar_extents: {size_of: breakpoints_vpar}
        vpar_extents: {size_of: vpar}
    - file: '${read_input_filename}'
      on_event: [read_vpar]
      read:
        breakpoints_vpar: ~
        vpar: ~
    - file: '${read_input_filename}'
      on_event: [read_mu_extents]
      read:
        breakpoints_mu_extents: {size_of: breakpoints_mu}
        mu_extents: {size_of: mu}
    - file: '${read_input_filename}'
      on_event: [read_mu]
      read:
        breakpoints_mu: ~
        mu: ~

    #-- Read magnetic config
    - file: '${read_input_filename}'
      on_event: [read_magnetic_config]
      read:
        #VG#R0: ~
        R_coord: ~
        Z_coord: ~
        B_tor1_contra: ~
        B_tor2_contra: ~
        B_tor3_contra: ~
        B_norm: ~
        safety_factor_tor1: ~

    # -- Read Profiles
    - file: '${read_input_density}'
      on_event: [read_profiles]
      read:
        density_sptor2D: 
          - dataset: /timestep${iter_saved:05}/density_sptor2D

    - file: '${read_input_temperature}'
      on_event: [read_profiles]
      read:
        temperature_sptor2D: 
          - dataset: /timestep${iter_saved:05}/temperature_sptor2D

    - file: '${read_input_Upar}'
      on_event: [read_profiles]
      read:
        Upar_sptor2D:
          - dataset: /timestep${iter_saved:05}/Upar_sptor2D

    # -- Read time_saved 
    - file: '${read_input_time_saved}'
      on_event: [read_profiles]
      read:
        time_saved:
          - dataset: /timestep${iter_saved:05}/time_saved

    - file: '${read_input_fdistribu}'
      on_event: [read_fdistribu]
      read:
        fdistribu_sptor2Dv2D:
          - dataset: /timestep${iter_saved:05}/fdistribu_sptor2Dv2D
            dataset_selection:
              size: [ '$local_fdistribu_extents[0]', '$local_fdistribu_extents[1]', '$local_fdistribu_extents[2]', '$local_fdistribu_extents[3]', '$local_fdistribu_extents[4]' ]
              start: [ '$local_fdistribu_starts[0]', '$local_fdistribu_starts[1]', '$local_fdistribu_starts[2]', '$local_fdistribu_starts[3]', '$local_fdistribu_starts[4]' ]

    # --------------------------------------
    # -- Write metadata
    # --------------------------------------

    # -- Write density
    - file: '${read_input_density}'
      on_event: [write_changed_quantities]
      collision_policy: write_into
      communicator: $MPI_COMM_WORLD
      write:
        density_sptor2D:
          - dataset: /timestep${iter_saved:05}/density_sptor2D

    # -- Write temperature 
    - file: '${read_input_temperature}'
      on_event: [write_changed_quantities]
      collision_policy: write_into
      communicator: $MPI_COMM_WORLD
      write:
        temperature_sptor2D:
          - dataset: /timestep${iter_saved:05}/temperature_sptor2D

    # -- Write mean parallel velocity (Upar)
    - file: '${read_input_Upar}'
      on_event: [write_changed_quantities]
      collision_policy: write_into
      communicator: $MPI_COMM_WORLD
      write:
        Upar_sptor2D:
          - dataset: /timestep${iter_saved:05}/Upar_sptor2D

    # -- Write full distribution function
    - file: '${read_input_fdistribu}'
      on_event: [write_changed_quantities]
      collision_policy: write_into
      communicator: $MPI_COMM_WORLD
      datasets:
        fdistribu_sptor2Dv2D:
          type: array
          subtype: double
          size: [ '$species_extents[0]', '$tor1_extents[0]', '$tor2_extents[0]', '$vpar_extents[0]', '$mu_extents[0]' ] 
      write:
        fdistribu_sptor2Dv2D:
          - dataset: /timestep${iter_saved:05}/fdistribu_sptor2Dv2D
            dataset_selection:
              size: [ '$local_fdistribu_extents[0]', '$local_fdistribu_extents[1]', '$local_fdistribu_extents[2]', '$local_fdistribu_extents[3]', '$local_fdistribu_extents[4]' ]
              start: [ '$local_fdistribu_starts[0]', '$local_fdistribu_starts[1]', '$local_fdistribu_starts[2]', '$local_fdistribu_starts[3]', '$local_fdistribu_starts[4]' ]

    # -- Write time_saved
    - file: '${read_input_time_saved}'
      on_event: [write_changed_quantities]
      collision_policy: write_into
      communicator: $MPI_COMM_WORLD
      write:
        time_saved:
          - dataset: /timestep${iter_saved:05}/time_saved

    - file: 'initstate.h5'
      on_event: [write_fixed_quantities]
      collision_policy: replace_and_warn
      communicator: $MPI_COMM_WORLD
      write:
        species: ~
        masses: ~
        charges: ~
        breakpoints_tor1: ~
        breakpoints_tor2: ~
        breakpoints_vpar: ~
        breakpoints_mu: ~
        tor1: ~
        tor2: ~
        vpar: ~
        mu: ~
        R_coord: ~
        Z_coord: ~
        B_tor1_contra: ~
        B_tor2_contra: ~
        B_tor3_contra: ~
        B_norm: ~
        safety_factor_tor1: ~

trace: ~
)PDI_CFG";
