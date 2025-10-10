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
    #VG#dimensions: ['tor1', 'tor2']

  sptor1tor2_double: &sptor1tor2_double
    type: array
    subtype: double
    size: [ '$species_extents[0]', '$tor1_extents[0]', '$tor2_extents[0]' ]

metadata:
  rank: int

  gysela_io_filename_size: size_t
  gysela_io_filename: {type: array, subtype: char, size: "$gysela_io_filename_size"}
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
  tor1: tor1_double
  tor2: tor2_double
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


  #-- Magnetic config: safety_factor_tor1
  safety_factor_tor1: tor1_double

data:
  iter_run: int
  #-- Magnetic config: B_norm
  B_norm: tor1tor2_double

  #-- Fluid moments
  density_sptor2D: sptor1tor2_double
  temperature_sptor2D: sptor1tor2_double
  Upar_sptor2D: sptor1tor2_double
  #-- Electrostatic potential
  electrostatic_potential_tor2D: tor1tor2_double
  #-- Distribution function
  fdistribu_sptor2Dv2D:
    type: array
    subtype: double
    size: [ '$local_fdistribu_extents[0]', '$local_fdistribu_extents[1]', '$local_fdistribu_extents[2]', '$local_fdistribu_extents[3]', '$local_fdistribu_extents[4]' ]

plugins:
  mpi:
  pycall:
    on_event:
      Init:
        with:
          rank: $rank
          g0: '$species_extents[0]'
          g1: '$tor1_extents[0]'
          g2: '$tor2_extents[0]'
          g3: '$vpar_extents[0]'
          g4: '$mu_extents[0]'
          l0: '$local_fdistribu_extents[0]'
          l1: '$local_fdistribu_extents[1]'
          l2: '$local_fdistribu_extents[2]'
          l3: '$local_fdistribu_extents[3]'
          l4: '$local_fdistribu_extents[4]'
          s0: '$local_fdistribu_starts[0]'
          s1: '$local_fdistribu_starts[1]'
          s2: '$local_fdistribu_starts[2]'
          s3: '$local_fdistribu_starts[3]'
          s4: '$local_fdistribu_starts[4]'
        exec: |
          import time
          from doreisa.simulation_node import Client
          start = time.time()
          g = [int(g0), int(g1), int(g2), int(g3), int(g4)]
          l = [int(l0), int(l1), int(l2), int(l3), int(l4)]
          s = [int(s0), int(s1), int(s2), int(s3), int(s4)]
          n_mpi_ranks_per_dim = tuple(G // L for G, L in zip(g, l))
          mpi_rank_coords     = tuple(S // L for S, L in zip(s, l))
          client = Client()
          end = time.time()
          print(f"rank={int(rank)} n_mpi_ranks_per_dim={n_mpi_ranks_per_dim}, mpi_rank_coords={mpi_rank_coords}")
          print(f"[PDI, SETUP] START: {start} END: {end} DIFF: {end - start}")
      Share:
        with: {iter: $iter_run, data: $fdistribu_sptor2Dv2D}
        exec: |
          import time
          start = time.time()
          client.add_chunk("data", mpi_rank_coords, n_mpi_ranks_per_dim, 4, iter.item(), data, store_externally=False)
          end = time.time()
          print(f"[PDI, AVAILABLE, {int(rank)}] START: {start} END: {end} DIFF: {end - start}")
  decl_hdf5:
    #-- Read species info
    - file: '${gysela_io_filename}'
      on_event: [read_species_extents]
      read:
        species_extents: {size_of: species}
        masses_extents: {size_of: masses}
        charges_extents: {size_of: charges}
    - file: '${gysela_io_filename}'
      on_event: [read_species]
      read:
        species: ~
        masses: ~
        charges: ~

    #-- Read mesh
    - file: '${gysela_io_filename}'
      on_event: [read_tor1_extents]
      read:
        breakpoints_tor1_extents: {size_of: breakpoints_tor1}
        tor1_extents: {size_of: tor1}
    - file: '${gysela_io_filename}'
      on_event: [read_tor1]
      read:
        breakpoints_tor1: ~
        tor1: ~
    - file: '${gysela_io_filename}'
      on_event: [read_tor2_extents]
      read:
        breakpoints_tor2_extents: {size_of: breakpoints_tor2}
        tor2_extents: {size_of: tor2}
    - file: '${gysela_io_filename}'
      on_event: [read_tor2]
      read:
        breakpoints_tor2: ~
        tor2: ~
    - file: '${gysela_io_filename}'
      on_event: [read_vpar_extents]
      read:
        breakpoints_vpar_extents: {size_of: breakpoints_vpar}
        vpar_extents: {size_of: vpar}
    - file: '${gysela_io_filename}'
      on_event: [read_vpar]
      read:
        breakpoints_vpar: ~
        vpar: ~
    - file: '${gysela_io_filename}'
      on_event: [read_mu_extents]
      read:
        breakpoints_mu_extents: {size_of: breakpoints_mu}
        mu_extents: {size_of: mu}
    - file: '${gysela_io_filename}'
      on_event: [read_mu]
      read:
        breakpoints_mu: ~
        mu: ~

    #-- Read magnetic config
    - file: '${gysela_io_filename}'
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
    - file: '${gysela_io_filename}'
      on_event: [read_profiles]
      read:
        density_sptor2D:
          - dataset: /timestep${iter_saved:05}/density_sptor2D
        temperature_sptor2D:
          - dataset: /timestep${iter_saved:05}/temperature_sptor2D
        Upar_sptor2D:
          - dataset: /timestep${iter_saved:05}/Upar_sptor2D
        time_saved:
          - dataset: /timestep${iter_saved:05}/time_saved

    - file: 'fdistribu_sptor2Dv2D_timestep${iter_saved:05}.h5'
      on_event: [read_fdistribu]
      read:
        fdistribu_sptor2Dv2D:
            dataset_selection:
              size: [ '$local_fdistribu_extents[0]', '$local_fdistribu_extents[1]', '$local_fdistribu_extents[2]', '$local_fdistribu_extents[3]', '$local_fdistribu_extents[4]' ]
              start: [ '$local_fdistribu_starts[0]', '$local_fdistribu_starts[1]', '$local_fdistribu_starts[2]', '$local_fdistribu_starts[3]', '$local_fdistribu_starts[4]' ]

    # -- Read potential
    - file: '${gysela_io_filename}'
      on_event: [read_potential]
      read:
        electrostatic_potential_tor2D:
          - dataset: /timestep${iter_saved:05}/electrostatic_potential_tor2D

    ##-- Write fixed quantities in the output file
    - file: '${gysela_io_filename}'
      on_event: [write_fixed_quantities]
      collision_policy: write_into 
      write:
      #--> Species info
       species: ~
       masses: ~
       charges: ~
      #--> Mesh info
       breakpoints_tor1: ~
       breakpoints_tor2: ~
       breakpoints_vpar: ~
       breakpoints_mu: ~
       tor1: ~
       tor2: ~
       vpar: ~
       mu: ~
      #--> Magnetic configuration info
       R_coord: ~
       Z_coord: ~
       B_tor1_contra: ~
       B_tor2_contra: ~
       B_tor3_contra: ~
       safety_factor_tor1: ~

    # -- Write evolution of quantities that are not distributed
    - file: '${gysela_io_filename}'
      on_event: [write_notdistrib_changed_quantities]
      collision_policy: write_into
      write:
        time_saved:
          - dataset: /timestep${iter_saved:05}/time_saved
        density_sptor2D:
          - dataset: /timestep${iter_saved:05}/density_sptor2D
        temperature_sptor2D:
          - dataset: /timestep${iter_saved:05}/temperature_sptor2D
        Upar_sptor2D:
          - dataset: /timestep${iter_saved:05}/Upar_sptor2D
        electrostatic_potential_tor2D:
          - dataset: /timestep${iter_saved:05}/electrostatic_potential_tor2D

    ##-- Write temporarily Bnorm in the output file
    - file: '${gysela_io_filename}'
      on_event: [write_Bnorm]
      collision_policy: write_into
      write:
        B_norm: ~

    # -- Write full distribution function
    - file: 'fdistribu_sptor2Dv2D_timestep${iter_saved:05}.h5'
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
            dataset_selection:
              size: [ '$local_fdistribu_extents[0]', '$local_fdistribu_extents[1]', '$local_fdistribu_extents[2]', '$local_fdistribu_extents[3]', '$local_fdistribu_extents[4]' ]
              start: [ '$local_fdistribu_starts[0]', '$local_fdistribu_starts[1]', '$local_fdistribu_starts[2]', '$local_fdistribu_starts[3]', '$local_fdistribu_starts[4]' ]
trace: ~
)PDI_CFG";
