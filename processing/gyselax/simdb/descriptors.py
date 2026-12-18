"""
Define the descriptors (CATEGORIES and METADATA) used to create a SimDB manifest file for a Gysela-X run.
"""

CATEGORIES = [
    'provenance', 'run', 'Mesh', 'Geometry',
    'SpeciesInfo', 'Electric_perturbation', 'Algorithm', 'Output',
    'Collisions', 'Gyroaverage'
]

DESCRIPTORS_INIT = {
    'Mesh': ['npts_tor1', 'npts_tor2', 'npts_tor3', 'npts_vpar', 'npts_mu'],
    'Geometry': [
        'rhostar', 'aspect_ratio', 'kappa', 'delta',
        'q_profile',
        'beta', 'Shafranov_shift', 'thetastar'
    ],
    'SpeciesInfo': [
        'name', 'charge', 'mass',
        'density_profile',
        'temperature_profile'
    ],
    'Electric_perturbation': ['amplitude', 'radial_mode_number'],
}

DESCRIPTORS_RUN = {
    'Algorithm': ['deltat', 'nbiter', 'poisson_solver', 'separated_parallel_advection', 'flux_driven'],
    'Output': ['dt_diag', 'dt_fdistribu'],
    'Collisions': ['nbstep_coll', 'interspecies', 'nu_ref'],
    'Gyroaverage': ['nb_points']
}

