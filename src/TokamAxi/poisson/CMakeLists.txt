# SPDX-License-Identifier: MIT

add_library("poisson_tokamaxi" STATIC
        charge_density_calculator.cpp
        fke_qnsolver.cpp
        nullqnsolver.cpp
        polar_spline_fem_poisson_like_adapter.cpp
)

target_include_directories("poisson_tokamaxi"
	PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("poisson_tokamaxi"
	PUBLIC
        DDC::core
        gslx::data_types
        gslx::coord_transformations
        gslx::pde_solvers
        gslx::speciesinfo
        gslx::utils
        gyselax::geometry_tokamaxi
        gyselax::gyrokinetic_tokamaxi
        gyselax::math_tools_tokamaxi
)

add_library("gyselax::poisson_tokamaxi" ALIAS "poisson_tokamaxi")
