# SPDX-License-Identifier: MIT

add_library("poisson_tokamaxi" STATIC
	charge_density_calculator_tokamaxi.cpp
	fke_qnsolver_tokamaxi.cpp
	nullqnsolver_tokamaxi.cpp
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
	gyselax::bstar_tokamaxi
        gyselax::geometry_tokamaxi
        gyselax::math_tools_tokamaxi
)

add_library("gyselax::poisson_tokamaxi" ALIAS "poisson_tokamaxi")
