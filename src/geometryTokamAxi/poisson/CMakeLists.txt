# SPDX-License-Identifier: MIT

add_library("poisson_tokamaxi" INTERFACE)

target_include_directories("poisson_tokamaxi"
	INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("poisson_tokamaxi"
    INTERFACE
        DDC::core
	gslx::data_types
	gslx::coord_transformations
        gslx::speciesinfo
        gslx::utils
        gyselax::geometry_tokamaxi
)

add_library("gyselax::poisson_tokamaxi" ALIAS "poisson_tokamaxi")
