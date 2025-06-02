# SPDX-License-Identifier: MIT

add_library("vlasov_tokamaxi" INTERFACE)

target_include_directories("vlasov_tokamaxi"
	INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("vlasov_tokamaxi"
    INTERFACE
        DDC::core
	gslx::data_types
	gslx::coord_transformations
        gslx::speciesinfo
        gslx::utils
        gyselax::geometry_tokamaxi
)

add_library("gyselax::vlasov_tokamaxi" ALIAS "vlasov_tokamaxi")
