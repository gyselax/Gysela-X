# SPDX-License-Identifier: MIT

add_library("fluidmoments_tokamaxi" INTERFACE
)

target_include_directories("fluidmoments_tokamaxi"
	INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("fluidmoments_tokamaxi"
	INTERFACE
	DDC::core
        gslx::quadrature
        gslx::speciesinfo
        gyselax::geometry_tokamaxi
	gyselax::gyrokinetic_tokamaxi
	gyselax::vlasov_tokamaxi
)

add_library("gyselax::fluidmoments_tokamaxi" ALIAS "fluidmoments_tokamaxi")
