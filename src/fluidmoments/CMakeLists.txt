# SPDX-License-Identifier: MIT

add_library("fluidmoments_gyselax" INTERFACE
)

target_include_directories("fluidmoments_gyselax"
	INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("fluidmoments_gyselax"
	INTERFACE
	DDC::core
        gslx::quadrature
        gslx::speciesinfo
  gyselax::vlasov_gyselax
)

add_library("gyselax::fluidmoments_gyselax" ALIAS "fluidmoments_gyselax")
