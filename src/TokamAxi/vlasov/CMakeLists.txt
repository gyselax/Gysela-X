# SPDX-License-Identifier: MIT

add_library("vlasov_tokamaxi" STATIC
	vpartor2dvpar_splittor2d_vlasovsolver.cpp
	vpartor2dvpar_vlasovsolver.cpp
	vpartor2dvpar_vlasovsolver_pseudo_physical.cpp
	)

target_include_directories("vlasov_tokamaxi"
	PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("vlasov_tokamaxi"
    PUBLIC
	DDC::core
	gslx::advection
	gslx::data_types
	gslx::coord_transformations
	gslx::speciesinfo
	gslx::timestepper
	gslx::utils
	gyselax::coord_transformations_gyselax
	gyselax::coord_transformations_tokamaxi
	gyselax::geometry_tokamaxi
	gyselax::vlasov_gyselax
)

add_library("gyselax::vlasov_tokamaxi" ALIAS "vlasov_tokamaxi")
