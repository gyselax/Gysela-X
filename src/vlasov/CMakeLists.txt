# SPDX-License-Identifier: MIT

add_library(vlasov_gyselax INTERFACE)
target_include_directories(vlasov_gyselax
    INTERFACE
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
)
target_link_libraries(vlasov_gyselax INTERFACE
    DDC::core
    gyselalibxx::data_types
    gyselalibxx::speciesinfo
	gyselalibxx::utils
	gyselax::coord_transformations_tokamaxi
	gyselax::coord_transformations_gyselax
	gyselax::gyrokinetic
)
add_library(gyselax::vlasov_gyselax ALIAS vlasov_gyselax)

