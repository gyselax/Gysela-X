# SPDX-License-Identifier: MIT

add_library("gyrokinetic" INTERFACE)

target_include_directories("gyrokinetic"
		INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("gyrokinetic"
	INTERFACE
        DDC::core
        gyselalibxx::speciesinfo
        gyselax::geometry_tokamaxi
)

add_library("gyselax::gyrokinetic" ALIAS "gyrokinetic")
