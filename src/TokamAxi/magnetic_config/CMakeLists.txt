# SPDX-License-Identifier: MIT

add_library("magnetconfig_tokamaxi" STATIC
	magnetconfig_tokamaxi.cpp	
	mapping_tokamaxi.cpp
	mesh_tokamaxi.cpp)
	

target_include_directories("magnetconfig_tokamaxi"
	PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("magnetconfig_tokamaxi"
	PUBLIC
        DDC::core
        gyselalibxx::data_types
		gyselalibxx::math_tools
		gyselax::geometry_tokamaxi
		gyselax::math_tools
		gyselax::math_tools_tokamaxi
    	gyselax::io_helpers
)

add_library("gyselax::magnetconfig_tokamaxi" ALIAS "magnetconfig_tokamaxi")

