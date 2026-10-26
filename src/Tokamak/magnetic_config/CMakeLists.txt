# SPDX-License-Identifier: MIT

add_library("magnetconfig_tokamak" STATIC
    #magnetconfig_tokamak.cpp	
	#mapping_tokamak.cpp
	mesh_tokamak.cpp)
	

target_include_directories("magnetconfig_tokamak"
	PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("magnetconfig_tokamak"
	PUBLIC
        DDC::core
        gyselalibxx::data_types
		gyselalibxx::math_tools
		gyselax::math_tools
    	gyselax::io_helpers
		gyselax::geometry_tokamak
		gyselax::magnetconfig_tokamaxi
        #gyselax::math_tools_tokamak
)

add_library("gyselax::magnetconfig_tokamak" ALIAS "magnetconfig_tokamak")

