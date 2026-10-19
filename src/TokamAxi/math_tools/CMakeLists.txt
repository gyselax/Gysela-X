# SPDX-License-Identifier: MIT

add_library("math_tools_tokamaxi" STATIC
	curl_tokamaxi.cpp	
	divergence_tokamaxi.cpp)
	

target_include_directories("math_tools_tokamaxi"
	PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("math_tools_tokamaxi"
	PUBLIC
        DDC::core
        gyselalibxx::data_types
	gyselalibxx::math_tools
	gyselax::geometry_tokamaxi
)

add_library("gyselax::math_tools_tokamaxi" ALIAS "math_tools_tokamaxi")

