# SPDX-License-Identifier: MIT

add_library("math_tools_gyselax" INTERFACE)
	

target_include_directories("math_tools_gyselax"
	INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("math_tools_gyselax"
	INTERFACE
        DDC::core
        gyselalibxx::data_types
        gyselalibxx::math_tools
        gyselax::geometry_gyselax
)

add_library("gyselax::math_tools" ALIAS "math_tools_gyselax")

