# SPDX-License-Identifier: MIT

add_library("mapping_tokamaxi" INTERFACE)

target_include_directories("mapping_tokamaxi"
    INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("mapping_tokamaxi"
    INTERFACE
        DDC::core
        gslx::coord_transformations
        gslx::data_types
        gslx::math_tools
        gslx::utils
)

add_library("gyselax::mapping_tokamaxi" ALIAS "mapping_tokamaxi")

