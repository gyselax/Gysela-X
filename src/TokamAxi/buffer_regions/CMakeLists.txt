# SPDX-License-Identifier: MIT

add_library("buffer_regions_tokamaxi" STATIC
    krook_radial_buffer.cpp
)

target_include_directories("buffer_regions_tokamaxi"
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("buffer_regions_tokamaxi"
    PUBLIC
        DDC::core
        gyselax::geometry_tokamaxi
)

add_library("gyselax::buffer_regions_tokamaxi" ALIAS "buffer_regions_tokamaxi")