# SPDX-License-Identifier: MIT

add_library("geometry_collisions_tokamaxi" INTERFACE)

target_include_directories("geometry_collisions_tokamaxi"
    INTERFACE
        "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("geometry_collisions_tokamaxi"
    INTERFACE
        gslx::collisions
)

add_library("gyselax::geometry_collisions_tokamaxi" ALIAS "geometry_collisions_tokamaxi")
