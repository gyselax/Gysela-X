# SPDX-License-Identifier: MIT

add_library("collisions_tokamak" INTERFACE)

target_include_directories("collisions_tokamak"
    INTERFACE
        "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("collisions_tokamak"
    INTERFACE
        gyselalibxx::collisions
)

add_library("gyselax::collisions_tokamak" ALIAS "collisions_tokamak")
