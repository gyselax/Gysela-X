# SPDX-License-Identifier: MIT

add_library("collisions_tokamaxi" INTERFACE)

target_include_directories("collisions_tokamaxi"
    INTERFACE
        "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("collisions_tokamaxi"
    INTERFACE
        gyselalibxx::collisions
)

add_library("gyselax::collisions_tokamaxi" ALIAS "collisions_tokamaxi")
