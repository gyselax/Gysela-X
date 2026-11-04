# SPDX-License-Identifier: MIT

add_library("geometry_collisions_tokamaxi" INTERFACE)

target_sources("geometry_collisions_tokamaxi"
    INTERFACE
        FILE_SET HEADERS
            FILES
                collision_configuration.hpp
)

target_link_libraries("geometry_collisions_tokamaxi"
    INTERFACE
        gyselalibxx::collisions
        gyselax::geometry_tokamaxi
)

add_library("gyselax::geometry_collisions_tokamaxi" ALIAS "geometry_collisions_tokamaxi")
