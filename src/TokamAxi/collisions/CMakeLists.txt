# SPDX-License-Identifier: MIT

add_library("collisions_tokamaxi" INTERFACE)

target_sources("collisions_tokamaxi"
    INTERFACE
        FILE_SET HEADERS
            FILES
                collision_configuration.hpp
)

target_link_libraries("collisions_tokamaxi"
    INTERFACE
        gyselalibxx::collisions
        gyselax::geometry_tokamaxi
)

add_library("gyselax::collisions_tokamaxi" ALIAS "collisions_tokamaxi")
