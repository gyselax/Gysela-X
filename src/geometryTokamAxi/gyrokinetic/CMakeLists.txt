# SPDX-License-Identifier: MIT

add_library("bstar_tokamaxi" STATIC
    BstareqB.cpp
    BstarTokamAxi.cpp
)

target_include_directories("bstar_tokamaxi"
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("bstar_tokamaxi"
    PUBLIC
        DDC::core
        gslx::speciesinfo
        gyselax::geometry_tokamaxi
)

add_library("gyselax::bstar_tokamaxi" ALIAS "bstar_tokamaxi")
