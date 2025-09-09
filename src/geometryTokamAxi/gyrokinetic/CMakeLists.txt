# SPDX-License-Identifier: MIT

add_library("gyrokinetic_tokamaxi" STATIC
    BstareqB.cpp
    BstarTokamAxi.cpp
)

target_include_directories("gyrokinetic_tokamaxi"
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("gyrokinetic_tokamaxi"
    PUBLIC
        DDC::core
        gslx::speciesinfo
        gyselax::geometry_tokamaxi
)

add_library("gyselax::gyrokinetic_tokamaxi" ALIAS "gyrokinetic_tokamaxi")
