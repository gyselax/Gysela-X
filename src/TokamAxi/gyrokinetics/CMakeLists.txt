# SPDX-License-Identifier: MIT

add_library("gyrokinetics_tokamaxi" STATIC gradient_gyro.cpp)

target_include_directories("gyrokinetics_tokamaxi"
    INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("gyrokinetics_tokamaxi"
    PUBLIC
    DDC::core
    gyselalibxx::gyroaverage
    gyselalibxx::speciesinfo
    gyselalibxx::utils
    gyselax::geometry_tokamaxi
)

add_library("gyselax::gyrokinetics_tokamaxi" ALIAS "gyrokinetics_tokamaxi")
