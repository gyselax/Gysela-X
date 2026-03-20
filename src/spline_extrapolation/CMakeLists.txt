# SPDX-License-Identifier: MIT

add_library(spline_extrapolation INTERFACE)

target_include_directories(spline_extrapolation
    INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(spline_extrapolation
    INTERFACE
        DDC::core
        gslx::utils
        gyselax::geometry_tokamaxi
)

add_library(gyselax::spline_extrapolation ALIAS spline_extrapolation)

