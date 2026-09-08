# SPDX-License-Identifier: MIT

add_library(spline_helpers INTERFACE)

target_include_directories(spline_helpers
    INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(spline_helpers
    INTERFACE
        DDC::core
        gyselalibxx::utils
        gyselax::geometry_tokamaxi
)

add_library(gyselax::spline_helpers ALIAS spline_helpers)

