# SPDX-License-Identifier: MIT

add_library("diagnostics_gyselax" INTERFACE
)

target_include_directories("diagnostics_gyselax"
    INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries("diagnostics_gyselax"
    INTERFACE
    DDC::core
    gyselalibxx::speciesinfo
    gyselax::timers_gyselax
)

add_library("gyselax::diagnostics_gyselax" ALIAS "diagnostics_gyselax")
