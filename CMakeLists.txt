## Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

cmake_minimum_required(VERSION 4.0)
project(nx_litert_plugin LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(NX_ENABLE_NATIVE_ARCH "Enable -march=native for target-specific SIMD (non-portable binaries)" OFF)
option(NX_ENABLE_LTO "Enable link-time optimization (IPO) for plugin and tbm targets in Release builds" ON)
option(NX_EMBED_OSNET_REID "Embed OSNet-x0.25 TFLite Re-ID weights into the plugin binary when present" ON)
set(NX_OSNET_MODEL_PATH "${CMAKE_CURRENT_LIST_DIR}/models/osnet_x0_25.tflite" CACHE FILEPATH "Path to OSNet-x0.25 .tflite weights to embed into the plugin binary")

include(FetchContent)

#--------------------------------------------------------------------------------------------------
# Locate or fetch Nx Server Plugin SDK into build/_deps.

set(NX_SDK_VERSION "6.1.3" CACHE STRING "Nx Server Plugin SDK version")
set(NX_SDK_BUILD "" CACHE STRING "Nx Server Plugin SDK build number (optional for known versions)")
if(NX_SDK_BUILD STREQUAL "")
    if(NX_SDK_VERSION STREQUAL "6.1.3")
        set(_nx_sdk_build "43301")
    else()
        message(FATAL_ERROR "Unknown build number for NX_SDK_VERSION='${NX_SDK_VERSION}'. Pass -DNX_SDK_BUILD=<build> or -DnxSdkDir=<path>.")
    endif()
else()
    set(_nx_sdk_build "${NX_SDK_BUILD}")
endif()

set(nxSdkDir "" CACHE PATH "Path to unpacked VMS Server Plugin SDK zip.")
if(nxSdkDir STREQUAL "" AND NOT "${metadataSdkDir}" STREQUAL "")
    set(nxSdkDir "${metadataSdkDir}" CACHE PATH "" FORCE)
endif()

if(nxSdkDir STREQUAL "")
    set(NX_SDK_URL
        "https://updates.networkoptix.com/metavms/${_nx_sdk_build}/sdk/metavms-server_plugin_sdk-${NX_SDK_VERSION}.${_nx_sdk_build}-universal.zip"
        CACHE STRING "URL for Nx Server Plugin SDK archive")
    FetchContent_Populate(
        nx_sdk_archive
        QUIET
        URL "${NX_SDK_URL}"
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        SOURCE_DIR "${FETCHCONTENT_BASE_DIR}/nx_sdk_archive-src"
        BINARY_DIR "${FETCHCONTENT_BASE_DIR}/nx_sdk_archive-build"
        SUBBUILD_DIR "${FETCHCONTENT_BASE_DIR}/nx_sdk_archive-subbuild"
    )
    set(nxSdkDir "${nx_sdk_archive_SOURCE_DIR}" CACHE PATH "" FORCE)
endif()

if(NOT EXISTS "${nxSdkDir}/src/nx/sdk" OR NOT EXISTS "${nxSdkDir}/nx_kit/src/nx/kit")
    message(FATAL_ERROR "Invalid nxSdkDir: '${nxSdkDir}'.")
endif()
message(STATUS "Using Nx Server Plugin SDK: ${nxSdkDir}")

#--------------------------------------------------------------------------------------------------
# System dependencies: libyuv.

find_path(LIBYUV_INCLUDE_DIR NAMES libyuv.h REQUIRED)
find_library(LIBYUV_LIBRARY NAMES yuv REQUIRED)
message(STATUS "Using libyuv: ${LIBYUV_LIBRARY} (include: ${LIBYUV_INCLUDE_DIR})")

#--------------------------------------------------------------------------------------------------
# LiteRT (TFLite v2.4.0 with XNNPACK, RUY, and ExternalDelegate for USB Coral EdgeTPU).

set(LITERT_VERSION "2.4.0" CACHE STRING "Version of LiteRT to build")
set(LITERT_TAG "v${LITERT_VERSION}" CACHE STRING "Git tag of LiteRT to build")
set(TFLITE_ENABLE_XNNPACK ON CACHE BOOL "" FORCE)
set(TFLITE_ENABLE_EXTERNAL_DELEGATE ON CACHE BOOL "" FORCE)
set(TFLITE_ENABLE_RUY ON CACHE BOOL "" FORCE)
set(TFLITE_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    litert
    GIT_REPOSITORY https://github.com/google-ai-edge/LiteRT.git
    GIT_TAG ${LITERT_TAG}
    GIT_SHALLOW ON
    GIT_SUBMODULES ""
    SOURCE_SUBDIR tflite
    EXCLUDE_FROM_ALL
)

# LiteRT's transitive dependencies (e.g., ruy) still call single-arg FetchContent_Populate().
set(_prev_cmp0169 "${CMAKE_POLICY_DEFAULT_CMP0169}")
set(CMAKE_POLICY_DEFAULT_CMP0169 OLD)
FetchContent_MakeAvailable(litert)
if(NOT _prev_cmp0169 STREQUAL "")
    set(CMAKE_POLICY_DEFAULT_CMP0169 "${_prev_cmp0169}")
else()
    unset(CMAKE_POLICY_DEFAULT_CMP0169)
endif()

#--------------------------------------------------------------------------------------------------
# LTO / IPO support.

if(NX_ENABLE_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT _nx_ipo_supported OUTPUT _nx_ipo_error)
    if(NOT _nx_ipo_supported)
        message(STATUS "IPO/LTO not supported: ${_nx_ipo_error}")
    endif()
else()
    set(_nx_ipo_supported OFF)
endif()

if(WIN32)
    set(API_IMPORT_MACRO "__declspec(dllimport)")
    set(API_EXPORT_MACRO "__declspec(dllexport)")
elseif(UNIX)
    set(API_IMPORT_MACRO "")
    set(API_EXPORT_MACRO "__attribute__((visibility(\"default\")))")
endif()

#--------------------------------------------------------------------------------------------------
# Define nx_kit and nx_sdk static libraries.

set(nxKitLibraryType "STATIC" CACHE STRING "" FORCE)
set(nxKitWithTests "NO" CACHE STRING "" FORCE)
add_subdirectory(${nxSdkDir}/nx_kit ${CMAKE_CURRENT_BINARY_DIR}/nx_kit)

set(SDK_SRC_DIR "${nxSdkDir}/src")
file(GLOB_RECURSE SDK_SRC CONFIGURE_DEPENDS
    "${SDK_SRC_DIR}/*.cpp"
    "${SDK_SRC_DIR}/*.c"
)
add_library(nx_sdk STATIC ${SDK_SRC})
target_include_directories(nx_sdk PUBLIC ${SDK_SRC_DIR})
target_link_libraries(nx_sdk PRIVATE nx_kit)
target_compile_definitions(nx_sdk PRIVATE NX_PLUGIN_API=${API_EXPORT_MACRO})

#--------------------------------------------------------------------------------------------------
# Define tbm (Tracking-by-Matching) static library, using libyuv.

set(TBM_SRC_DIR ${CMAKE_CURRENT_LIST_DIR}/src/tbm)
file(GLOB_RECURSE TBM_SRC CONFIGURE_DEPENDS
    "${TBM_SRC_DIR}/*.cpp"
    "${TBM_SRC_DIR}/*.c"
)
add_library(tbm STATIC ${TBM_SRC})
target_include_directories(tbm PUBLIC ${CMAKE_CURRENT_LIST_DIR}/src ${LIBYUV_INCLUDE_DIR})
target_link_libraries(tbm PUBLIC ${LIBYUV_LIBRARY})

#--------------------------------------------------------------------------------------------------
# Define nx_litert_plugin shared library.

set(PLUGIN_SRC_DIR ${CMAKE_CURRENT_LIST_DIR}/src)
file(GLOB_RECURSE PLUGIN_LIB_SRC CONFIGURE_DEPENDS
    "${PLUGIN_SRC_DIR}/lib/*.cpp"
    "${PLUGIN_SRC_DIR}/lib/*.c"
)
file(GLOB_RECURSE PLUGIN_SRC CONFIGURE_DEPENDS
    "${PLUGIN_SRC_DIR}/plugin/*.cpp"
    "${PLUGIN_SRC_DIR}/plugin/*.c"
)

add_library(nx_litert_plugin SHARED
    ${PLUGIN_LIB_SRC}
    ${PLUGIN_SRC}
)

if(NX_EMBED_OSNET_REID AND EXISTS "${NX_OSNET_MODEL_PATH}")
    set(_osnet_cpp "${CMAKE_CURRENT_BINARY_DIR}/generated/osnet_model_data.cpp")
    add_custom_command(
        OUTPUT "${_osnet_cpp}"
        COMMAND "${CMAKE_COMMAND}"
            "-DINPUT_FILE=${NX_OSNET_MODEL_PATH}"
            "-DOUTPUT_FILE=${_osnet_cpp}"
            -P "${CMAKE_CURRENT_LIST_DIR}/cmake/embed_binary.cmake"
        DEPENDS "${NX_OSNET_MODEL_PATH}" "${CMAKE_CURRENT_LIST_DIR}/cmake/embed_binary.cmake"
        COMMENT "Embedding OSNet-x0.25 Re-ID weights into plugin binary"
        VERBATIM
    )
    target_sources(nx_litert_plugin PRIVATE "${_osnet_cpp}")
    target_compile_definitions(nx_litert_plugin PRIVATE NX_HAS_EMBEDDED_OSNET=1)
    message(STATUS "OSNet-x0.25 Re-ID embedding ENABLED: ${NX_OSNET_MODEL_PATH}")
elseif(NX_EMBED_OSNET_REID)
    message(STATUS "OSNet-x0.25 Re-ID weights not found at '${NX_OSNET_MODEL_PATH}'; building without embedded Re-ID (place model there or set -DNX_OSNET_MODEL_PATH=<path>).")
endif()

target_include_directories(nx_litert_plugin PRIVATE
    ${PLUGIN_SRC_DIR}
    ${litert_SOURCE_DIR}
    ${litert_BINARY_DIR}/flatbuffers/include
)

target_link_libraries(nx_litert_plugin PRIVATE
    nx_kit
    nx_sdk
    tensorflow-lite
    tbm
    ${CMAKE_DL_LIBS}
)

foreach(_target nx_kit nx_sdk tbm nx_litert_plugin)
    set_target_properties(${_target} PROPERTIES
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
    if(UNIX)
        target_compile_options(${_target} PRIVATE
            $<$<CONFIG:Release>:-ffunction-sections -fdata-sections>
        )
    endif()
endforeach()

set_target_properties(nx_litert_plugin PROPERTIES
    SKIP_BUILD_RPATH ON
    BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "$ORIGIN"
)

foreach(_target tbm nx_litert_plugin)
    if(UNIX)
        target_compile_options(${_target} PRIVATE
            $<$<CONFIG:Release>:-fno-math-errno>
        )
        if(NX_ENABLE_NATIVE_ARCH)
            target_compile_options(${_target} PRIVATE
                $<$<CONFIG:Release>:-march=native>
            )
        endif()
    endif()
    if(_nx_ipo_supported)
        set_property(TARGET ${_target} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    endif()
endforeach()

if(UNIX AND NOT APPLE)
    set(_nx_version_script "${CMAKE_CURRENT_BINARY_DIR}/nx_litert_plugin.map")
    file(WRITE "${_nx_version_script}"
        "{\n"
        "  global:\n"
        "    createNxPlugin;\n"
        "    nxLibContext;\n"
        "    nxSdkVersion;\n"
        "    nxSetUnitTestOptions;\n"
        "  local:\n"
        "    *;\n"
        "};\n"
    )
    target_link_options(nx_litert_plugin PRIVATE
        -Wl,--no-undefined
        -Wl,--disable-new-dtags
        "-Wl,--version-script=${_nx_version_script}"
        $<$<CONFIG:Release>:-Wl,--gc-sections>
    )
    set_property(TARGET nx_litert_plugin APPEND PROPERTY LINK_DEPENDS "${_nx_version_script}")
endif()

target_compile_definitions(nx_litert_plugin
    PRIVATE NX_PLUGIN_API=${API_EXPORT_MACRO}
    INTERFACE NX_PLUGIN_API=${API_IMPORT_MACRO}
)

#--------------------------------------------------------------------------------------------------
# Build distribution zip.

set(distrib_name nx_litert_plugin)
set(distrib_dir "${CMAKE_CURRENT_BINARY_DIR}/${distrib_name}")
set(zip_file "${CMAKE_CURRENT_BINARY_DIR}/${distrib_name}.zip")

add_custom_command(OUTPUT "${zip_file}"
    COMMAND "${CMAKE_COMMAND}" -E remove_directory "${distrib_dir}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${distrib_dir}"
    COMMAND "${CMAKE_COMMAND}" -E copy "$<TARGET_FILE:nx_litert_plugin>" "${distrib_dir}"
    COMMAND "${CMAKE_COMMAND}" -E tar cvf "${zip_file}" --format=zip "${distrib_name}"
    COMMAND "${CMAKE_COMMAND}" -E remove_directory "${distrib_dir}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    DEPENDS nx_litert_plugin
    VERBATIM
)

add_custom_target(nx_litert_plugin_zip ALL DEPENDS ${zip_file})
