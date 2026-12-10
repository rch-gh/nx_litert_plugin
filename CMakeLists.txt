## Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

cmake_minimum_required(VERSION 4.0)
project(nx_litert_plugin LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(FetchContent)

if(POLICY CMP0169)
    set(CMAKE_POLICY_DEFAULT_CMP0169 OLD)
    cmake_policy(SET CMP0169 OLD)
endif()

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
    FetchContent_Declare(
        nx_sdk_archive
        URL "${NX_SDK_URL}"
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_GetProperties(nx_sdk_archive)
    if(NOT nx_sdk_archive_POPULATED)
        FetchContent_Populate(nx_sdk_archive)
    endif()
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

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -funsafe-math-optimizations")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -funsafe-math-optimizations")

FetchContent_Declare(
    litert
    GIT_REPOSITORY https://github.com/google-ai-edge/LiteRT.git
    GIT_TAG ${LITERT_TAG}
    GIT_SHALLOW ON
    GIT_SUBMODULES ""
    SOURCE_SUBDIR tflite
    EXCLUDE_FROM_ALL
)

FetchContent_MakeAvailable(litert)

#--------------------------------------------------------------------------------------------------
# RPATH and symbol visibility.

if(UNIX)
    string(APPEND CMAKE_SHARED_LINKER_FLAGS " -Wl,--disable-new-dtags")
    string(APPEND CMAKE_EXE_LINKER_FLAGS " -Wl,--disable-new-dtags")
endif()
set(CMAKE_SKIP_BUILD_RPATH ON)
set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
set(CMAKE_INSTALL_RPATH "$ORIGIN")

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
file(GLOB_RECURSE SDK_SRC "${SDK_SRC_DIR}/*")
add_library(nx_sdk STATIC ${SDK_SRC})
target_include_directories(nx_sdk PUBLIC ${SDK_SRC_DIR})
target_link_libraries(nx_sdk PRIVATE nx_kit)
target_compile_definitions(nx_sdk PRIVATE NX_PLUGIN_API=${API_EXPORT_MACRO})

#--------------------------------------------------------------------------------------------------
# Define tbm (Tracking-by-Matching) static library, using libyuv.

set(TBM_SRC_DIR ${CMAKE_CURRENT_LIST_DIR}/src/tbm)
file(GLOB_RECURSE TBM_SRC CONFIGURE_DEPENDS ${TBM_SRC_DIR}/*)
add_library(tbm STATIC ${TBM_SRC})
target_include_directories(tbm PUBLIC ${CMAKE_CURRENT_LIST_DIR}/src ${LIBYUV_INCLUDE_DIR})
target_link_libraries(tbm PUBLIC ${LIBYUV_LIBRARY})

#--------------------------------------------------------------------------------------------------
# Define nx_litert_plugin shared library.

set(PLUGIN_SRC_DIR ${CMAKE_CURRENT_LIST_DIR}/src)
file(GLOB_RECURSE PLUGIN_LIB_SRC CONFIGURE_DEPENDS ${PLUGIN_SRC_DIR}/lib/*)
file(GLOB_RECURSE PLUGIN_SRC CONFIGURE_DEPENDS ${PLUGIN_SRC_DIR}/plugin/*)

add_library(nx_litert_plugin SHARED
    ${PLUGIN_LIB_SRC}
    ${PLUGIN_SRC}
)

target_include_directories(nx_litert_plugin PRIVATE
    ${PLUGIN_SRC_DIR}
    ${LIBYUV_INCLUDE_DIR}
    ${litert_SOURCE_DIR}
    ${litert_BINARY_DIR}/flatbuffers/include
)

target_link_libraries(nx_litert_plugin PRIVATE
    nx_kit
    nx_sdk
    tensorflow-lite
    tbm
    ${LIBYUV_LIBRARY}
    ${CMAKE_DL_LIBS}
)

if(UNIX)
    target_link_options(nx_litert_plugin PRIVATE -Wl,--no-undefined)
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
    COMMAND "${CMAKE_COMMAND}" -E tar cvf "${zip_file}" --format=zip "${distrib_dir}"
    COMMAND "${CMAKE_COMMAND}" -E remove_directory "${distrib_dir}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    DEPENDS nx_litert_plugin
    VERBATIM
)

add_custom_target(nx_litert_plugin_zip ALL DEPENDS ${zip_file})
