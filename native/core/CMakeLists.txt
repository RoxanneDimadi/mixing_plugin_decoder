cmake_minimum_required(VERSION 3.22)
project(mpd_native_core VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(mpd_core INTERFACE)
target_include_directories(mpd_core INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

option(MPD_CORE_BUILD_TESTS "Build Catch2 tests for mpd_core" ON)

if(MPD_CORE_BUILD_TESTS)
    include(FetchContent)
    FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG v3.5.4
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(Catch2)

    add_executable(mpd_core_tests
        tests/test_normalize.cpp
        tests/test_json_protocol.cpp
        tests/test_song_split.cpp
        tests/test_wav_header.cpp
        tests/test_env_paths.cpp
        tests/test_bridge_simulate.cpp
        tests/test_non_identifiable.cpp
        tests/test_plugin_state.cpp
        tests/test_shell_quote.cpp
    )
    target_link_libraries(mpd_core_tests PRIVATE mpd_core Catch2::Catch2WithMain)

    include(CTest)
    enable_testing()
    add_test(NAME mpd_core_tests COMMAND mpd_core_tests)

    # Help IDEs / CI discover Catch2 cases when the package provides the helper.
    list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
    include(Catch OPTIONAL)
    if(COMMAND catch_discover_tests)
        catch_discover_tests(mpd_core_tests)
    endif()
endif()
