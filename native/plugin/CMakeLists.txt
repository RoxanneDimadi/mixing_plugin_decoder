cmake_minimum_required(VERSION 3.22)
# JUCE (and juceaide) pull in C sources; Ninja needs C enabled at the top level
# or generate fails with missing CMAKE_C_COMPILE_OBJECT.
project(MixingPluginDecoderVST VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(MPD_FETCH_JUCE "Fetch JUCE via FetchContent to build the VST3 UI" ON)
option(MPD_BUILD_VST3 "Build VST3/Standalone plugin targets" ON)

# Keep core tests off when nested under the plugin build; Windows CI builds core separately.
set(MPD_CORE_BUILD_TESTS OFF CACHE BOOL "Build Catch2 tests for mpd_core" FORCE)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../core ${CMAKE_BINARY_DIR}/mpd_core)

if(MPD_BUILD_VST3 AND MPD_FETCH_JUCE)
    include(FetchContent)
    # Pin JUCE 8.0.6; CI caches the FetchContent download when possible.
    FetchContent_Declare(
        JUCE
        GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
        GIT_TAG 8.0.6
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(JUCE)

    juce_add_plugin(MixingPluginDecoder
        COMPANY_NAME "MixingPluginDecoder"
        PLUGIN_MANUFACTURER_CODE Mpdr
        PLUGIN_CODE Mpde
        FORMATS VST3 Standalone
        PRODUCT_NAME "Mixing Plugin Decoder"
        VERSION ${PROJECT_VERSION}
        BUNDLE_ID "com.mixingplugindecoder.estimator"
        IS_SYNTH FALSE
        NEEDS_MIDI_INPUT FALSE
        NEEDS_MIDI_OUTPUT FALSE
        IS_MIDI_EFFECT FALSE
        EDITOR_WANTS_KEYBOARD_FOCUS TRUE
        COPY_PLUGIN_AFTER_BUILD FALSE
        NEEDS_WEB_BROWSER FALSE
        NEEDS_CURL FALSE
        VST3_CATEGORIES Fx Analyzer
    )

    target_sources(MixingPluginDecoder
        PRIVATE
            Source/PluginProcessor.cpp
            Source/PluginEditor.cpp
            Source/LookAndFeel_MPD.cpp
    )

    target_include_directories(MixingPluginDecoder
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/../core/include
            ${CMAKE_CURRENT_SOURCE_DIR}/Source
    )

    target_compile_definitions(MixingPluginDecoder
        PUBLIC
            JUCE_WEB_BROWSER=0
            JUCE_USE_CURL=0
            JUCE_VST3_CAN_REPLACE_VST2=0
            JUCE_DISPLAY_SPLASH_SCREEN=0
            MPD_PLUGIN_VERSION="${PROJECT_VERSION}"
    )

    target_link_libraries(MixingPluginDecoder
        PRIVATE
            mpd_core
            juce::juce_audio_utils
            juce::juce_dsp
        PUBLIC
            juce::juce_recommended_config_flags
            juce::juce_recommended_lto_flags
            juce::juce_recommended_warning_flags
    )
endif()
