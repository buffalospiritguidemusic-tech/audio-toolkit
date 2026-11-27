cmake_minimum_required(VERSION 3.22)
project(AudioToolkitPlugins VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ==============================================================================
# 1. Native Zero-Dependency 64-Bit CLAP & VST3 Targets (Fast Direct Build)
# ==============================================================================
add_library(AudioToolkitStudio_CLAP SHARED clap/audiotoolkit_clap.cpp)
target_compile_definitions(AudioToolkitStudio_CLAP PRIVATE AUDIOTOOLKIT_LITE=0)
set_target_properties(AudioToolkitStudio_CLAP PROPERTIES
    PREFIX ""
    OUTPUT_NAME "AudioToolkitStudio"
    SUFFIX ".clap"
)

add_library(AudioToolkitStudio_Lite_CLAP SHARED clap/audiotoolkit_clap.cpp)
target_compile_definitions(AudioToolkitStudio_Lite_CLAP PRIVATE AUDIOTOOLKIT_LITE=1)
set_target_properties(AudioToolkitStudio_Lite_CLAP PROPERTIES
    PREFIX ""
    OUTPUT_NAME "AudioToolkitStudio_Lite"
    SUFFIX ".clap"
)

add_library(AudioToolkitStudio_VST3 SHARED vst3/audiotoolkit_vst3.cpp)
target_compile_definitions(AudioToolkitStudio_VST3 PRIVATE AUDIOTOOLKIT_LITE=0)
set_target_properties(AudioToolkitStudio_VST3 PROPERTIES
    PREFIX ""
    OUTPUT_NAME "AudioToolkitStudio"
)

add_library(AudioToolkitStudio_Lite_VST3 SHARED vst3/audiotoolkit_vst3.cpp)
target_compile_definitions(AudioToolkitStudio_Lite_VST3 PRIVATE AUDIOTOOLKIT_LITE=1)
set_target_properties(AudioToolkitStudio_Lite_VST3 PROPERTIES
    PREFIX ""
    OUTPUT_NAME "AudioToolkitStudio_Lite"
)

# ==============================================================================
# 2. Optional Multi-DAW JUCE 8 + clap-juce-extensions Build
#    Targets: CLAP, VST3 (64-bit), AU (macOS Logic Pro), AAX (Avid Pro Tools), Standalone
#    Enable with: cmake -B build -DAUDIOTOOLKIT_BUILD_JUCE_ALL_FORMATS=ON
# ==============================================================================
option(AUDIOTOOLKIT_BUILD_JUCE_ALL_FORMATS "Fetch JUCE 8 & clap-juce-extensions to build AU (Logic), AAX (Pro Tools), VST3 & CLAP" OFF)

if(AUDIOTOOLKIT_BUILD_JUCE_ALL_FORMATS)
    include(FetchContent)
    FetchContent_Declare(
        JUCE
        GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
        GIT_TAG        8.0.4
    )
    FetchContent_MakeAvailable(JUCE)

    set(PLUGIN_FORMATS VST3 Standalone)
    if(APPLE)
        list(APPEND PLUGIN_FORMATS AU) # Logic Pro Audio Unit v2/v3
    endif()
    if(DEFINED AAX_SDK_PATH)
        juce_set_aax_sdk_path("${AAX_SDK_PATH}")
        list(APPEND PLUGIN_FORMATS AAX) # Avid Pro Tools 64-bit AAX Native
    endif()
endif()
