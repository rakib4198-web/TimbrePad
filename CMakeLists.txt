cmake_minimum_required(VERSION 3.22)
project(TimbrePad VERSION 0.1.0)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
include(FetchContent)
FetchContent_Declare(JUCE GIT_REPOSITORY https://github.com/juce-framework/JUCE.git GIT_TAG 8.0.4)
FetchContent_MakeAvailable(JUCE)
juce_add_plugin(TimbrePad PRODUCT_NAME "TimbrePad" COMPANY_NAME "Rakib Rafi Music" FORMATS VST3 Standalone
  PLUGIN_MANUFACTURER_CODE Tmbr PLUGIN_CODE Tpd1 NEEDS_MIDI_INPUT TRUE
  MICROPHONE_PERMISSION_ENABLED TRUE VST3_CATEGORIES Fx)
target_sources(TimbrePad PRIVATE Source/Plugin.cpp)
target_compile_definitions(TimbrePad PUBLIC JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0)
target_link_libraries(TimbrePad PRIVATE juce::juce_audio_utils juce::juce_dsp
  PUBLIC juce::juce_recommended_config_flags)
