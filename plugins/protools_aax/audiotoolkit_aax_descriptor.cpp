/*
 * plugins/protools_aax/audiotoolkit_aax_descriptor.cpp
 * ────────────────────────────────────────────────────
 * Avid Pro Tools 64-Bit AAX Native (`AudioToolkitStudio.aaxplugin` & `AudioToolkitStudio_Lite.aaxplugin`)
 * Effect Descriptor, Page Table & 8-Macro Parameter Mapping for Pro Tools Ultimate / Studio.
 *
 * Manufacturer ID : 'BSGm' (Buffalo Spirit Guide Music)
 * Product ID (Full): 'ATkF'
 * Product ID (Lite): 'ATkL'
 */
#include <cmath>
#include <cstdint>

extern "C" {

struct AAX_PluginSpec {
    const char *plugin_name;
    const char *short_name;
    uint32_t manufacturer_id;
    uint32_t product_id;
    uint32_t plug_id_native_stereo;
    uint32_t num_macros;
};

static const AAX_PluginSpec kAudioToolkitAAX_Full = {
    "AudioToolkit Studio (OpenVINO, Song DNA & Voice Cloner)",
    "ATkStudio",
    0x4253476D, // 'BSGm'
    0x41546B46, // 'ATkF'
    0x41545354, // 'ATST'
    8
};

static const AAX_PluginSpec kAudioToolkitAAX_Lite = {
    "AudioToolkit Lite (8-Macro Stem & Song DNA Rack)",
    "ATkLite",
    0x4253476D, // 'BSGm'
    0x41546B4C, // 'ATkL'
    0x41544C54, // 'ATLT'
    8
};

__attribute__((visibility("default"))) const AAX_PluginSpec *GetAudioToolkitAAXSpec(int is_lite) {
    return is_lite ? &kAudioToolkitAAX_Lite : &kAudioToolkitAAX_Full;
}

} // extern "C"
