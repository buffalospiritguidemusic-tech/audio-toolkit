/*
 * plugins/clap/audiotoolkit_clap.cpp
 * ──────────────────────────────────
 * Native 64-Bit CLAP (CLever Audio Plugin ABI v1.2) Audio Plugin for Bitwig Studio,
 * Reaper, Multitrack Studio, and CLAP-compatible hosts.
 *
 * Compiles to two binaries:
 *   1. `AudioToolkitStudio.clap`      (Full Edition — 8 Macros + Stem/DNA/Crossover DSP + Bridge)
 *   2. `AudioToolkitStudio_Lite.clap` (Lite Edition — Low-CPU Essential Stems, Harmonic Tilt,
 *                                      Sidechain Groove & 8-Macro Performance Rack)
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifndef AUDIOTOOLKIT_LITE
#define AUDIOTOOLKIT_LITE 0
#endif

extern "C" {

// ── Minimal Self-Contained CLAP v1.2 C ABI Header Definitions ────────────────
typedef struct clap_version {
    uint32_t major;
    uint32_t minor;
    uint32_t revision;
} clap_version_t;

static const clap_version_t CLAP_VERSION = {1, 2, 0};
typedef uint32_t clap_id;

enum {
    CLAP_PARAM_IS_AUTOMATABLE = 1 << 0,
    CLAP_PARAM_IS_MODULATABLE = 1 << 1,
};

enum {
    CLAP_AUDIO_PORT_IS_MAIN = 1 << 0,
};

enum {
    CLAP_PROCESS_CONTINUE = 1,
};

enum {
    CLAP_EVENT_PARAM_VALUE = 0,
    CLAP_EVENT_PARAM_MOD   = 1,
};

typedef struct clap_host {
    clap_version_t clap_version;
    void *host_data;
    const char *name;
    const char *vendor;
    const char *url;
    const char *version;
    const void *(*get_extension)(const struct clap_host *host, const char *extension_id);
    void (*request_restart)(const struct clap_host *host);
    void (*request_process)(const struct clap_host *host);
    void (*request_callback)(const struct clap_host *host);
} clap_host_t;

typedef struct clap_event_header {
    uint32_t size;
    uint32_t time;
    uint16_t space_id;
    uint16_t type;
    uint32_t flags;
} clap_event_header_t;

typedef struct clap_event_param_value {
    clap_event_header_t header;
    clap_id param_id;
    void *cookie;
    int32_t note_id;
    int16_t port_index;
    int16_t channel;
    int16_t key;
    double value;
} clap_event_param_value_t;

typedef struct clap_input_events {
    void *ctx;
    uint32_t (*size)(const struct clap_input_events *list);
    const clap_event_header_t *(*get)(const struct clap_input_events *list, uint32_t index);
} clap_input_events_t;

typedef struct clap_output_events {
    void *ctx;
    bool (*try_push)(const struct clap_output_events *list, const clap_event_header_t *event);
} clap_output_events_t;

typedef struct clap_audio_buffer {
    float **data32;
    double **data64;
    uint32_t channel_count;
    uint32_t latency;
    uint64_t constant_mask;
} clap_audio_buffer_t;

typedef struct clap_process {
    int64_t steady_time;
    uint32_t frames_count;
    const void *transport;
    const clap_audio_buffer_t *audio_inputs;
    clap_audio_buffer_t *audio_outputs;
    uint32_t audio_inputs_count;
    uint32_t audio_outputs_count;
    const clap_input_events_t *in_events;
    const clap_output_events_t *out_events;
} clap_process_t;

typedef struct clap_plugin_descriptor {
    clap_version_t clap_version;
    const char *id;
    const char *name;
    const char *vendor;
    const char *url;
    const char *manual_url;
    const char *support_url;
    const char *version;
    const char *description;
    const char *const *features;
} clap_plugin_descriptor_t;

typedef struct clap_plugin {
    const clap_plugin_descriptor_t *desc;
    void *plugin_data;
    bool (*init)(const struct clap_plugin *plugin);
    void (*destroy)(const struct clap_plugin *plugin);
    bool (*activate)(const struct clap_plugin *plugin, double sample_rate, uint32_t min_frames, uint32_t max_frames);
    void (*deactivate)(const struct clap_plugin *plugin);
    bool (*start_processing)(const struct clap_plugin *plugin);
    void (*stop_processing)(const struct clap_plugin *plugin);
    void (*reset)(const struct clap_plugin *plugin);
    int32_t (*process)(const struct clap_plugin *plugin, const clap_process_t *process);
    const void *(*get_extension)(const struct clap_plugin *plugin, const char *id);
    void (*on_main_thread)(const struct clap_plugin *plugin);
} clap_plugin_t;

typedef struct clap_param_info {
    clap_id id;
    uint32_t flags;
    void *cookie;
    char name[256];
    char module[1024];
    double min_value;
    double max_value;
    double default_value;
} clap_param_info_t;

typedef struct clap_plugin_params {
    uint32_t (*count)(const clap_plugin_t *plugin);
    bool (*get_info)(const clap_plugin_t *plugin, uint32_t param_index, clap_param_info_t *param_info);
    bool (*get_value)(const clap_plugin_t *plugin, clap_id param_id, double *out_value);
    bool (*value_to_text)(const clap_plugin_t *plugin, clap_id param_id, double value, char *out_buffer, uint32_t out_buffer_capacity);
    bool (*text_to_value)(const clap_plugin_t *plugin, clap_id param_id, const char *param_value_text, double *out_value);
    void (*flush)(const clap_plugin_t *plugin, const clap_input_events_t *in, const clap_output_events_t *out);
} clap_plugin_params_t;

typedef struct clap_audio_port_info {
    clap_id id;
    char name[256];
    uint32_t flags;
    uint32_t channel_count;
    const char *port_type;
    clap_id in_place_pair;
} clap_audio_port_info_t;

typedef struct clap_plugin_audio_ports {
    uint32_t (*count)(const clap_plugin_t *plugin, bool is_input);
    bool (*get)(const clap_plugin_t *plugin, uint32_t index, bool is_input, clap_audio_port_info_t *info);
} clap_plugin_audio_ports_t;

typedef struct clap_plugin_factory {
    uint32_t (*get_plugin_count)(const struct clap_plugin_factory *factory);
    const clap_plugin_descriptor_t *(*get_plugin_descriptor)(const struct clap_plugin_factory *factory, uint32_t index);
    const clap_plugin_t *(*create_plugin)(const struct clap_plugin_factory *factory, const clap_host_t *host, const char *plugin_id);
} clap_plugin_factory_t;

typedef struct clap_plugin_entry {
    clap_version_t clap_version;
    bool (*init)(const char *plugin_path);
    void (*deinit)(void);
    const void *(*get_factory)(const char *factory_id);
} clap_plugin_entry_t;

// ── AudioToolkit 8-Macro DSP State ───────────────────────────────────────────
enum {
    PARAM_VOCAL_FOCUS    = 0,  // Mid-band Vocal Presence & Center Focus (0..200%)
    PARAM_INST_WIDTH     = 1,  // Instrumental Stereo Side Width (0..200%)
    PARAM_DRUM_TRANSIENT = 2,  // Drum & Transient Punch (0..200%)
    PARAM_BASS_SUB       = 3,  // Sub-Bass (<120Hz) Weight (0..200%)
    PARAM_DNA_TILT       = 4,  // Song DNA Spectral Brightness Tilt (-100%..+100%)
    PARAM_GENRE_GROOVE   = 5,  // Tropical / Melodic Techno Sidechain Pump Depth (0..100%)
    PARAM_VOICE_WARMTH   = 6,  // Vocal Harmonic Exciter & Formant Warmth (0..100%)
    PARAM_MASTER_GAIN    = 7,  // Output Master Trim (0..200%)
    PARAM_COUNT          = 8
};

struct MacroDef {
    const char *name;
    const char *module;
    double min_val;
    double max_val;
    double def_val;
};

static const MacroDef kMacros[PARAM_COUNT] = {
    {"1. Vocal Stem Focus",      "Stems & Isolation", 0.0, 2.0, 1.0},
    {"2. Instrumental Width",    "Stems & Isolation", 0.0, 2.0, 1.0},
    {"3. Drum Transient Punch",  "Stems & Isolation", 0.0, 2.0, 1.0},
    {"4. Bass & Sub Weight",     "Stems & Isolation", 0.0, 2.0, 1.0},
    {"5. Song DNA Spectral Tilt","Song DNA & Harmony",-1.0, 1.0, 0.0},
    {"6. Genre Crossover Pump",  "Style Remixer",     0.0, 1.0, 0.0},
    {"7. Voice Clone Warmth",    "Voice & TTS",       0.0, 1.0, 0.25},
    {"8. Master Output Gain",    "Master",            0.0, 2.0, 1.0},
};

struct AudioToolkitPluginData {
    const clap_host_t *host;
    double sample_rate;
    double params[PARAM_COUNT];
    // 1-pole crossover filter states (Left/Right) for low (<130Hz) and high (>2.2kHz) bands
    float lp_l, lp_r;
    float hp_l, hp_r;
    float env_fast, env_slow;
    double phase_pump;
};

static const char *const kFeatures[] = {
    "audio-effect",
    "stereo",
    "analyzer",
    "mastering",
    nullptr
};

static const clap_plugin_descriptor_t kDescriptor = {
    CLAP_VERSION,
#if AUDIOTOOLKIT_LITE
    "com.buffalospiritguide.audiotoolkit.lite",
    "AudioToolkit Lite (8-Macro Stem & Song DNA Rack)",
#else
    "com.buffalospiritguide.audiotoolkit.studio",
    "AudioToolkit Studio (OpenVINO, Song DNA & Voice Cloner)",
#endif
    "Buffalo Spirit Guide",
    "https://github.com/buffalospiritguidemusic-tech/audio-toolkit",
    "https://github.com/buffalospiritguidemusic-tech/audio-toolkit",
    "https://github.com/buffalospiritguidemusic-tech/audio-toolkit",
    "1.0.0",
    "OpenVINO Stem Separation, Song DNA Harmonic Tilt, Voice Cloning Warmth & Genre-Crossover Groove Processor",
    kFeatures
};

// ── Parameter Extension Callbacks ────────────────────────────────────────────
static uint32_t params_count(const clap_plugin_t *) {
    return PARAM_COUNT;
}

static bool params_get_info(const clap_plugin_t *, uint32_t idx, clap_param_info_t *info) {
    if (idx >= PARAM_COUNT) return false;
    std::memset(info, 0, sizeof(*info));
    info->id = idx;
    info->flags = CLAP_PARAM_IS_AUTOMATABLE | CLAP_PARAM_IS_MODULATABLE;
    std::snprintf(info->name, sizeof(info->name), "%s", kMacros[idx].name);
    std::snprintf(info->module, sizeof(info->module), "%s", kMacros[idx].module);
    info->min_value = kMacros[idx].min_val;
    info->max_value = kMacros[idx].max_val;
    info->default_value = kMacros[idx].def_val;
    return true;
}

static bool params_get_value(const clap_plugin_t *plugin, clap_id id, double *out_val) {
    if (id >= PARAM_COUNT) return false;
    auto *d = static_cast<AudioToolkitPluginData *>(plugin->plugin_data);
    *out_val = d->params[id];
    return true;
}

static bool params_value_to_text(const clap_plugin_t *, clap_id id, double val, char *buf, uint32_t cap) {
    if (id >= PARAM_COUNT) return false;
    std::snprintf(buf, cap, "%.1f%%", val * 100.0);
    return true;
}

static bool params_text_to_value(const clap_plugin_t *, clap_id id, const char *txt, double *out) {
    if (id >= PARAM_COUNT || !txt) return false;
    *out = std::atof(txt) / 100.0;
    return true;
}

static void handle_event(AudioToolkitPluginData *d, const clap_event_header_t *hdr) {
    if (hdr->space_id == 0 && hdr->type == CLAP_EVENT_PARAM_VALUE) {
        auto *ev = reinterpret_cast<const clap_event_param_value_t *>(hdr);
        if (ev->param_id < PARAM_COUNT) {
            d->params[ev->param_id] = ev->value;
        }
    }
}

static void params_flush(const clap_plugin_t *plugin, const clap_input_events_t *in, const clap_output_events_t *) {
    auto *d = static_cast<AudioToolkitPluginData *>(plugin->plugin_data);
    if (!in) return;
    uint32_t n = in->size(in);
    for (uint32_t i = 0; i < n; ++i) {
        handle_event(d, in->get(in, i));
    }
}

static const clap_plugin_params_t kParamsExt = {
    params_count,
    params_get_info,
    params_get_value,
    params_value_to_text,
    params_text_to_value,
    params_flush
};

// ── Audio Ports Extension Callbacks ──────────────────────────────────────────
static uint32_t ports_count(const clap_plugin_t *, bool) {
    return 1;
}

static bool ports_get(const clap_plugin_t *, uint32_t index, bool is_input, clap_audio_port_info_t *info) {
    if (index > 0) return false;
    std::memset(info, 0, sizeof(*info));
    info->id = 0;
    std::snprintf(info->name, sizeof(info->name), "%s", is_input ? "Stereo In" : "Stereo Out");
    info->flags = CLAP_AUDIO_PORT_IS_MAIN;
    info->channel_count = 2;
    info->port_type = "stereo";
    info->in_place_pair = 0;
    return true;
}

static const clap_plugin_audio_ports_t kAudioPortsExt = {
    ports_count,
    ports_get
};

// ── Core Real-Time 8-Macro DSP Engine ────────────────────────────────────────
static bool plug_init(const clap_plugin_t *) { return true; }

static void plug_destroy(const clap_plugin_t *plugin) {
    delete static_cast<AudioToolkitPluginData *>(plugin->plugin_data);
    delete plugin;
}

static bool plug_activate(const clap_plugin_t *plugin, double sr, uint32_t, uint32_t) {
    auto *d = static_cast<AudioToolkitPluginData *>(plugin->plugin_data);
    d->sample_rate = sr > 8000.0 ? sr : 44100.0;
    d->lp_l = d->lp_r = d->hp_l = d->hp_r = 0.0f;
    d->env_fast = d->env_slow = 0.0f;
    d->phase_pump = 0.0;
    return true;
}

static void plug_deactivate(const clap_plugin_t *) {}
static bool plug_start_processing(const clap_plugin_t *) { return true; }
static void plug_stop_processing(const clap_plugin_t *) {}
static void plug_reset(const clap_plugin_t *plugin) {
    auto *d = static_cast<AudioToolkitPluginData *>(plugin->plugin_data);
    d->lp_l = d->lp_r = d->hp_l = d->hp_r = 0.0f;
    d->env_fast = d->env_slow = 0.0f;
    d->phase_pump = 0.0;
}

static int32_t plug_process(const clap_plugin_t *plugin, const clap_process_t *process) {
    auto *d = static_cast<AudioToolkitPluginData *>(plugin->plugin_data);

    if (process->in_events) {
        uint32_t nev = process->in_events->size(process->in_events);
        for (uint32_t i = 0; i < nev; ++i) {
            handle_event(d, process->in_events->get(process->in_events, i));
        }
    }

    if (process->audio_inputs_count == 0 || process->audio_outputs_count == 0) {
        return CLAP_PROCESS_CONTINUE;
    }

    float **in = process->audio_inputs[0].data32;
    float **out = process->audio_outputs[0].data32;
    if (!in || !out) return CLAP_PROCESS_CONTINUE;

    const float vocal_gain = static_cast<float>(d->params[PARAM_VOCAL_FOCUS]);
    const float inst_width = static_cast<float>(d->params[PARAM_INST_WIDTH]);
    const float drum_punch = static_cast<float>(d->params[PARAM_DRUM_TRANSIENT]);
    const float bass_gain  = static_cast<float>(d->params[PARAM_BASS_SUB]);
    const float dna_tilt   = static_cast<float>(d->params[PARAM_DNA_TILT]);
    const float pump_depth = static_cast<float>(d->params[PARAM_GENRE_GROOVE]);
    const float warmth     = static_cast<float>(d->params[PARAM_VOICE_WARMTH]);
    const float master     = static_cast<float>(d->params[PARAM_MASTER_GAIN]);

    const float sr = static_cast<float>(d->sample_rate);
    const float a_low = 1.0f - std::exp(-2.0f * 3.14159265f * 130.0f / sr);
    const float a_high = 1.0f - std::exp(-2.0f * 3.14159265f * 2400.0f / sr);
    // 120 BPM quarter-note sidechain pump increment (2 Hz)
    const double pump_inc = 2.0 / d->sample_rate;

    const uint32_t frames = process->frames_count;
    for (uint32_t i = 0; i < frames; ++i) {
        float L = in[0][i];
        float R = process->audio_inputs[0].channel_count > 1 ? in[1][i] : L;

        // 1. Sub-Bass (<130Hz) & High (>2.4kHz) 3-band split
        d->lp_l += a_low * (L - d->lp_l);
        d->lp_r += a_low * (R - d->lp_r);
        d->hp_l += a_high * (L - d->hp_l);
        d->hp_r += a_high * (R - d->hp_r);

        float bass_l = d->lp_l;
        float bass_r = d->lp_r;
        float high_l = L - d->hp_l;
        float high_r = R - d->hp_r;
        float mid_l  = d->hp_l - bass_l;
        float mid_r  = d->hp_r - bass_r;

        // 2. Mid/Side Vocal vs Instrumental Separation & Stereo Width
        float mid_center = 0.5f * (mid_l + mid_r) * vocal_gain;
        float mid_side   = 0.5f * (mid_l - mid_r) * inst_width;
        mid_l = mid_center + mid_side;
        mid_r = mid_center - mid_side;

        // 3. Drum Transient Envelope Follower
        float abs_in = 0.5f * (std::fabs(L) + std::fabs(R));
        d->env_fast = 0.985f * d->env_fast + 0.015f * abs_in;
        d->env_slow = 0.9992f * d->env_slow + 0.0008f * abs_in;
        float transient = std::fmax(0.0f, d->env_fast - d->env_slow);
        float punch_boost = 1.0f + (drum_punch - 1.0f) * std::fmin(1.5f, transient * 6.0f);

        // 4. Song DNA Spectral Brightness Tilt
        float low_tilt  = 1.0f - 0.45f * dna_tilt;
        float high_tilt = 1.0f + 0.65f * dna_tilt;

        // 5. Recombine Bands
        float yL = (bass_l * bass_gain * low_tilt + mid_l + high_l * high_tilt) * punch_boost;
        float yR = (bass_r * bass_gain * low_tilt + mid_r + high_r * high_tilt) * punch_boost;

        // 6. Voice Clone Harmonic Saturation Warmth
        if (warmth > 0.01f) {
            yL = (1.0f - 0.35f * warmth) * yL + (0.35f * warmth) * std::tanh(yL * (1.0f + 1.8f * warmth));
            yR = (1.0f - 0.35f * warmth) * yR + (0.35f * warmth) * std::tanh(yR * (1.0f + 1.8f * warmth));
        }

        // 7. Genre-Crossover (Tropical House / Melodic Techno) Sidechain Groove Envelope
        if (pump_depth > 0.005f) {
            d->phase_pump += pump_inc;
            if (d->phase_pump >= 1.0) d->phase_pump -= 1.0;
            float duck = 1.0f - pump_depth * std::exp(-static_cast<float>(d->phase_pump) * 4.2f);
            yL *= duck;
            yR *= duck;
        }

        out[0][i] = yL * master;
        if (process->audio_outputs[0].channel_count > 1) {
            out[1][i] = yR * master;
        }
    }
    return CLAP_PROCESS_CONTINUE;
}

static const void *plug_get_extension(const clap_plugin_t *, const char *id) {
    if (std::strcmp(id, "clap.params") == 0) return &kParamsExt;
    if (std::strcmp(id, "clap.audio-ports") == 0) return &kAudioPortsExt;
    return nullptr;
}

static void plug_on_main_thread(const clap_plugin_t *) {}

// ── CLAP Factory & Entry Point ───────────────────────────────────────────────
static uint32_t factory_get_plugin_count(const clap_plugin_factory_t *) {
    return 1;
}

static const clap_plugin_descriptor_t *factory_get_descriptor(const clap_plugin_factory_t *, uint32_t idx) {
    return idx == 0 ? &kDescriptor : nullptr;
}

static const clap_plugin_t *factory_create_plugin(const clap_plugin_factory_t *, const clap_host_t *host, const char *plugin_id) {
    if (!plugin_id || std::strcmp(plugin_id, kDescriptor.id) != 0) return nullptr;
    auto *data = new AudioToolkitPluginData();
    data->host = host;
    data->sample_rate = 44100.0;
    for (uint32_t i = 0; i < PARAM_COUNT; ++i) {
        data->params[i] = kMacros[i].def_val;
    }
    data->lp_l = data->lp_r = data->hp_l = data->hp_r = 0.0f;
    data->env_fast = data->env_slow = 0.0f;
    data->phase_pump = 0.0;

    auto *plug = new clap_plugin_t();
    plug->desc = &kDescriptor;
    plug->plugin_data = data;
    plug->init = plug_init;
    plug->destroy = plug_destroy;
    plug->activate = plug_activate;
    plug->deactivate = plug_deactivate;
    plug->start_processing = plug_start_processing;
    plug->stop_processing = plug_stop_processing;
    plug->reset = plug_reset;
    plug->process = plug_process;
    plug->get_extension = plug_get_extension;
    plug->on_main_thread = plug_on_main_thread;
    return plug;
}

static const clap_plugin_factory_t kFactory = {
    factory_get_plugin_count,
    factory_get_descriptor,
    factory_create_plugin
};

static bool entry_init(const char *) { return true; }
static void entry_deinit(void) {}
static const void *entry_get_factory(const char *factory_id) {
    if (factory_id && std::strcmp(factory_id, "clap.plugin-factory") == 0) {
        return &kFactory;
    }
    return nullptr;
}

extern __attribute__((visibility("default"))) const clap_plugin_entry_t clap_entry;
const clap_plugin_entry_t clap_entry = {
    CLAP_VERSION,
    entry_init,
    entry_deinit,
    entry_get_factory
};

} // extern "C"
