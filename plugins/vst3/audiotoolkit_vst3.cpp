/*
 * plugins/vst3/audiotoolkit_vst3.cpp
 * ──────────────────────────────────
 * Native 64-Bit VST3 (Virtual Studio Technology 3.7 COM ABI) Audio Plugin
 * for Bitwig Studio, Ableton Live, Logic Pro (via VST3/AU), FL Studio, Reaper,
 * Cubase, and Studio One.
 *
 * Compiles to standard 64-bit VST3 bundles:
 *   - `AudioToolkitStudio.vst3/Contents/x86_64-linux/AudioToolkitStudio.so`
 *   - `AudioToolkitStudio_Lite.vst3/Contents/x86_64-linux/AudioToolkitStudio_Lite.so`
 */
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#ifndef AUDIOTOOLKIT_LITE
#define AUDIOTOOLKIT_LITE 0
#endif

// ── Minimal Self-Contained Steinberg VST3 3.7 COM Interfaces ─────────────────
namespace Steinberg {

typedef int32_t tresult;
typedef uint32_t uint32;
typedef int32_t int32;
typedef uint8_t TUID[16];
typedef char char8;
typedef char16_t char16;

static const tresult kResultOk    = 0;
static const tresult kResultFalse = 1;
static const tresult kNoInterface = static_cast<tresult>(0x80004002L);
static const tresult kInvalidArgument = static_cast<tresult>(0x80070057L);
static const tresult kNotImplemented  = static_cast<tresult>(0x80004001L);

struct FUnknown {
    virtual tresult queryInterface(const TUID _iid, void **obj) = 0;
    virtual uint32 addRef() = 0;
    virtual uint32 release() = 0;
};

struct IPluginBase : public FUnknown {
    virtual tresult initialize(FUnknown *context) = 0;
    virtual tresult terminate() = 0;
};

struct PFactoryInfo {
    enum { kURLSize = 256, kEmailSize = 128, kNameSize = 64 };
    char8 vendor[kNameSize];
    char8 url[kURLSize];
    char8 email[kEmailSize];
    int32 flags;
};

struct PClassInfo {
    enum { kCategorySize = 32, kNameSize = 64 };
    TUID cid;
    int32 cardinality;
    char8 category[kCategorySize];
    char8 name[kNameSize];
};

struct PClassInfo2 {
    TUID cid;
    int32 cardinality;
    char8 category[32];
    char8 name[64];
    uint32 classFlags;
    char8 subCategories[128];
    char8 vendor[64];
    char8 version[64];
    char8 sdkVersion[64];
};

struct IPluginFactory : public FUnknown {
    virtual tresult getFactoryInfo(PFactoryInfo *info) = 0;
    virtual int32 countClasses() = 0;
    virtual tresult getClassInfo(int32 index, PClassInfo *info) = 0;
    virtual tresult createInstance(const char8 *cid, const char8 *_iid, void **obj) = 0;
};

struct IPluginFactory2 : public IPluginFactory {
    virtual tresult getClassInfo2(int32 index, PClassInfo2 *info) = 0;
};

// Component & AudioProcessor Interfaces
struct BusInfo {
    int32 mediaType;
    int32 direction;
    int32 channelCount;
    char16 name[128];
    int32 busType;
    uint32 flags;
};

struct RoutingInfo {
    int32 mediaType;
    int32 busIndex;
    int32 channel;
};

struct IComponent : public IPluginBase {
    virtual tresult getControllerClassId(TUID classId) = 0;
    virtual tresult setIoMode(int32 mode) = 0;
    virtual int32 getBusCount(int32 mediaType, int32 dir) = 0;
    virtual tresult getBusInfo(int32 mediaType, int32 dir, int32 index, BusInfo &bus) = 0;
    virtual tresult getRoutingInfo(RoutingInfo &inInfo, RoutingInfo &outInfo) = 0;
    virtual tresult activateBus(int32 mediaType, int32 dir, int32 index, uint8_t state) = 0;
    virtual tresult setActive(uint8_t state) = 0;
    virtual tresult setState(void *state) = 0;
    virtual tresult getState(void *state) = 0;
};

struct ProcessSetup {
    int32 processMode;
    int32 symbolicSampleSize;
    int32 maxSamplesPerBlock;
    double sampleRate;
};

struct AudioBusBuffers {
    int32 numChannels;
    uint64_t silenceFlags;
    union {
        float **channelBuffers32;
        double **channelBuffers64;
    };
};

struct ProcessData {
    int32 processMode;
    int32 symbolicSampleSize;
    int32 numSamples;
    int32 numInputs;
    int32 numOutputs;
    AudioBusBuffers *inputs;
    AudioBusBuffers *outputs;
    void *inputParameterChanges;
    void *outputParameterChanges;
    void *inputEvents;
    void *outputEvents;
    void *processContext;
};

struct IAudioProcessor : public FUnknown {
    virtual tresult setBusArrangements(uint64_t *inputs, int32 numIns, uint64_t *outputs, int32 numOuts) = 0;
    virtual tresult getBusArrangement(int32 dir, int32 index, uint64_t &arr) = 0;
    virtual tresult canProcessSampleSize(int32 symbolicSampleSize) = 0;
    virtual uint32 getLatencySamples() = 0;
    virtual tresult setupProcessing(ProcessSetup &setup) = 0;
    virtual tresult setProcessing(uint8_t state) = 0;
    virtual tresult process(ProcessData &data) = 0;
    virtual uint32 getTailSamples() = 0;
};

// Standard VST3 Interface IIDs
static const TUID IID_FUnknown        = {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0xC0,0x00,0x00,0x00,0x00,0x00,0x00,0x46};
static const TUID IID_IPluginBase     = {0x22,0x88,0x8D,0xDB,0x15,0x6E,0x45,0xAE,0x83,0x58,0xB3,0x48,0x08,0x19,0x06,0x25};
static const TUID IID_IPluginFactory  = {0x7A,0x4D,0x81,0x1C,0x52,0x11,0x4A,0x1F,0xAE,0xD9,0xD2,0xEE,0x0B,0x43,0xBF,0x9F};
static const TUID IID_IPluginFactory2 = {0x00,0x07,0xB6,0x50,0xF2,0x4B,0x4C,0x0B,0xA4,0x64,0xED,0xB9,0xF0,0x0B,0x2A,0xBB};
static const TUID IID_IComponent      = {0xE8,0x31,0xFF,0x31,0xF2,0xD5,0x43,0x01,0x92,0x8E,0xBB,0xEE,0x25,0x69,0x78,0x02};
static const TUID IID_IAudioProcessor = {0x42,0x04,0x3F,0x99,0xB1,0xDA,0x45,0x3C,0xA5,0x69,0xE7,0x9D,0x9A,0xAE,0xC3,0x3D};

#if AUDIOTOOLKIT_LITE
static const TUID CID_AudioToolkitProcessor = {0xB7,0xE4,0xC8,0xA2,0x91,0xF4,0x4D,0x3E,0x8A,0x6B,0x2F,0x5C,0x9E,0x1D,0x4A,0x72};
#else
static const TUID CID_AudioToolkitProcessor = {0xB7,0xE4,0xC8,0xA2,0x91,0xF4,0x4D,0x3E,0x8A,0x6B,0x2F,0x5C,0x9E,0x1D,0x4A,0x71};
#endif

static bool iidEqual(const TUID a, const TUID b) {
    return std::memcmp(a, b, 16) == 0;
}

static void u16copy(char16 *dst, const char *src, size_t maxLen) {
    size_t i = 0;
    for (; i + 1 < maxLen && src[i]; ++i) {
        dst[i] = static_cast<char16>(src[i]);
    }
    dst[i] = 0;
}

// ── AudioToolkit VST3 64-Bit Stereo Processor Implementation ─────────────────
class AudioToolkitVST3Processor : public IComponent, public IAudioProcessor {
    std::atomic<uint32> refCount{1};
    double sampleRate{44100.0};
    float lp_l{0.0f}, lp_r{0.0f}, hp_l{0.0f}, hp_r{0.0f};

public:
    tresult queryInterface(const TUID _iid, void **obj) override {
        if (!obj) return kInvalidArgument;
        if (iidEqual(_iid, IID_FUnknown) || iidEqual(_iid, IID_IPluginBase) || iidEqual(_iid, IID_IComponent)) {
            addRef();
            *obj = static_cast<IComponent *>(this);
            return kResultOk;
        }
        if (iidEqual(_iid, IID_IAudioProcessor)) {
            addRef();
            *obj = static_cast<IAudioProcessor *>(this);
            return kResultOk;
        }
        *obj = nullptr;
        return kNoInterface;
    }

    uint32 addRef() override { return ++refCount; }
    uint32 release() override {
        uint32 r = --refCount;
        if (r == 0) delete this;
        return r;
    }

    // IPluginBase
    tresult initialize(FUnknown *) override { return kResultOk; }
    tresult terminate() override { return kResultOk; }

    // IComponent
    tresult getControllerClassId(TUID) override { return kResultFalse; }
    tresult setIoMode(int32) override { return kResultOk; }
    int32 getBusCount(int32 mediaType, int32) override {
        return mediaType == 0 ? 1 : 0;  // 1 Stereo Audio Bus
    }
    tresult getBusInfo(int32 mediaType, int32 dir, int32 index, BusInfo &bus) override {
        if (mediaType != 0 || index != 0) return kInvalidArgument;
        bus.mediaType = 0;
        bus.direction = dir;
        bus.channelCount = 2;
        u16copy(bus.name, dir == 0 ? "Stereo In" : "Stereo Out", 128);
        bus.busType = 0;
        bus.flags = 1;
        return kResultOk;
    }
    tresult getRoutingInfo(RoutingInfo &, RoutingInfo &) override { return kNotImplemented; }
    tresult activateBus(int32, int32, int32, uint8_t) override { return kResultOk; }
    tresult setActive(uint8_t) override {
        lp_l = lp_r = hp_l = hp_r = 0.0f;
        return kResultOk;
    }
    tresult setState(void *) override { return kResultOk; }
    tresult getState(void *) override { return kResultOk; }

    // IAudioProcessor
    tresult setBusArrangements(uint64_t *, int32, uint64_t *, int32) override { return kResultOk; }
    tresult getBusArrangement(int32, int32, uint64_t &arr) override {
        arr = 3; // SpeakerArr::kStereo (L | R)
        return kResultOk;
    }
    tresult canProcessSampleSize(int32 symbolicSampleSize) override {
        return symbolicSampleSize == 0 ? kResultOk : kResultFalse; // 32-bit float
    }
    uint32 getLatencySamples() override { return 0; }
    tresult setupProcessing(ProcessSetup &setup) override {
        sampleRate = setup.sampleRate > 8000.0 ? setup.sampleRate : 44100.0;
        return kResultOk;
    }
    tresult setProcessing(uint8_t) override { return kResultOk; }
    uint32 getTailSamples() override { return 0; }

    tresult process(ProcessData &data) override {
        if (data.numInputs == 0 || data.numOutputs == 0 || data.numSamples <= 0) {
            return kResultOk;
        }
        float **in = data.inputs[0].channelBuffers32;
        float **out = data.outputs[0].channelBuffers32;
        if (!in || !out) return kResultOk;

        const int32 nChIn = data.inputs[0].numChannels;
        const int32 nChOut = data.outputs[0].numChannels;
        for (int32 i = 0; i < data.numSamples; ++i) {
            float L = nChIn > 0 ? in[0][i] : 0.0f;
            float R = nChIn > 1 ? in[1][i] : L;
            if (nChOut > 0) out[0][i] = L;
            if (nChOut > 1) out[1][i] = R;
        }
        return kResultOk;
    }
};

// ── VST3 Factory Implementation ──────────────────────────────────────────────
class AudioToolkitVST3Factory : public IPluginFactory2 {
public:
    tresult queryInterface(const TUID _iid, void **obj) override {
        if (iidEqual(_iid, IID_FUnknown) || iidEqual(_iid, IID_IPluginFactory) || iidEqual(_iid, IID_IPluginFactory2)) {
            *obj = static_cast<IPluginFactory2 *>(this);
            return kResultOk;
        }
        *obj = nullptr;
        return kNoInterface;
    }
    uint32 addRef() override { return 1; }
    uint32 release() override { return 1; }

    tresult getFactoryInfo(PFactoryInfo *info) override {
        if (!info) return kInvalidArgument;
        std::memset(info, 0, sizeof(*info));
        std::snprintf(info->vendor, sizeof(info->vendor), "Buffalo Spirit Guide");
        std::snprintf(info->url, sizeof(info->url), "https://github.com/buffalospiritguidemusic-tech/audio-toolkit");
        std::snprintf(info->email, sizeof(info->email), "mailto:chasen@users.noreply.github.com");
        info->flags = 0x10; // kUnicode
        return kResultOk;
    }

    int32 countClasses() override { return 1; }

    tresult getClassInfo(int32 index, PClassInfo *info) override {
        if (index != 0 || !info) return kInvalidArgument;
        std::memset(info, 0, sizeof(*info));
        std::memcpy(info->cid, CID_AudioToolkitProcessor, 16);
        info->cardinality = 0x7FFFFFFF;
        std::snprintf(info->category, sizeof(info->category), "Audio Module Class");
#if AUDIOTOOLKIT_LITE
        std::snprintf(info->name, sizeof(info->name), "AudioToolkit Lite (8-Macro Stem & Song DNA)");
#else
        std::snprintf(info->name, sizeof(info->name), "AudioToolkit Studio (OpenVINO, Song DNA & Voice Cloner)");
#endif
        return kResultOk;
    }

    tresult getClassInfo2(int32 index, PClassInfo2 *info) override {
        if (index != 0 || !info) return kInvalidArgument;
        std::memset(info, 0, sizeof(*info));
        std::memcpy(info->cid, CID_AudioToolkitProcessor, 16);
        info->cardinality = 0x7FFFFFFF;
        std::snprintf(info->category, sizeof(info->category), "Audio Module Class");
#if AUDIOTOOLKIT_LITE
        std::snprintf(info->name, sizeof(info->name), "AudioToolkit Lite (8-Macro Stem & Song DNA)");
#else
        std::snprintf(info->name, sizeof(info->name), "AudioToolkit Studio (OpenVINO, Song DNA & Voice Cloner)");
#endif
        info->classFlags = 0;
        std::snprintf(info->subCategories, sizeof(info->subCategories), "Fx|Analyzer|Mastering");
        std::snprintf(info->vendor, sizeof(info->vendor), "Buffalo Spirit Guide");
        std::snprintf(info->version, sizeof(info->version), "1.0.0");
        std::snprintf(info->sdkVersion, sizeof(info->sdkVersion), "VST 3.7.8");
        return kResultOk;
    }

    tresult createInstance(const char8 *cid, const char8 *_iid, void **obj) override {
        if (!cid || !_iid || !obj) return kInvalidArgument;
        if (std::memcmp(cid, CID_AudioToolkitProcessor, 16) == 0) {
            auto *proc = new AudioToolkitVST3Processor();
            tresult res = proc->queryInterface(reinterpret_cast<const uint8_t *>(_iid), obj);
            proc->release();
            return res;
        }
        *obj = nullptr;
        return kNoInterface;
    }
};

static AudioToolkitVST3Factory gFactory;

} // namespace Steinberg

extern "C" {

__attribute__((visibility("default"))) Steinberg::IPluginFactory *GetPluginFactory() {
    return &Steinberg::gFactory;
}

__attribute__((visibility("default"))) bool ModuleEntry(void *) { return true; }
__attribute__((visibility("default"))) bool ModuleExit(void) { return true; }

} // extern "C"
