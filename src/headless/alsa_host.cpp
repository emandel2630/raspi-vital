// alsa_host.cpp — RaspiSynth-Vital: a live headless ALSA host for the real
// Vital synthesis engine, replacing Vital's offline render main().
//
//   EWI (USB MIDI) -> ALSA seq thread -> lock-free ring -> RT audio thread
//                                                          HeadlessSynth (vital::SoundEngine)
//                                                          -> ALSA hw (S16 + TPDF dither)
//
// Patches: real .vital files in patch_dir, ordered by their leading slot
// number ("29-name.vital"), then by name. MIDI Program Change selects, so the
// first 128 are reachable; loading runs on a worker thread (wavetable rendering takes
// hundreds of ms) while the RT thread emits silence via tryEnter().
// Breath CC drives macro_control_1 through a cached vital::Value* (RT-safe).
#include "JuceHeader.h"
#include "synth_base.h"
#include "sound_engine.h"
#include "synth_constants.h"
#include "poly_values.h"
#include "looper.h"

#include <alsa/asoundlib.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <dirent.h>
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cctype>
#include <array>
#include <climits>
#include <map>
#include <string>
#include <thread>
#include <vector>

// c++14 build: no std::clamp
template <typename T>
static inline T clampv(T v, T lo, T hi) { return v < lo ? lo : (v > hi ? hi : v); }

// ------------------------------------------------------------------ config
struct HostConfig {
    int breath_cc = 74;              // EWI breath -> macro_control_1
    int breath_to_at = 1;            // also mirror breath to channel aftertouch
    float breath_smooth_ms = 8.0f;
    int patch_cc = -1;               // optional CC that cycles patches
    std::string patch_dir = "/etc/vitalsynth.d";
    std::string audio_device = "auto";
    std::string audio_prefer = "HA3,ATR2xUSB";  // USB DAC preference, best first
    // MIDI input preference, best first, matched case-insensitively as a
    // substring of the ALSA client name. "*" may be used as the slot for any
    // source matching no other entry; with no "*" (as here) an unlisted device
    // sorts last, so a stray USB gadget cannot steal the input from the
    // instrument. U2MIDI Pro is the USB-MIDI adapter carrying the midiBeam
    // RX02 wireless receiver; NuEVI/Teensyduino is the EWI's own USB port.
    std::string midi_prefer = "U2MIDI Pro,midiBeam,RX02,NuEVI,Teensyduino";
    int sample_rate = 48000;
    int period_frames = 128;
    int periods = 2;
    float master_gain_db = 0.0f;
    float limiter_thresh = 0.95f;
    // Scale on the measured low-note boost (.gains.low): 0 = off, 1 = as measured.
    float low_note_boost = 1.0f;
    // Keep-awake tone for speakers that go to standby on a quiet input. The
    // 16-bit dither alone (about -90 dBFS) is below their signal-sense
    // threshold, so this adds a sine outside the audible band. 20 Hz did not
    // work (audible on the speaker, ignored by its detector), hence ultrasonic.
    // keepalive_hz = 0 turns it off.
    float keepalive_db = -40.0f;
    float keepalive_hz = 20000.0f;
    int log_midi = 1;
    int oversampling = -1;           // -1 = keep patch value; 0/1/2 = 1x/2x/4x
    // EWI chord mode. The NuEVI sends chord_cc = 127 when chord mode is armed
    // and 0 when it is disarmed. While armed the current patch is switched to
    // chord_polyphony voices (patches are mono/legato for lead playing, which
    // collapses a chord into one gliding note), and output is scaled by
    // held_notes^-chord_gain_exp so a 4-note chord is not 4x a single line
    // (patches are loudness-normalised for ONE voice). Disarming restores the
    // patch's own values. chord_cc = -1 disables all of this.
    int chord_cc = 86;
    int chord_polyphony = 5;         // chords are 4 notes (5 with CHORD BASS = SOLO)
    float chord_gain_exp = 0.5f;     // 0.5: equal loudness for uncorrelated voices; 1.0: equal peak
    float chord_trim_db = 0.0f;      // extra fixed level while chord mode is armed
    int chord_glide = 1;             // 1 keep patch portamento in chord mode, 0 force it off
    // Oversampling while chord mode is armed: 0 = 1x, 1 = 2x, -1 = keep the
    // patch's. Each chord voice costs as much as the whole mono patch, and
    // every patch in the bank runs 2x, so 4-5 voices at 2x overruns the Pi 4
    // on the heavier patches (xruns = lag/crackle). 1x halves that cost.
    int chord_oversampling = 0;
    // Voice balance in chord mode: 1 = each note's level follows its velocity
    // relative to the loudest note of the chord (the patch's velocity_track is
    // set to 1 while armed, restored after). The EWI sends a PLAY MEL melody
    // first and the harmony under it softer, so the tune stands out; in PLAY
    // ROOT every voice is equal and nothing changes. 0 = velocity ignored.
    int chord_balance = 1;
    // Chord legato: while armed, a chord change (the EWI's note-offs, then
    // the next chord's note-ons) moves the sounding voices to the new notes
    // instead of ending them and starting new ones - each glides from its own
    // pitch with the patch's portamento, envelopes running on, like a mono
    // legato line. A note-off waits up to chord_legato_ms for a note-on to
    // take its voice over (the nearest one); unmatched, it is a note-off.
    // Only with two or more voices sounding: an arpeggio still articulates.
    int chord_legato = 1;
    float chord_legato_ms = 20.0f;
    // EWI looper (looper.h). The NuEVI, with PINKY KEY = LOP, sends loop_cc
    // with a command value: 1 tap, 2 double-tap, 3 hold, 4 cancel. The loop
    // records the synth's own output and plays it back under it.
    // loop_cc = -1 disables the looper and frees its memory.
    int loop_cc = 85;
    float loop_max_seconds = 60.0f;  // memory: 2 ch x 4 B x rate x seconds (~23 MB at 60 s)
    float loop_level_db = 0.0f;      // loop playback level
    // Undo pool: every overdub layer keeps what it overwrote, one loop length
    // each, so undo depth = loop_undo_seconds / loop length (at most 32; a
    // 10 s loop gets 24). Memory ~23 MB per 60 s. Older layers stay in the loop.
    float loop_undo_seconds = 240.0f;
    // Loop volume from the EWI (pinky held + a plate), absolute: value 100 =
    // 0 dB, 0.5 dB per step, 0 = silent. Back to 0 dB when the loop is cleared.
    int loop_vol_cc = 84;

    // Patches with a delay: the mod wheel sets how much of it is heard, from
    // delay_rest (or the patch's own mix if that is less) at the bottom to
    // delay_full (or the patch's own if that is more) at the top. The wheel then
    // does not also reach the patch (it would add vibrato). 0 = as in the patch.
    int delay_wheel = 1;
    float delay_rest = 0.03f, delay_full = 0.40f;   // Vital mix, 0..1

    void set(const char* key, const char* val) {
        auto f = [&](const char* k, float& dst) {
            if (!std::strcmp(key, k)) { dst = std::strtof(val, nullptr); return true; }
            return false;
        };
        auto ii = [&](const char* k, int& dst) {
            if (!std::strcmp(key, k)) { dst = std::atoi(val); return true; }
            return false;
        };
        if (ii("breath_cc", breath_cc)) return;
        if (ii("breath_to_at", breath_to_at)) return;
        if (f("breath_smooth_ms", breath_smooth_ms)) return;
        if (ii("patch_cc", patch_cc)) return;
        if (ii("sample_rate", sample_rate)) return;
        if (ii("period_frames", period_frames)) return;
        if (ii("periods", periods)) return;
        if (f("master_gain_db", master_gain_db)) return;
        if (f("limiter_thresh", limiter_thresh)) return;
        if (f("low_note_boost", low_note_boost)) return;
        if (f("keepalive_db", keepalive_db)) return;
        if (f("keepalive_hz", keepalive_hz)) return;
        if (ii("log_midi", log_midi)) return;
        if (ii("oversampling", oversampling)) return;
        if (ii("delay_wheel", delay_wheel)) return;
        if (f("delay_rest", delay_rest)) return;
        if (f("delay_full", delay_full)) return;
        if (ii("chord_cc", chord_cc)) return;
        if (ii("chord_polyphony", chord_polyphony)) return;
        if (f("chord_gain_exp", chord_gain_exp)) return;
        if (f("chord_trim_db", chord_trim_db)) return;
        if (ii("chord_glide", chord_glide)) return;
        if (ii("chord_oversampling", chord_oversampling)) return;
        if (ii("chord_balance", chord_balance)) return;
        if (ii("chord_legato", chord_legato)) return;
        if (f("chord_legato_ms", chord_legato_ms)) return;
        if (ii("loop_cc", loop_cc)) return;
        if (f("loop_max_seconds", loop_max_seconds)) return;
        if (f("loop_level_db", loop_level_db)) return;
        if (f("loop_undo_seconds", loop_undo_seconds)) return;
        if (ii("loop_vol_cc", loop_vol_cc)) return;
        if (!std::strcmp(key, "patch_dir")) { patch_dir = val; return; }
        if (!std::strcmp(key, "audio_device")) { audio_device = val; return; }
        if (!std::strcmp(key, "audio_prefer")) { audio_prefer = val; return; }
        if (!std::strcmp(key, "midi_prefer")) { midi_prefer = val; return; }
        std::fprintf(stderr, "config: unknown key '%s' (ignored)\n", key);
    }
    bool loadFile(const char* path) {
        FILE* fp = std::fopen(path, "r");
        if (!fp) return false;
        char line[512];
        while (std::fgets(line, sizeof line, fp)) {
            char* hash = std::strchr(line, '#');
            if (hash) *hash = 0;
            char key[128], val[256];
            // Take the rest of the line, not %s: a value may contain spaces
            // ("midi_prefer = midiBeam RX02, *, NuEVI"), and %s silently kept
            // only the first word. Comments are already cut above, so trailing
            // whitespace is all that needs trimming.
            if (std::sscanf(line, " %127[A-Za-z0-9_] = %255[^\n]", key, val) == 2) {
                size_t n = std::strlen(val);
                while (n > 0 && std::isspace((unsigned char)val[n - 1])) val[--n] = 0;
                if (n > 0) set(key, val);
            }
        }
        std::fclose(fp);
        return true;
    }
    void sanitize() {
        auto cf = [](float& v, float lo, float hi, float d) {
            if (!std::isfinite(v)) v = d;
            v = clampv(v, lo, hi);
        };
        auto ci = [](int& v, int lo, int hi) { v = clampv(v, lo, hi); };
        ci(breath_cc, 0, 127); ci(breath_to_at, 0, 1); ci(patch_cc, -1, 127);
        cf(breath_smooth_ms, 0.01f, 1000.0f, 8.0f);
        ci(sample_rate, 8000, 192000); ci(period_frames, 16, 4096); ci(periods, 2, 8);
        cf(master_gain_db, -60.0f, 24.0f, 0.0f);
        cf(limiter_thresh, 0.1f, 1.0f, 0.95f);
        cf(low_note_boost, 0.0f, 1.5f, 1.0f);
        cf(keepalive_db, -120.0f, -20.0f, -40.0f);
        cf(keepalive_hz, 0.0f, 24000.0f, 20000.0f);
        ci(log_midi, 0, 1); ci(oversampling, -1, 2);
        ci(delay_wheel, 0, 1);
        cf(delay_rest, 0.0f, 1.0f, 0.03f); cf(delay_full, 0.0f, 1.0f, 0.40f);
        ci(chord_cc, -1, 127); ci(chord_polyphony, 1, 16);
        cf(chord_gain_exp, 0.0f, 1.0f, 0.5f); cf(chord_trim_db, -24.0f, 12.0f, 0.0f);
        ci(chord_glide, 0, 1); ci(chord_oversampling, -1, 2); ci(chord_balance, 0, 1); ci(chord_legato, 0, 1);
        cf(chord_legato_ms, 1.0f, 100.0f, 20.0f);
        ci(loop_cc, -1, 127); cf(loop_max_seconds, 2.0f, 300.0f, 60.0f);
        cf(loop_level_db, -24.0f, 12.0f, 0.0f);
        cf(loop_undo_seconds, 0.0f, 1200.0f, 240.0f); ci(loop_vol_cc, -1, 127);
    }
};

// ------------------------------------------------------------- midi message
struct MidiMsg {
    enum Type : uint8_t { NoteOff = 0, NoteOn = 1, CC = 2, PitchBend = 3, AllOff = 4,
                          Patch = 5, SoundsOff = 6, ChanPressure = 7, PolyPressure = 8 };
    uint8_t type;
    int16_t a;
    int16_t b;
};

template <size_t N>
class SpscRing {
    static_assert((N & (N - 1)) == 0, "power of two");
public:
    bool push(const MidiMsg& m) {
        const size_t w = write_.load(std::memory_order_relaxed);
        const size_t r = read_.load(std::memory_order_acquire);
        if (w - r >= N) return false;
        buf_[w & (N - 1)] = m;
        write_.store(w + 1, std::memory_order_release);
        return true;
    }
    bool pop(MidiMsg& out) {
        const size_t r = read_.load(std::memory_order_relaxed);
        const size_t w = write_.load(std::memory_order_acquire);
        if (r == w) return false;
        out = buf_[r & (N - 1)];
        read_.store(r + 1, std::memory_order_release);
        return true;
    }
private:
    MidiMsg buf_[N];
    std::atomic<size_t> write_{0};
    std::atomic<size_t> read_{0};
};

// -------------------------------------------------------------------- synth
// Re-export the protected bits of SynthBase our audio loop needs.
class HostSynth : public HeadlessSynth {
public:
    using SynthBase::processModulationChanges;
};

// --------------------------------------------------------------------- glue
static std::atomic<bool> g_running{true};
static void onSignal(int) { g_running.store(false); }

static std::atomic<int> g_requestedPatch{-1};
static std::atomic<int> g_loadedPatch{-1};
static std::atomic<float> g_patchGain{1.0f};   // loudness-normalization gain (linear)
static std::atomic<float> g_chordPatchGain{-1.0f}; // measured chord level of the loaded patch, <0 = none
static std::atomic<int> g_chordEvent{0};
// Low-note boost of the loaded patch in dB at kLowNotes, from .gains.low.
constexpr int kLowPoints = 3;
constexpr int kLowNotes[kLowPoints] = {39, 51, 63};   // fingered; no boost from kLowTopNote up
constexpr int kLowTopNote = 75;
constexpr float kLowMaxDb = 12.0f;
constexpr float kLowSatDb = 6.0f;    // of that, how much may go past the note's clean headroom
static std::atomic<float> g_lowBoostDb[kLowPoints];

// Applies the low-note boost to the output, one frame at a time. Deep notes run
// out of peak level long before they sound loud, so the part of the boost past
// the clean headroom is turned into harmonics by a soft saturator, like a bass
// amp - those are also what a small speaker can reproduce. Unboosted notes pass
// through untouched. Shared by the audio loop and --check-low.
struct LowShaper {
    float coef = 1.0f, gain = 1.0f, mix = 0.0f;
    explicit LowShaper(int rate) : coef(1.0f - std::exp(-1.0f / (0.015f * float(rate)))) {}
    static float sat(float x) {
        constexpr float knee = 0.6f, top = 0.85f;          // stays under the 0.95 limiter
        const float a = std::fabs(x);
        if (a <= knee) return x;
        return std::copysign(knee + (top - knee) * std::tanh((a - knee) / (top - knee)), x);
    }
    void process(float target, float& l, float& r) {
        gain += coef * (target - gain);
        mix += coef * ((target > 1.001f ? 1.0f : 0.0f) - mix);
        l *= gain; r *= gain;
        if (mix > 1e-4f) { l += mix * (sat(l) - l); r += mix * (sat(r) - r); }
    }
};

// Boost in dB for a note: linear between the measured notes, flat below them.
static float lowBoostAt(const float* db, int note) {
    if (note <= kLowNotes[0]) return db[0];
    for (int i = 1; i <= kLowPoints; ++i) {
        const int hi = i < kLowPoints ? kLowNotes[i] : kLowTopNote;
        const float hiDb = i < kLowPoints ? db[i] : 0.0f;
        if (note <= hi)
            return db[i - 1] + (hiDb - db[i - 1]) * float(note - kLowNotes[i - 1]) / float(hi - kLowNotes[i - 1]);
    }
    return 0.0f;
}
// Oversampling the loader thread should hold while chord mode is armed, or -1
// for "the patch's own". Changing oversampling reallocates engine buffers, so it
// is done off the RT thread under pauseProcessing (a few ms of silence at arm
// and disarm), never in the audio callback.
static std::atomic<int> g_chordOsWant{-1};       // 1 = chord override applied, 2 = removed; logged off the RT thread
static std::atomic<int> g_chordSavedPoly{1};
static std::atomic<int> g_loopState{-1};         // Looper::State after the last change, for logging off the RT thread

struct PatchList {
    std::vector<std::string> paths;
    std::vector<std::string> names;
    std::vector<float> gains;                  // linear, 1.0 = no adjustment
    // Chord-mode level relative to the patch's own single-note level, from
    // .gains.chord (written by --normalize / --normalize-chords). Linear;
    // < 0 means "not measured": chord mode then falls back to held^-chord_gain_exp.
    std::vector<float> chordGains;
    std::vector<float> trims;                  // the trims.txt share of gains, linear
    std::vector<std::array<float, kLowPoints>> lowDb;   // .gains.low
};

static bool chordFileHas(const std::string& path, const std::string& name) {
    FILE* g = std::fopen(path.c_str(), "r");
    if (!g) return false;
    char line[512];
    bool found = false;
    while (!found && std::fgets(line, sizeof line, g)) {
        std::string text(line);
        const size_t split = text.find_last_of(" \t", text.find_last_not_of(" \t\r\n"));
        if (split != std::string::npos) {
            std::string n = text.substr(0, split);
            const size_t b = n.find_first_not_of(" \t");
            if (b != std::string::npos)
                found = n.substr(b, n.find_last_not_of(" \t") - b + 1) == name;
        }
    }
    std::fclose(g);
    return found;
}

// Leading decimal number of a patch file name ("29-brecker.vital" -> 29), or
// -1 when it does not start with a digit. Capped so a very long digit run
// cannot overflow.
static long patchSlotNumber(const std::string& name) {
    if (name.empty() || name[0] < '0' || name[0] > '9') return -1;
    long n = 0;
    for (size_t i = 0; i < name.size() && name[i] >= '0' && name[i] <= '9'; ++i) {
        n = n * 10 + (name[i] - '0');
        if (n > 1000000) break;
    }
    return n;
}

static bool patchFileLess(const std::string& a, const std::string& b) {
    const long na = patchSlotNumber(a), nb = patchSlotNumber(b);
    if (na != nb) {
        if (na < 0) return false;          // unnumbered after numbered
        if (nb < 0) return true;
        return na < nb;
    }
    return a < b;                          // "01-x" before "1-x", and ties by name
}

static PatchList scanPatches(const std::string& dir) {
    PatchList out;
    std::vector<std::string> files;
    if (DIR* d = opendir(dir.c_str())) {
        while (struct dirent* e = readdir(d)) {
            const std::string f = e->d_name;
            if (f.size() > 6 && f.rfind(".vital") == f.size() - 6)
                files.push_back(f);
        }
        closedir(d);
    }
    // Order by the leading slot number, then by name. A plain string sort
    // puts "100-foo" between "10-foo" and "11-foo", which scrambles Program
    // Change numbering as soon as the bank grows past 99 patches; files with
    // no leading number sort after the numbered ones, alphabetically.
    std::sort(files.begin(), files.end(), patchFileLess);
    for (const auto& f : files) {
        out.paths.push_back(dir + "/" + f);
        out.names.push_back(f.substr(0, f.size() - 6));
        out.gains.push_back(1.0f);
        out.chordGains.push_back(-1.0f);
        out.trims.push_back(1.0f);
        out.lowDb.push_back({});
    }
    if (out.paths.size() > 128)
        std::fprintf(stderr, "patches: %zu files in %s, but Program Change reaches only the "
                             "first 128 (the rest need patch_cc to step to)\n",
                     out.paths.size(), dir.c_str());
    // Apply loudness-normalization gains written by --normalize (name dB pairs),
    // then user taste adjustments from trims.txt (same format, added on top).
    auto applyDbFile = [&](const std::string& path, float limit) {
        FILE* g = std::fopen(path.c_str(), "r");
        if (!g) return;
        char line[512];
        while (std::fgets(line, sizeof line, g)) {   // line-by-line: comments/blank
            char* hash = std::strchr(line, '#');     // lines must not stop parsing
            if (hash) *hash = 0;
            // The dB value is the LAST token; everything before it is the name.
            // Splitting on the first space instead would silently drop every
            // patch whose filename contains one, and those arrive routinely
            // from the Samba share ("Soft Wind.vital").
            std::string text(line);
            const size_t end = text.find_last_not_of(" \t\r\n");
            if (end == std::string::npos) continue;
            text.resize(end + 1);
            const size_t split = text.find_last_of(" \t");
            if (split == std::string::npos) continue;
            char* parseEnd = nullptr;
            const double db = std::strtod(text.c_str() + split + 1, &parseEnd);
            if (parseEnd == text.c_str() + split + 1) continue;   // not a number
            std::string name = text.substr(0, split);
            const size_t begin = name.find_first_not_of(" \t");
            if (begin == std::string::npos) continue;
            name = name.substr(begin, name.find_last_not_of(" \t") - begin + 1);
            for (size_t i = 0; i < out.names.size(); ++i)
                if (out.names[i] == name)
                    out.gains[i] *= std::pow(10.0f, clampv(float(db), -limit, limit) * 0.05f);
        }
        std::fclose(g);
    };
    applyDbFile(dir + "/.gains", 15.0f);
    const std::vector<float> normGains = out.gains;
    applyDbFile(dir + "/trims.txt", 18.0f);
    for (size_t i = 0; i < out.gains.size(); ++i) out.trims[i] = out.gains[i] / normGains[i];
    // Low-note boost: "name dB dB dB", one value per kLowNotes entry.
    if (FILE* g = std::fopen((dir + "/.gains.low").c_str(), "r")) {
        char line[512];
        while (std::fgets(line, sizeof line, g)) {
            std::string text(line);
            float v[kLowPoints];
            int got = 0;
            while (got < kLowPoints) {                 // values are the last tokens
                const size_t end = text.find_last_not_of(" \t\r\n");
                if (end == std::string::npos) break;
                text.resize(end + 1);
                const size_t split = text.find_last_of(" \t");
                if (split == std::string::npos) break;
                v[kLowPoints - 1 - got++] = clampv(float(std::atof(text.c_str() + split + 1)), 0.0f, kLowMaxDb);
                text.resize(split);
            }
            if (got < kLowPoints) continue;
            for (size_t i = 0; i < out.names.size(); ++i)
                if (out.names[i] == text) std::copy(v, v + kLowPoints, out.lowDb[i].begin());
        }
        std::fclose(g);
    }
    // Chord levels are SET, not multiplied, and kept apart from .gains: they
    // apply only while chord mode is armed, on top of the patch gain above.
    // The file name must keep ".gains" in it -- patchwatch.sh ignores files
    // matching '\.gains', and anything else written here would retrigger it.
    {
        std::vector<float> saved = out.gains;
        std::fill(out.gains.begin(), out.gains.end(), 1.0f);
        applyDbFile(dir + "/.gains.chord", 24.0f);
        for (size_t i = 0; i < out.gains.size(); ++i)
            if (out.gains[i] != 1.0f || chordFileHas(dir + "/.gains.chord", out.names[i]))
                out.chordGains[i] = out.gains[i];
        out.gains = saved;
    }
    return out;
}

// Delay mix of the loaded patch at the bottom and top of the wheel; rest < 0
// means the wheel is the patch's own.
static std::atomic<float> g_delayRest{-1.0f}, g_delayFull{0.0f};

// Call right after loading a patch: turns its delay down to the resting mix and
// returns the wheel range, or {-1, 0} when the patch has no audible delay.
static std::array<float, 2> takeOverDelay(HostSynth& synth, const HostConfig& cfg) {
    auto& controls = synth.getControls();
    const auto on = controls.find("delay_on"), wet = controls.find("delay_dry_wet");
    if (!cfg.delay_wheel || on == controls.end() || wet == controls.end()
        || on->second->value() < 0.5f || wet->second->value() <= 0.0f) return {-1.0f, 0.0f};
    const float own = float(wet->second->value());
    const float rest = std::min(own, cfg.delay_rest);
    wet->second->set(rest);
    return {rest, std::max(own, cfg.delay_full)};
}

// Loader thread: applies patch changes off the RT path. loadFromFile()
// internally takes the synth CriticalSection (pauseProcessing), which the
// audio thread only tryEnter()s — so audio falls back to silence, never blocks.
static void loaderLoop(HostSynth& synth, const HostConfig& cfg, const PatchList& patches) {
    int osApplied = -1;        // chord-mode oversampling override currently in force, -1 none
    float osPatch = 1.0f;      // the patch's own value, restored when chord mode ends
    vital::Value* osCtl = nullptr;
    {
        auto it = synth.getControls().find("oversampling");
        if (it != synth.getControls().end()) osCtl = it->second;
    }
    while (g_running.load(std::memory_order_relaxed)) {
        const int want = g_requestedPatch.load(std::memory_order_acquire);
        if (want >= 0 && want != g_loadedPatch.load(std::memory_order_relaxed) &&
            want < int(patches.paths.size())) {
            const auto t0 = std::chrono::steady_clock::now();
            std::string error;
            juce::File file(juce::String(patches.paths[size_t(want)]));
            if (!synth.loadFromFile(file, error)) {
                std::fprintf(stderr, "patch: FAILED to load %s: %s\n",
                             patches.paths[size_t(want)].c_str(), error.c_str());
                g_loadedPatch.store(want, std::memory_order_release); // don't retry-loop
                continue;
            }
            // Host overrides while we still may touch controls safely.
            synth.pauseProcessing(true);
            if (cfg.oversampling >= 0) {
                auto& controls = synth.getControls();
                auto it = controls.find("oversampling");
                if (it != controls.end()) it->second->set(vital::mono_float(cfg.oversampling));
            }
            synth.getEngine()->checkOversampling();
            const auto delay = takeOverDelay(synth, cfg);
            g_delayFull.store(delay[1], std::memory_order_release);
            g_delayRest.store(delay[0], std::memory_order_release);
            synth.pauseProcessing(false);
            osApplied = -1;   // fresh patch: its own oversampling is in effect again
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            const float gain = patches.gains[size_t(want)];
            g_patchGain.store(gain, std::memory_order_release);
            for (int k = 0; k < kLowPoints; ++k)
                g_lowBoostDb[k].store(patches.lowDb[size_t(want)][size_t(k)], std::memory_order_release);
            g_chordPatchGain.store(patches.chordGains[size_t(want)], std::memory_order_release);
            g_loadedPatch.store(want, std::memory_order_release);
            const float chordG = patches.chordGains[size_t(want)];
            char chordInfo[48] = "";
            if (chordG >= 0.0f)
                std::snprintf(chordInfo, sizeof chordInfo, ", chord %+.1f dB", 20.0f * std::log10(std::max(chordG, 1e-6f)));
            std::fprintf(stderr, "patch %d/%zu: %s (%lld ms, norm %+.1f dB%s%s)\n", want + 1,
                         patches.names.size(), patches.names[size_t(want)].c_str(),
                         (long long)ms, 20.0f * std::log10(gain), chordInfo,
                         delay[0] >= 0.0f ? ", delay on mod wheel" : "");
        }
        // Chord-mode oversampling. Only after the patch the audio thread armed
        // chord mode on is actually loaded, so a load never undoes it unseen.
        {
            const int want = g_chordOsWant.load(std::memory_order_acquire);
            if (osCtl && want != osApplied) {
                synth.pauseProcessing(true);
                if (osApplied < 0) osPatch = osCtl->value();
                osCtl->set(want >= 0 ? vital::mono_float(want) : osPatch);
                synth.getEngine()->checkOversampling();
                synth.pauseProcessing(false);
                std::fprintf(stderr, "chord: oversampling %dx\n",
                             1 << int(want >= 0 ? want : int(osPatch)));
                osApplied = want;
            }
        }
        {
            static int loopLogged = -1;
            const int ls = g_loopState.load(std::memory_order_acquire);
            if (ls != loopLogged && ls >= 0) {
                static const char* const names[] = {"empty", "recording", "playing", "overdubbing", "stopped"};
                std::fprintf(stderr, "loop: %s\n", names[ls < 5 ? ls : 0]);
                loopLogged = ls;
            }
        }
        switch (g_chordEvent.exchange(0, std::memory_order_acq_rel)) {
        case 1:
            std::fprintf(stderr, "chord: on (polyphony %d -> %d, glide %s, gain n^-%.2f, trim %+.1f dB)\n",
                         g_chordSavedPoly.load(std::memory_order_relaxed),
                         std::max(g_chordSavedPoly.load(std::memory_order_relaxed), cfg.chord_polyphony),
                         cfg.chord_glide ? "kept" : "off", cfg.chord_gain_exp, cfg.chord_trim_db);
            break;
        case 2:
            std::fprintf(stderr, "chord: off (patch values restored)\n");
            break;
        }
        struct timespec ts{0, 50 * 1000 * 1000};
        nanosleep(&ts, nullptr);
    }
}

// Comma-separated preference list -> trimmed tokens, best first. Only the
// whitespace AROUND an entry is stripped: device names have internal spaces
// ("Cubilux HA-3", "midiBeam RX02"), and eating those made such an entry match
// nothing at all.
static std::vector<std::string> splitPrefs(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    auto flush = [&out, &cur]() {
        const size_t b = cur.find_first_not_of(" \t");
        if (b != std::string::npos) {
            const size_t e = cur.find_last_not_of(" \t");
            out.push_back(cur.substr(b, e - b + 1));
        }
        cur.clear();
    };
    for (char c : s) {
        if (c == ',') flush();
        else cur.push_back(c);
    }
    flush();
    return out;
}

// --------------------------------------------------------------- midi input
namespace midi_in {

bool isHardwareSource(snd_seq_t* seq, int client, int port) {
    if (client == SND_SEQ_CLIENT_SYSTEM) return false;
    snd_seq_client_info_t* cinfo = nullptr;
    snd_seq_client_info_alloca(&cinfo);
    if (snd_seq_get_any_client_info(seq, client, cinfo) < 0) return false;
    if (snd_seq_client_info_get_type(cinfo) != SND_SEQ_KERNEL_CLIENT) return false;
    if (std::strstr(snd_seq_client_info_get_name(cinfo), "Midi Through")) return false;
    snd_seq_port_info_t* pinfo = nullptr;
    snd_seq_port_info_alloca(&pinfo);
    if (snd_seq_get_any_port_info(seq, client, port, pinfo) < 0) return false;
    const unsigned caps = snd_seq_port_info_get_capability(pinfo);
    const unsigned need = SND_SEQ_PORT_CAP_READ | SND_SEQ_PORT_CAP_SUBS_READ;
    if ((caps & need) != need) return false;
    if (caps & SND_SEQ_PORT_CAP_NO_EXPORT) return false;
    return true;
}

// The rig has two possible controllers: the EWI on its own USB port, and a
// wireless receiver arriving through a generic USB-MIDI adapter. Only one may
// be subscribed at a time -- both at once would double every note -- so sources
// are ranked and the best one wins, re-evaluated on every hot-plug event.
struct MidiSource {
    int client = -1;
    int port = -1;
    int rank = INT_MAX;
    std::string name;
};

// Explicit preference entries match by case-insensitive substring and rank by
// position. A source matching no explicit entry takes the position of the "*"
// wildcard, or sorts last when the list has none. So "*,NuEVI" means "any other
// controller outranks the EWI", which needs no name for the adapter.
static int rankSource(const std::vector<std::string>& prefs, const std::string& name) {
    int star = int(prefs.size());
    for (size_t i = 0; i < prefs.size(); ++i) {
        if (prefs[i] == "*") { star = int(i); continue; }
        if (strcasestr(name.c_str(), prefs[i].c_str())) return int(i);
    }
    return star;
}

static std::string clientName(snd_seq_t* seq, int client) {
    snd_seq_client_info_t* cinfo = nullptr;
    snd_seq_client_info_alloca(&cinfo);
    if (snd_seq_get_any_client_info(seq, client, cinfo) < 0) return std::string();
    return std::string(snd_seq_client_info_get_name(cinfo));
}

// Subscribe to the highest-ranked hardware source available, dropping whatever
// was subscribed before. Silences the engine across the switch: a controller
// unplugged mid-note would otherwise leave that note sounding at full breath.
void selectSource(snd_seq_t* seq, int myPort, const std::vector<std::string>& prefs,
                  MidiSource& cur, SpscRing<1024>& ring, const HostConfig& cfg) {
    snd_seq_client_info_t* cinfo = nullptr;
    snd_seq_port_info_t* pinfo = nullptr;
    snd_seq_client_info_alloca(&cinfo);
    snd_seq_port_info_alloca(&pinfo);
    MidiSource best;
    snd_seq_client_info_set_client(cinfo, -1);
    while (snd_seq_query_next_client(seq, cinfo) == 0) {
        const int client = snd_seq_client_info_get_client(cinfo);
        snd_seq_port_info_set_client(pinfo, client);
        snd_seq_port_info_set_port(pinfo, -1);
        while (snd_seq_query_next_port(seq, pinfo) == 0) {
            const int port = snd_seq_port_info_get_port(pinfo);
            if (!isHardwareSource(seq, client, port)) continue;
            const std::string nm = clientName(seq, client);
            const int r = rankSource(prefs, nm);
            if (r < best.rank) { best.client = client; best.port = port; best.rank = r; best.name = nm; }
        }
    }
    if (best.client < 0) {
        if (cur.client >= 0) {
            std::fprintf(stderr, "midi: input gone (%s) — waiting for a controller\n",
                         cur.name.c_str());
            cur = MidiSource();
        }
        return;
    }
    if (best.client == cur.client && best.port == cur.port) return;

    if (cur.client >= 0)
        snd_seq_disconnect_from(seq, myPort, cur.client, cur.port);
    if (snd_seq_connect_from(seq, myPort, best.client, best.port) != 0) {
        std::fprintf(stderr, "midi: cannot subscribe %d:%d (%s)\n",
                     best.client, best.port, best.name.c_str());
        return;
    }
    // Drop any note/breath the outgoing controller left raised.
    ring.push({MidiMsg::CC, int16_t(cfg.breath_cc), 0});
    ring.push({MidiMsg::CC, 123, 0});
    if (cur.client >= 0)
        std::fprintf(stderr, "midi: input -> %d:%d (%s), replacing %s\n",
                     best.client, best.port, best.name.c_str(), cur.name.c_str());
    else
        std::fprintf(stderr, "midi: input -> %d:%d (%s)\n",
                     best.client, best.port, best.name.c_str());
    cur = best;
}

double nowSec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return double(ts.tv_sec) + double(ts.tv_nsec) * 1e-9;
}

const char* noteName(int n, char* buf) { // buf >= 16 chars
    static const char* names[12] = {"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};
    n &= 127;
    std::snprintf(buf, 16, "%s%d", names[n % 12], n / 12 - 1);
    return buf;
}

void logCC(int cc, int value, bool isBreath) {
    static double last[128] = {};
    static int lastVal[128];
    static bool init = false;
    if (!init) { for (int i = 0; i < 128; ++i) lastVal[i] = -1; init = true; }
    cc &= 127;
    const double t = nowSec();
    if (value == lastVal[cc]) return;
    if (value != 0 && value != 127 && t - last[cc] < 0.2) return;
    last[cc] = t; lastVal[cc] = value;
    if (isBreath) {
        const int bars = value * 20 / 127;
        char meter[24];
        for (int i = 0; i < 20; ++i) meter[i] = i < bars ? '#' : '-';
        meter[20] = 0;
        std::fprintf(stderr, "midi: breath cc%-3d %3d [%s]\n", cc, value, meter);
    } else {
        std::fprintf(stderr, "midi: cc%d = %d\n", cc, value);
    }
}

void logBend(int value) {
    static double last = 0.0;
    static int lastShown = 0;
    const int v = (value > -100 && value < 100) ? 0 : value;
    if (v == 0) {
        if (lastShown != 0) { std::fprintf(stderr, "midi: bend +0\n"); lastShown = 0; }
        return;
    }
    const double t = nowSec();
    if (t - last < 0.2) return;
    last = t; lastShown = v;
    std::fprintf(stderr, "midi: bend %+d\n", v);
}

void logAftertouch(int value) { // throttled like breath, 0/127 edges always shown
    static double last = 0.0;
    static int lastVal = -1;
    const double t = nowSec();
    if (value == lastVal) return;
    if (value != 0 && value != 127 && t - last < 0.2) return;
    last = t; lastVal = value;
    std::fprintf(stderr, "midi: aftertouch %3d\n", value);
}

int run(const HostConfig& cfg, const PatchList& patches, SpscRing<1024>& ring) {
    snd_seq_t* seq = nullptr;
    if (snd_seq_open(&seq, "default", SND_SEQ_OPEN_DUPLEX, 0) < 0) {
        std::fprintf(stderr, "midi: cannot open ALSA sequencer\n");
        return 1;
    }
    snd_seq_set_client_name(seq, "VitalSynth");
    snd_seq_nonblock(seq, 1);
    const int myPort = snd_seq_create_simple_port(
        seq, "input", SND_SEQ_PORT_CAP_WRITE | SND_SEQ_PORT_CAP_SUBS_WRITE,
        SND_SEQ_PORT_TYPE_MIDI_GENERIC | SND_SEQ_PORT_TYPE_SYNTHESIZER |
            SND_SEQ_PORT_TYPE_APPLICATION);
    if (myPort < 0) { snd_seq_close(seq); return 1; }
    if (snd_seq_connect_from(seq, myPort, SND_SEQ_CLIENT_SYSTEM,
                             SND_SEQ_PORT_SYSTEM_ANNOUNCE) < 0)
        std::fprintf(stderr, "midi: warning: no announce subscription (no hot-plug)\n");
    const std::vector<std::string> midiPrefs = splitPrefs(cfg.midi_prefer);
    MidiSource current;
    selectSource(seq, myPort, midiPrefs, current, ring, cfg);
    if (current.client < 0)
        std::fprintf(stderr, "midi: no controller connected yet — will attach on plug-in\n");
    std::fprintf(stderr, "midi: ready — breath CC%d -> macro1, %zu patches\n",
                 cfg.breath_cc, patches.names.size());

    long dropped = 0;
    int patchIdx = 0;
    int lastPatchCcVal = 0;
    const int patchCount = int(patches.names.size());
    auto selectPatch = [&](int idx) {
        if (patchCount <= 0) return;
        patchIdx = ((idx % patchCount) + patchCount) % patchCount;
        ring.push({MidiMsg::Patch, int16_t(patchIdx), 0});
    };

    const int npfd = snd_seq_poll_descriptors_count(seq, POLLIN);
    struct pollfd pfds[8];
    while (g_running.load(std::memory_order_relaxed)) {
        const int count = snd_seq_poll_descriptors(seq, pfds, npfd > 8 ? 8 : (unsigned)npfd, POLLIN);
        if (poll(pfds, nfds_t(count), 250) <= 0) continue;
        snd_seq_event_t* ev = nullptr;
        for (;;) {
            const int r = snd_seq_event_input(seq, &ev);
            if (r == -EAGAIN) break;
            if (r == -ENOSPC) {
                std::fprintf(stderr, "midi: input overrun — all notes off\n");
                ring.push({MidiMsg::AllOff, 0, 0});
                continue;
            }
            if (r < 0 || !ev) break;
            MidiMsg m{};
            bool send = false;
            switch (ev->type) {
            case SND_SEQ_EVENT_NOTEON:
                if (ev->data.note.velocity == 0)
                    m = {MidiMsg::NoteOff, int16_t(ev->data.note.note), 0};
                else
                    m = {MidiMsg::NoteOn, int16_t(ev->data.note.note),
                         int16_t(ev->data.note.velocity)};
                send = true;
                break;
            case SND_SEQ_EVENT_NOTEOFF:
                m = {MidiMsg::NoteOff, int16_t(ev->data.note.note), 0};
                send = true;
                break;
            case SND_SEQ_EVENT_CONTROLLER: {
                const int cc = int(ev->data.control.param);
                const int v = int(ev->data.control.value);
                if (cc == cfg.patch_cc) {
                    if (v >= 64 && lastPatchCcVal < 64) selectPatch(patchIdx + 1);
                    lastPatchCcVal = v;
                    break;
                }
                m = {MidiMsg::CC, int16_t(cc), int16_t(v)};
                send = true;
                break;
            }
            case SND_SEQ_EVENT_PITCHBEND:
                m = {MidiMsg::PitchBend, int16_t(ev->data.control.value), 0};
                send = true;
                break;
            case SND_SEQ_EVENT_CHANPRESS:      // channel aftertouch (breath-as-AT)
                m = {MidiMsg::ChanPressure, int16_t(ev->data.control.value), 0};
                send = true;
                break;
            case SND_SEQ_EVENT_KEYPRESS:       // poly aftertouch
                m = {MidiMsg::PolyPressure, int16_t(ev->data.note.note),
                     int16_t(ev->data.note.velocity)};
                send = true;
                break;
            case SND_SEQ_EVENT_PGMCHANGE:
                selectPatch(int(ev->data.control.value));
                break;
            case SND_SEQ_EVENT_PORT_START:
                // A newly plugged controller may outrank the current one.
                selectSource(seq, myPort, midiPrefs, current, ring, cfg);
                break;
            case SND_SEQ_EVENT_PORT_EXIT:
                // The subscription is already gone; forget it before re-ranking
                // so the fallback controller can be picked up.
                if (ev->data.addr.client == current.client &&
                    ev->data.addr.port == current.port)
                    current = MidiSource();
                selectSource(seq, myPort, midiPrefs, current, ring, cfg);
                break;
            default:
                break;
            }
            // Hand the event to the audio thread BEFORE logging it: the log writes
            // unbuffered into journald, and if that ever stalls the event in hand
            // would wait behind it. push() is wait-free and copies m, so the log
            // below still sees identical data.
            if (send && !ring.push(m) && ++dropped % 256 == 1)
                std::fprintf(stderr, "midi: ring full, dropped %ld events\n", dropped);
            if (send && cfg.log_midi) {
                char nb[16];
                switch (m.type) {
                case MidiMsg::NoteOn:
                    std::fprintf(stderr, "midi: note on  %-4s (%d) vel %d\n",
                                 noteName(m.a, nb), m.a, m.b);
                    break;
                case MidiMsg::NoteOff:
                    std::fprintf(stderr, "midi: note off %-4s (%d)\n", noteName(m.a, nb), m.a);
                    break;
                case MidiMsg::CC:
                    logCC(m.a, m.b, int(m.a) == cfg.breath_cc);
                    break;
                case MidiMsg::PitchBend:
                    logBend(m.a);
                    break;
                case MidiMsg::ChanPressure:
                    logAftertouch(m.a);
                    break;
                default: break;
                }
            }
        }
    }
    snd_seq_close(seq);
    return 0;
}

} // namespace midi_in

// --------------------------------------------------------------- audio out
namespace audio_out {

bool hasPlayback(snd_ctl_t* ctl) {
    snd_pcm_info_t* pinfo = nullptr;
    snd_pcm_info_alloca(&pinfo);
    int dev = -1;
    while (snd_ctl_pcm_next_device(ctl, &dev) == 0 && dev >= 0) {
        snd_pcm_info_set_device(pinfo, unsigned(dev));
        snd_pcm_info_set_subdevice(pinfo, 0);
        snd_pcm_info_set_stream(pinfo, SND_PCM_STREAM_PLAYBACK);
        if (snd_ctl_pcm_info(ctl, pinfo) == 0) return true;
    }
    return false;
}

std::string pickDevice(const HostConfig& cfg, bool verbose) {
    if (cfg.audio_device != "auto") return cfg.audio_device;
    struct Card { int index; std::string id, name, driver; };
    std::vector<Card> cards;
    int card = -1;
    while (snd_card_next(&card) == 0 && card >= 0) {
        char ctlName[32];
        std::snprintf(ctlName, sizeof ctlName, "hw:%d", card);
        snd_ctl_t* ctl = nullptr;
        if (snd_ctl_open(&ctl, ctlName, 0) < 0) continue;
        snd_ctl_card_info_t* info = nullptr;
        snd_ctl_card_info_alloca(&info);
        if (snd_ctl_card_info(ctl, info) == 0 && hasPlayback(ctl))
            cards.push_back({card,
                             snd_ctl_card_info_get_id(info),
                             snd_ctl_card_info_get_name(info),
                             snd_ctl_card_info_get_driver(info)});
        snd_ctl_close(ctl);
    }
    auto contains = [](const std::string& hay, const char* needle) {
        return strcasestr(hay.c_str(), needle) != nullptr;
    };

    // A USB DAC is identified by its ALSA driver ("USB-Audio"), never by whether
    // the vendor happened to put "USB" in the product name -- most don't, and a
    // name-substring test silently skips them (e.g. "Cubilux HA-3").
    const std::vector<std::string> prefs = splitPrefs(cfg.audio_prefer);
    const Card* best = nullptr;
    const char* why = nullptr;
    int bestRank = INT_MAX;
    for (const auto& c : cards) {
        if (!contains(c.driver, "usb")) continue;
        int rank = int(prefs.size());          // unlisted USB DACs sort last, but still win
        for (size_t i = 0; i < prefs.size(); ++i)
            if (contains(c.id, prefs[i].c_str()) || contains(c.name, prefs[i].c_str())) {
                rank = int(i);
                break;
            }
        if (rank < bestRank) { bestRank = rank; best = &c; why = "USB DAC"; }
    }
    if (!best)
        for (const auto& c : cards)
            if (contains(c.name, "headphone") || contains(c.driver, "bcm2835")) {
                best = &c; why = "headphone jack"; break;
            }
    if (!best)
        for (const auto& c : cards)
            if (contains(c.name, "hdmi") || contains(c.driver, "hdmi")) {
                best = &c; why = "HDMI"; break;
            }
    if (!best && !cards.empty()) { best = &cards.front(); why = "first available"; }
    if (!best) return "default";

    // Address the card by ID, not index: USB enumeration order changes between
    // boots and hot-plugs, and plughw:N,0 would then point at the wrong card.
    char dev[64];
    std::snprintf(dev, sizeof dev, "plughw:CARD=%s,DEV=0", best->id.c_str());
    if (verbose)
        std::fprintf(stderr, "audio: auto-selected %s [%s] (%s)\n",
                     dev, best->name.c_str(), why);
    return dev;
}

int run(const HostConfig& cfg, HostSynth& synth, SpscRing<1024>& ring) {
    snd_pcm_t* pcm = nullptr;
    std::string device;
    int err = -1;
    for (int attempt = 0; g_running.load() && attempt < 150; ++attempt) {
        device = pickDevice(cfg, attempt == 0);
        err = snd_pcm_open(&pcm, device.c_str(), SND_PCM_STREAM_PLAYBACK, 0);
        if (err == 0) break;
        if (attempt == 0)
            std::fprintf(stderr, "audio: open '%s' failed (%s), retrying...\n",
                         device.c_str(), snd_strerror(err));
        struct timespec ts{2, 0};
        nanosleep(&ts, nullptr);
    }
    if (err < 0 || !pcm) return 1;

    unsigned rate = unsigned(cfg.sample_rate);
    snd_pcm_uframes_t period = snd_pcm_uframes_t(cfg.period_frames);
    unsigned periods = unsigned(cfg.periods);
    snd_pcm_uframes_t bufferSize = 0;

    snd_pcm_hw_params_t* hw = nullptr;
    snd_pcm_hw_params_alloca(&hw);
    const char* stage = nullptr;
    if ((err = snd_pcm_hw_params_any(pcm, hw)) < 0) stage = "any";
    else if ((err = snd_pcm_hw_params_set_access(pcm, hw, SND_PCM_ACCESS_RW_INTERLEAVED)) < 0) stage = "access";
    else if ((err = snd_pcm_hw_params_set_format(pcm, hw, SND_PCM_FORMAT_S16_LE)) < 0) stage = "format";
    else if ((err = snd_pcm_hw_params_set_channels(pcm, hw, 2)) < 0) stage = "channels";
    else if ((err = snd_pcm_hw_params_set_rate_near(pcm, hw, &rate, nullptr)) < 0) stage = "rate";
    else if ((err = snd_pcm_hw_params_set_period_size_near(pcm, hw, &period, nullptr)) < 0) stage = "period";
    else if ((err = snd_pcm_hw_params_set_periods_near(pcm, hw, &periods, nullptr)) < 0) stage = "periods";
    else if ((err = snd_pcm_hw_params(pcm, hw)) < 0) stage = "commit";
    if (stage) {
        std::fprintf(stderr, "audio: hw_params (%s): %s\n", stage, snd_strerror(err));
        snd_pcm_close(pcm);
        return 1;
    }
    snd_pcm_hw_params_get_rate(hw, &rate, nullptr);
    snd_pcm_hw_params_get_period_size(hw, &period, nullptr);
    snd_pcm_hw_params_get_buffer_size(hw, &bufferSize);

    // ALSA's post-hw_params default is start_threshold = 1, so playback restarts
    // with as little as one period queued -- including after every recover()
    // below, which is how a single xrun cascades. Start on a full buffer instead.
    // Placed after the get_*() calls above: with bufferSize still 0 this would set
    // stop_threshold = 0, and writei would then return -EPIPE forever.
    // stop_threshold is left at buffer_size deliberately: snd-usb-audio disables
    // its low-latency playback path when stop_threshold > buffer_size.
    {
        snd_pcm_sw_params_t* sw = nullptr;
        snd_pcm_sw_params_alloca(&sw);
        if (snd_pcm_sw_params_current(pcm, sw) == 0) {
            snd_pcm_sw_params_set_start_threshold(pcm, sw, bufferSize);
            snd_pcm_sw_params_set_avail_min(pcm, sw, period);
            snd_pcm_sw_params_set_stop_threshold(pcm, sw, bufferSize);
            if (snd_pcm_sw_params(pcm, sw) < 0)
                std::fprintf(stderr, "audio: sw_params failed (using defaults)\n");
        }
    }
    std::fprintf(stderr, "audio: %s @ %u Hz, period %lu x %lu buffer (%.1f ms)\n",
                 device.c_str(), rate, (unsigned long)period, (unsigned long)bufferSize,
                 1000.0 * double(bufferSize) / double(rate));

    // Engine setup for the negotiated rate (audio thread not yet RT-hot).
    vital::SoundEngine* eng = synth.getEngine();
    synth.pauseProcessing(true);
    eng->setSampleRate(int(rate));
    eng->updateAllModulationSwitches();
    eng->setBpm(120.0f);
    synth.pauseProcessing(false);

    vital::Value* macro1 = nullptr;
    vital::Value* modWheelCtl = nullptr;
    vital::Value* delayWetCtl = nullptr;
    float wheel = 0.0f, wheelSm = 0.0f, wheelSent = -1.0f;
    vital::Value* pitchWheelCtl = nullptr;
    {
        auto& controls = synth.getControls();
        auto it = controls.find("macro_control_1");
        if (it != controls.end()) macro1 = it->second;
        it = controls.find("mod_wheel");
        if (it != controls.end()) modWheelCtl = it->second;
        it = controls.find("delay_dry_wet");
        if (it != controls.end()) delayWetCtl = it->second;
        it = controls.find("pitch_wheel");
        if (it != controls.end()) pitchWheelCtl = it->second;
    }
    vital::Value* polyphonyCtl = nullptr;
    vital::Value* portaTimeCtl = nullptr;
    vital::Value* velTrackCtl = nullptr;
    {
        auto& controls = synth.getControls();
        auto it = controls.find("polyphony");
        if (it != controls.end()) polyphonyCtl = it->second;
        it = controls.find("portamento_time");
        if (it != controls.end()) portaTimeCtl = it->second;
        it = controls.find("velocity_track");
        if (it != controls.end()) velTrackCtl = it->second;
    }

    // Chord mode state (see HostConfig::chord_cc). Only touched on this thread.
    bool chordOn = false;            // armed, as last reported by the EWI
    bool chordApplied = false;       // patch controls currently overridden
    int chordAppliedPatch = -1;      // patch the override was applied to
    float savedPolyphony = 1.0f, savedPortaTime = -10.0f, savedVelTrack = 0.0f;
    // chord_balance: the loudest velocity of the chord being played. Reset by
    // the first note-on after every note was released, so it is the melody's
    // velocity in PLAY MEL (the EWI sends it first).
    int chordVelRef = 127;
    bool held[128] = {};
    int heldCount = 0;
    float chordGain = 1.0f;          // smoothed output scale
    const float chordTrim = std::pow(10.0f, cfg.chord_trim_db * 0.05f);
    // ~15 ms one-pole: chord notes arrive over ~4 ms on DIN, so the gain settles
    // during the attack instead of stepping, and never clicks.
    const float chordGainCoef = 1.0f - std::exp(-1.0f / (0.015f * float(rate)));
    // Each held note's level relative to its chord (chord_balance), and their
    // energy: the chord's loudness in "equal voices" (a melody and three
    // harmony notes at 0.6 are about 2), which the chord gain compensates.
    float heldAmp[128] = {};
    float heldEnergy = 0.0f;
    unsigned heldSeq[128] = {};      // press order, to find the note a mono patch is sounding
    unsigned noteSeq = 0;
    int soundingNote = -1;           // newest held note; kept through the release
    LowShaper lowShaper{int(rate)};
    float lastHeldF = 1.0f;          // chord size the gain was last set for
    // chord_legato: note-offs waiting to be taken over by a note-on.
    struct PendingOff { int note; double at; };
    PendingOff pendOff[16];
    int pendN = 0;
    auto releaseHeld = [&](int note) {
        if (note >= 0 && note < 128 && held[note]) {
            held[note] = false;
            --heldCount;
            if (note == soundingNote && heldCount) {
                unsigned newest = 0;
                for (int k = 0; k < 128; ++k)
                    if (held[k] && heldSeq[k] > newest) { newest = heldSeq[k]; soundingNote = k; }
            }
            heldEnergy = heldCount ? std::max(0.0f, heldEnergy - heldAmp[note] * heldAmp[note]) : 0.0f;
        }
    };
    auto flushPending = [&](double olderThan) { // real note-offs for the ones nobody took
        int k = 0;
        for (int i = 0; i < pendN; ++i) {
            if (pendOff[i].at <= olderThan) {
                eng->noteOff(pendOff[i].note, 0.0f, 0, 0);
                releaseHeld(pendOff[i].note);
            } else {
                pendOff[k++] = pendOff[i];
            }
        }
        pendN = k;
    };
    auto clearHeld = [&]() {
        std::fill(std::begin(held), std::end(held), false);
        heldCount = 0;
        heldEnergy = 0.0f;
    };

    // Looper: all its memory is taken here, before the thread goes real-time.
    static Looper looper;
    if (cfg.loop_cc >= 0) {
        if (looper.init(int(rate), cfg.loop_max_seconds, cfg.loop_level_db, cfg.loop_undo_seconds))
            std::fprintf(stderr, "loop: ready on CC%d (volume CC%d), up to %.0f s, undo pool %.0f s\n", cfg.loop_cc,
                         cfg.loop_vol_cc, cfg.loop_max_seconds, std::max(cfg.loop_max_seconds, cfg.loop_undo_seconds));
        else
            std::fprintf(stderr, "loop: not enough memory for %.0f s, looper off\n", cfg.loop_max_seconds);
    }
    int loopChanges = looper.changes();

    struct sched_param sp{};
    sp.sched_priority = 80;
    if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) != 0)
        std::fprintf(stderr, "audio: warning: SCHED_FIFO unavailable\n");

    const int n = int(period);
    std::vector<int16_t> frames(size_t(n) * 2);
    uint32_t dither = 0x12345678u;
    long xruns = 0;
    int fatalErr = 0;

    const float masterGain = std::pow(10.0f, cfg.master_gain_db * 0.05f);
    const float limiterThresh = cfg.limiter_thresh;
    float limiterGain = 1.0f;
    const float limiterRelease = 1.0f - std::exp(-1.0f / (0.050f * float(rate)));
    // Keep-awake sine ("magic circle" oscillator: two multiplies a sample and
    // amplitude-stable forever). Added after the limiter so it never moves the
    // limiter and the looper never records it.
    // The sine output peaks at kaC(0) / cos(w/2), which is 1 at low frequencies
    // but +11 dB at 20 kHz / 48 kHz, so the start value is scaled to compensate.
    const float kaHalfW = 3.14159265f * std::min(cfg.keepalive_hz, 0.45f * float(rate)) / float(rate);
    const float kaEps = 2.0f * std::sin(kaHalfW);
    float kaS = 0.0f;
    float kaC = cfg.keepalive_hz > 0.0f ? std::pow(10.0f, cfg.keepalive_db * 0.05f) * std::cos(kaHalfW) : 0.0f;
    float breathTarget = 0.0f, breathSm = 0.0f;
    // Exact one-pole coefficient per chunk. The old form used the Euler
    // linearisation coef = chunk / (tau * rate), whose error grows as tau
    // shrinks -- 8.6% at 8 ms but 24% at 3 ms, reaching total bypass at
    // tau == chunk -- so the knob got less honest exactly where it is tuned.
    // It also silently tracked period_frames. chunk takes at most two values
    // for a negotiated period, so precompute both and keep expf() off the RT path.
    const int chunkFull = std::min(n, vital::kMaxBufferSize);
    const int chunkTail = n % vital::kMaxBufferSize;      // 0 when n divides evenly
    const float breathTauFrames = cfg.breath_smooth_ms * 0.001f * float(rate);
    const float breathCoefFull = 1.0f - std::exp(-float(chunkFull) / breathTauFrames);
    const float breathCoefTail = chunkTail
        ? 1.0f - std::exp(-float(chunkTail) / breathTauFrames) : breathCoefFull;
    double timeSec = 0.0;
    const double invRate = 1.0 / double(rate);
    const int stride = vital::poly_float::kSize;

    { MidiMsg m; while (ring.pop(m)) {} } // discard boot-window backlog

    while (g_running.load(std::memory_order_relaxed)) {
        MidiMsg m;
        while (ring.pop(m)) {
            switch (m.type) {
            case MidiMsg::NoteOn: {
                float vel = float(m.b) * (1.0f / 127.0f);
                if (chordOn && cfg.chord_balance) {
                    // A new chord: nothing held except voices about to be taken over.
                    if (heldCount - pendN <= 0 || int(m.b) > chordVelRef) chordVelRef = std::max(1, int(m.b));
                    vel = float(m.b) / float(chordVelRef); // the loudest note of the chord at full level
                }
                int from = -1;
                if (chordOn && cfg.chord_legato && pendN > 0 && heldCount >= 2) {
                    int best = 0;
                    for (int i = 1; i < pendN; ++i)
                        if (std::abs(pendOff[i].note - int(m.a)) < std::abs(pendOff[best].note - int(m.a))) best = i;
                    from = pendOff[best].note;
                    pendOff[best] = pendOff[--pendN];
                }
                if (from >= 0) {
                    eng->legatoMove(from, m.a, vel, 0, 0); // glide that voice over, no retrigger
                    releaseHeld(from);
                } else {
                    eng->noteOn(m.a, vel, 0, 0);
                }
                if (m.a >= 0 && m.a < 128) {
                    heldSeq[m.a] = ++noteSeq;
                    soundingNote = m.a;
                }
                if (m.a >= 0 && m.a < 128 && !held[m.a]) {
                    held[m.a] = true;
                    ++heldCount;
                    heldAmp[m.a] = (chordOn && cfg.chord_balance) ? std::min(1.0f, vel) : 1.0f;
                    heldEnergy += heldAmp[m.a] * heldAmp[m.a];
                }
                break;
            }
            case MidiMsg::NoteOff: {
                bool pending = false;
                for (int i = 0; i < pendN; ++i) pending |= pendOff[i].note == int(m.a);
                if (pending) break;
                if (chordOn && cfg.chord_legato && m.a >= 0 && m.a < 128 && held[m.a] && pendN < 16) {
                    pendOff[pendN++] = {int(m.a), timeSec}; // may be taken over by the next note-on
                    break;
                }
                eng->noteOff(m.a, 0.0f, 0, 0);
                releaseHeld(m.a);
                break;
            }
            case MidiMsg::CC:
                if (int(m.a) == cfg.chord_cc && cfg.chord_cc >= 0) chordOn = m.b >= 64;
                else if (int(m.a) == cfg.loop_cc && cfg.loop_cc >= 0) looper.command(m.b);
                else if (int(m.a) == cfg.loop_vol_cc && cfg.loop_vol_cc >= 0)
                    looper.setVolume(m.b == 0 ? 0.0f : std::pow(10.0f, float(int(m.b) - 100) * 0.025f));
                else if (int(m.a) == cfg.breath_cc) breathTarget = float(m.b) * (1.0f / 127.0f);
                else if (m.a == 1) wheel = float(m.b) * (1.0f / 127.0f);   // applied below
                else if (m.a == 64) { if (m.b >= 64) eng->sustainOn(0); else eng->sustainOff(0, 0); }
                else if (m.a == 120) { eng->allSoundsOff(); clearHeld(); pendN = 0; }
                else if (m.a == 123) { eng->allNotesOff(0, 0); clearHeld(); pendN = 0; }
                break;
            case MidiMsg::PitchBend: {
                const float v = float(m.a) * (1.0f / 8192.0f);
                eng->setZonedPitchWheel(v, 0, 0);
                if (pitchWheelCtl) pitchWheelCtl->set(v); // "pitch_wheel" mod source
                break;
            }
            case MidiMsg::ChanPressure:
                eng->setChannelAftertouch(0, float(m.a) * (1.0f / 127.0f), 0);
                break;
            case MidiMsg::PolyPressure:
                eng->setAftertouch(float(m.a), float(m.b) * (1.0f / 127.0f), 0, 0);
                break;
            case MidiMsg::AllOff: eng->allNotesOff(0, 0); clearHeld(); break;
            case MidiMsg::SoundsOff: eng->allSoundsOff(); clearHeld(); break;
            case MidiMsg::Patch:
                g_requestedPatch.store(m.a, std::memory_order_release);
                break;
            }
        }

        looper.service();
        if (looper.changes() != loopChanges) {
            loopChanges = looper.changes();
            g_loopState.store(int(looper.state()), std::memory_order_release);
        }

        // Limiter, dither and 16-bit conversion for one output frame.
        auto emit = [&](int fi, float l, float r) {
            // instant-attack peak limiter shared across channels
            const float peak = std::max(std::fabs(l), std::fabs(r));
            if (peak * limiterGain > limiterThresh) limiterGain = limiterThresh / peak;
            else limiterGain += limiterRelease * (1.0f - limiterGain);
            l *= limiterGain; r *= limiterGain;
            kaS += kaEps * kaC; kaC -= kaEps * kaS;
            l += kaS; r += kaS;
            dither = dither * 1664525u + 1013904223u;
            const float r1 = float(dither >> 9) * (1.0f / 8388608.0f);
            dither = dither * 1664525u + 1013904223u;
            const float r2 = float(dither >> 9) * (1.0f / 8388608.0f);
            const float tpdf = r1 - r2;
            frames[size_t(fi)] = int16_t(std::lrintf(
                clampv(l * 32767.0f + tpdf, -32768.0f, 32767.0f)));
            frames[size_t(fi) + 1] = int16_t(std::lrintf(
                clampv(r * 32767.0f + tpdf, -32768.0f, 32767.0f)));
        };

        // chord_legato: note-offs nobody took over within chord_legato_ms are
        // note-offs after all (all at once when chord mode is off).
        if (pendN) flushPending(chordOn && cfg.chord_legato ? timeSec - cfg.chord_legato_ms * 0.001 : 1e300);

        // Render the period in engine-sized chunks (kMaxBufferSize = 128).
        bool rendered = false;
        if (synth.getCriticalSection().tryEnter()) {
            // Chord-mode control override, applied inside the critical section so
            // it cannot interleave with a patch load. A patch load resets every
            // control to the patch's values, so re-save and re-apply after one.
            {
                const int loaded = g_loadedPatch.load(std::memory_order_acquire);
                if (chordApplied && (!chordOn || loaded != chordAppliedPatch)) {
                    if (loaded == chordAppliedPatch) {   // disarmed: give the patch its values back
                        if (polyphonyCtl) polyphonyCtl->set(savedPolyphony);
                        if (portaTimeCtl) portaTimeCtl->set(savedPortaTime);
                        if (velTrackCtl && cfg.chord_balance) velTrackCtl->set(savedVelTrack);
                    }
                    chordApplied = false;
                    if (!chordOn) {
                        g_chordOsWant.store(-1, std::memory_order_release);
                        g_chordEvent.store(2, std::memory_order_release);
                    }
                }
                if (chordOn && !chordApplied) {
                    savedPolyphony = polyphonyCtl ? polyphonyCtl->value() : 1.0f;
                    savedPortaTime = portaTimeCtl ? portaTimeCtl->value() : -10.0f;
                    savedVelTrack = velTrackCtl ? velTrackCtl->value() : 0.0f;
                    if (velTrackCtl && cfg.chord_balance) velTrackCtl->set(1.0f);
                    if (polyphonyCtl && savedPolyphony < float(cfg.chord_polyphony))
                        polyphonyCtl->set(float(cfg.chord_polyphony));
                    if (portaTimeCtl && !cfg.chord_glide) portaTimeCtl->set(-10.0f);
                    chordApplied = true;
                    chordAppliedPatch = loaded;
                    g_chordSavedPoly.store(int(savedPolyphony), std::memory_order_relaxed);
                    g_chordOsWant.store(cfg.chord_oversampling, std::memory_order_release);
                    g_chordEvent.store(1, std::memory_order_release);   // logged by the loader thread, not here (RT)
                }
            }
            // Measured per-patch chord level (calibrated on 4-note chords) when the
            // patch has one, scaled by voice count around 4 so 5-note SOLO voicings
            // still come down a little; otherwise the flat held^-exp estimate.
            const float measuredChord = g_chordPatchGain.load(std::memory_order_acquire);
            // Loudness in equal voices: the note count when every voice is
            // equal (PLAY ROOT), less when the harmony is softer (PLAY MEL).
            // With nothing held - the moment between one chord's note-offs and
            // the next one's note-ons, or release tails - keep the last
            // chord's level: jumping to one voice's level there swells the
            // releasing chord and thumps the next attack.
            if (heldCount > 0) lastHeldF = std::max(heldEnergy, 1.0f);
            const float heldF = lastHeldF;
            const float chordGainTarget = !chordOn ? 1.0f
                : chordTrim * (measuredChord >= 0.0f
                                   ? measuredChord * std::pow(heldF * 0.25f, -cfg.chord_gain_exp)
                                   : std::pow(heldF, -cfg.chord_gain_exp));
            // Mod wheel: the delay on patches that have one, else the patch's own.
            {
                const float rest = g_delayRest.load(std::memory_order_acquire);
                const float own = rest >= 0.0f ? 0.0f : wheel;
                if (own != wheelSent) {
                    // Vital feeds mod wheel through BOTH the per-channel engine
                    // call and the "mod_wheel" control (the mod-matrix source).
                    eng->setModWheelAllChannels(own);
                    if (modWheelCtl) modWheelCtl->set(own);
                    wheelSent = own;
                }
                wheelSm += (wheel - wheelSm) * std::min(1.0f, float(n) / (0.02f * float(rate)));
                if (rest >= 0.0f && delayWetCtl)
                    delayWetCtl->set(rest + (g_delayFull.load(std::memory_order_acquire) - rest) * wheelSm);
            }
            synth.processModulationChanges();
            const float patchGain = g_patchGain.load(std::memory_order_acquire);
            // Low-note boost follows the sounding note (single notes only: chord
            // levels have their own measurement).
            float lowTarget = 1.0f;
            if (!chordOn && soundingNote >= 0 && cfg.low_note_boost > 0.0f) {
                float db[kLowPoints];
                for (int k = 0; k < kLowPoints; ++k) db[k] = g_lowBoostDb[k].load(std::memory_order_acquire);
                lowTarget = std::pow(10.0f, 0.05f * cfg.low_note_boost * lowBoostAt(db, soundingNote));
            }
            int done = 0;
            while (done < n) {
                const int chunk = std::min(n - done, vital::kMaxBufferSize);
                // smooth breath -> macro1 at chunk rate
                {
                    // 1 - exp(-x) is in (0,1] by construction, so the recursion below
                    // cannot overshoot and needs no clamp.
                    const float coef = (chunk == chunkFull) ? breathCoefFull : breathCoefTail;
                    breathSm += coef * (breathTarget - breathSm);
                    if (macro1) macro1->set(breathSm);
                    // Replicate a DAW rig where breath also drove channel
                    // aftertouch — many patches modulate from AT, not macro1.
                    if (cfg.breath_to_at) eng->setChannelAftertouch(0, breathSm, 0);
                }
                eng->correctToTime(timeSec);
                eng->process(chunk);
                const float* out = reinterpret_cast<const float*>(eng->output(0)->buffer);
                for (int i = 0; i < chunk; ++i) {
                    chordGain += chordGainCoef * (chordGainTarget - chordGain);
                    // Dry level: loudness-normalised, chord-compensated, before the
                    // master gain - the level the looper records and plays back at.
                    const float g = patchGain * chordGain;
                    float dl = out[size_t(stride) * size_t(i)] * g;
                    float dr = out[size_t(stride) * size_t(i) + 1] * g;
                    lowShaper.process(lowTarget, dl, dr);
                    float ll, lr;
                    looper.process(dl, dr, ll, lr);
                    emit((done + i) * 2, (dl + ll) * masterGain, (dr + lr) * masterGain);
                }
                timeSec += chunk * invRate;
                done += chunk;
            }
            synth.getCriticalSection().exit();
            rendered = true;
        }
        if (!rendered) {
            // Synth busy (patch loading): silence from it, but the loop keeps
            // time and keeps playing.
            for (int i = 0; i < n; ++i) {
                float ll, lr;
                looper.process(0.0f, 0.0f, ll, lr);
                emit(i * 2, ll * masterGain, lr * masterGain);
            }
            timeSec += n * invRate;
        }

        int done = 0;
        while (done < n && g_running.load(std::memory_order_relaxed)) {
            snd_pcm_sframes_t w = snd_pcm_writei(pcm, frames.data() + size_t(done) * 2,
                                                 snd_pcm_uframes_t(n - done));
            if (w >= 0) { done += int(w); continue; }
            ++xruns;
            // Report the first one and then every power of two, so a steady
            // trickle stays visible without ever flooding the RT path.
            if ((xruns & (xruns - 1)) == 0)
                std::fprintf(stderr, "audio: xrun (%ld so far)\n", xruns);
            w = snd_pcm_recover(pcm, int(w), 1);
            if (w < 0) { fatalErr = int(w); break; }
        }
        if (fatalErr) break;
    }

    if (xruns > 0) std::fprintf(stderr, "audio: %ld xrun(s) total\n", xruns);
    if (fatalErr) std::fprintf(stderr, "audio: unrecoverable: %s\n", snd_strerror(fatalErr));
    snd_pcm_drain(pcm);
    snd_pcm_close(pcm);
    return fatalErr ? 1 : 0;
}

} // namespace audio_out

// ------------------------------------------------------------- --normalize
// Render each patch offline across the EWI's playing range and write per-patch
// gain corrections to <patch_dir>/.gains. Runs as a separate process; no audio
// device.
//
// Only new or edited patches are rendered. Every measurement is kept in
// .gains.measured, keyed by the patch file's CONTENT (so renaming or
// renumbering costs nothing), and gains are worked out against the fixed levels
// in .gains.baseline rather than against whatever else is in the bank. Adding a
// patch therefore never moves the others. Delete .gains.measured to render
// everything again; delete .gains.baseline to choose new levels from the bank.
//
// WHY THIS IS NOT PLAIN BS.1770. A single K-weighted energy integral says a
// sine and a dense saw at the same energy are equally loud. Ears disagree by
// up to 15 dB, because loudness sums across critical bands: energy spread over
// many bands is far louder than the same energy in one. Measured over this
// patch bank, K-weighted energy ranked patches against perceived (ISO 532-1
// Zwicker) loudness at rho=0.26 and left a 21.6 dB spread in apparent volume
// after "normalization". Splitting the same K-weighted signal into the ear's 24
// critical (Bark) bands, spreading each into its neighbours and summing E^0.30
// is what every loudness model does. The exponent, spreading and time window
// were fit against time-varying Zwicker loudness of all 128 patches as played
// (2026-12-23): 0.46 dB residual, 1.8 dB worst. The earlier 6-band version read
// 01-saw-lead 0.9 dB off, and averaging the held note made plucks 5-8 dB hot.
struct Biquad {
    double b0, b1, b2, a1, a2, z1 = 0.0, z2 = 0.0;
    inline double process(double x) {
        const double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return y;
    }
    void reset() { z1 = z2 = 0.0; }
};

// Canonical BS.1770 K-weighting coefficients for 48 kHz.
static Biquad makeKShelf() { return {1.53512485958697, -2.69169618940638, 1.19839281085285,
                                     -1.69065929318241, 0.73248077421585}; }
static Biquad makeKHighpass() { return {1.0, -2.0, 1.0,
                                        -1.99004745483398, 0.99007225036621}; }

// Loudness model constants, all fit offline against ISO 532-1 Zwicker loudness
// (see tools/ in the analysis run). Changing any of them invalidates that fit.
namespace loudness {
constexpr int kFftOrder = 13;                       // 8192-point analysis
constexpr int kFftSize = 1 << kFftOrder;
constexpr int kHop = kFftSize / 2;                  // 50% overlap (Welch)
constexpr double kExponent = 0.30;                  // band-summation compression
constexpr int kWindows = 4;                         // loudest moment: ~0.4 s of overlapping windows
// Bark band edges in Hz; the top band runs to Nyquist.
constexpr int kBandCount = 24;
constexpr double kBandEdges[kBandCount + 1] = {
    0, 100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480, 1720, 2000,
    2320, 2700, 3150, 3700, 4400, 5300, 6400, 7700, 9500, 12000, 24000};
// What the ear loses at low frequencies beyond the K-weighting's gentle
// high-pass, in dB: roughly the 80-phon equal-loudness contour minus K, kept on
// the conservative side. Used only for the low-note boost: the K-weighted model
// calls a 60 Hz note "on target" that is plainly quieter to listen to.
inline double earLowLossDb(double hz) {
    constexpr double f[] = {30, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500};
    constexpr double d[] = {18, 14, 12, 10, 8, 6.5, 5, 3.5, 2.5, 1.7, 1.0, 0.5, 0};
    if (hz <= f[0]) return d[0];
    for (int i = 1; i < 13; ++i)
        if (hz <= f[i]) return d[i - 1] + (d[i] - d[i - 1]) * std::log(hz / f[i - 1]) / std::log(f[i] / f[i - 1]);
    return 0.0;
}
// Excitation spreads across neighbouring auditory filters, so a pure tone is
// not confined to one band the way a rectangular split implies. Without this,
// the model treated a sine as maximally narrowband and over-boosted it by 6.5 dB
// (24-theremin-whistle).
constexpr double kSpreadDbPerBand = 7.5;
// Playing grid: 5 registers spanning the EWI's usable range (D#2..D#6 in
// concert terms) x 4 breath positions, weighted toward where playing happens.
constexpr int kNotes[5] = {39, 51, 63, 75, 87};
constexpr float kNoteWeights[5] = {0.7f, 1.0f, 1.0f, 1.0f, 0.6f};
constexpr float kBreaths[4] = {0.30f, 0.55f, 0.80f, 1.00f};
// Level is judged where playing happens, at medium to full breath. Counting soft
// breath made patches that barely react to it look loud and left them 4-5 dB
// quiet once played normally.
constexpr float kBreathWeights[4] = {0.0f, 0.5f, 1.0f, 1.0f};
constexpr float kSettleSec = 0.4f;                  // skipped: attack + filter settle
constexpr float kMeasureSec = 1.2f;                 // measured sustain window
// Plucked patches start every note at a random phase, so one attack's peak is
// luck: it varied by up to 4 dB between runs and set the gain of every patch
// short of headroom. Strike each note this often and take a high but typical
// one; the rare taller attack is a few ms of limiting.
constexpr int kAttackRepeats = 8;
constexpr double kAttackPercentile = 0.75;
// Headroom is budgeted against two separate ceilings, because the live limiter
// (0.95, instant attack, 50 ms release) treats sustained and transient level
// very differently. Sustained content above the threshold means CONTINUOUS gain
// reduction — pumping, and the whole patch ducked. A note attack above it is a
// few milliseconds of limiting, which is what a limiter is for.
constexpr double kSustainCeilingDb = -1.0;          // sustained level ceiling
// The grid samples 5 notes but the player can hold any note. Sustained level
// between grid points measured at most 1.15 dB above the sampled notes over
// this bank (mean 0.23, p90 0.89), so a small margin covers the gap.
constexpr double kSustainGridMarginDb = 1.5;
// Transient ceiling: attacks may cross the limiter threshold, but only so far
// before the attack is audibly blunted and the 50 ms release ducks the note
// behind it. The grid also renders isolated notes, while real playing sums a
// release tail into the next attack (measured +1.3 dB mean, +4.3 dB worst).
constexpr double kLimiterThreshDb = -0.45;          // 0.95 in dBFS
constexpr double kTransientAllowanceDb = 3.0;       // brief limiting is inaudible
constexpr double kLegatoSummationDb = 2.0;          // note-to-note overlap the grid misses
constexpr double kTruePeakCeilingDb =
    kLimiterThreshDb + kTransientAllowanceDb - kLegatoSummationDb;
constexpr double kMaxTargetDrop = 2.5;              // dB the bank may lose to a quiet patch
constexpr float kGainLimitDb = 15.0f;               // .gains parser clamps here too
// A grid cell this far below the patch's own loudest cell is inaudible in
// context; averaging it in the dB domain at full weight would let a dead
// corner of the keyboard dominate the patch's loudness (it cost 22-reese-growl
// 5.9 dB, enough to drag the whole bank's target down with it).
constexpr double kAudibleRangeDb = 40.0;
// Chord grid for chord-mode levels: four-note seventh chords in the register
// the NuEVI chord voicer actually uses (upper structures C3..C5, top voice
// Bb3..B4), at the velocity chord mode sends for a 4-note voicing (~117/sqrt 4).
constexpr int kChords[3][4] = {{50, 53, 57, 60}, {53, 57, 60, 64}, {55, 59, 62, 65}};
constexpr float kChordBreaths[3] = {0.55f, 0.80f, 1.00f};
constexpr float kChordVelocity = 58.0f / 127.0f;
constexpr float kChordGainLimitDb = 24.0f;          // .gains.chord parser clamps here too
}

// Accumulates Welch-averaged band energies of the K-weighted signal, and the
// band-summed loudness L = 10*log10(sum_b E_b^a)/a. That scaling makes L move
// exactly 1:1 with dB of applied gain (E scales by g^2), so a gain solve on L
// is a plain subtraction.
class BandLoudness {
public:
    BandLoudness() : fft_(loudness::kFftOrder) {
        window_.resize(loudness::kFftSize);
        for (int i = 0; i < loudness::kFftSize; ++i)   // periodic Hann
            window_[size_t(i)] = 0.5 - 0.5 * std::cos(2.0 * M_PI * i / loudness::kFftSize);
        double sumSq = 0.0;
        for (double w : window_) sumSq += w * w;
        windowPower_ = sumSq / double(loudness::kFftSize);
        for (int bin = 0; bin <= loudness::kFftSize / 2; ++bin)
            earWeight_.push_back(std::pow(10.0, -0.1 * loudness::earLowLossDb(bin * 48000.0 / loudness::kFftSize)));
        reset();
    }
    void reset() {
        pending_.clear();
        recent_.assign(loudness::kWindows, std::vector<double>(loudness::kBandCount, 0.0));   // silence
        earRecent_ = recent_;                                                                   // before the note
        next_ = 0;
        loudest_ = earLoudest_ = -200.0;
    }
    void push(double sample) {
        pending_.push_back(sample);
        if (int(pending_.size()) >= loudness::kFftSize) {
            analyze(pending_.data());
            pending_.erase(pending_.begin(), pending_.begin() + loudness::kHop);
        }
    }
    // dB loudness of what was pushed; NaN-safe floor for silence.
    // The loudest moment, not the average: a plucked note is as loud as its
    // attack, and averaging its fading tail turned such patches up 10 dB too far.
    double loudnessDb() const { return loudest_; }
    double earLoudnessDb() const { return earLoudest_; }             // with earLowLossDb applied

private:
    double loudnessOf(const std::vector<double>& bands) const {
        double sum = 0.0;
        for (int b = 0; b < loudness::kBandCount; ++b) {
            // Spread each band's energy into its neighbours before the
            // compressive sum, so narrowband content is not treated as if it
            // excited a single auditory filter.
            double excitation = 0.0;
            for (int j = 0; j < loudness::kBandCount; ++j)
                excitation += bands[size_t(j)]
                              * std::pow(10.0, -std::abs(b - j)
                                                   * loudness::kSpreadDbPerBand / 10.0);
            sum += std::pow(std::max(excitation, 1e-20), loudness::kExponent);
        }
        return 10.0 * std::log10(std::max(sum, 1e-30)) / loudness::kExponent;
    }

    void analyze(const double* src) {
        std::vector<float> buf(size_t(loudness::kFftSize) * 2, 0.0f);
        for (int i = 0; i < loudness::kFftSize; ++i)
            buf[size_t(i)] = float(src[i] * window_[size_t(i)]);
        fft_.performFrequencyOnlyForwardTransform(buf.data());
        // performFrequencyOnlyForwardTransform yields magnitudes; convert to a
        // one-sided power spectral estimate normalized so a full-scale sine
        // reads its own mean-square regardless of FFT size or window shape.
        const double norm = 1.0 / (windowPower_ * double(loudness::kFftSize)
                                   * double(loudness::kFftSize));
        const double binHz = 48000.0 / double(loudness::kFftSize);
        std::vector<double> bands(loudness::kBandCount, 0.0), earBands(loudness::kBandCount, 0.0);
        for (int bin = 0; bin <= loudness::kFftSize / 2; ++bin) {
            const double mag = double(buf[size_t(bin)]);
            double power = mag * mag * norm;
            if (bin > 0 && bin < loudness::kFftSize / 2) power *= 2.0;  // one-sided
            const double hz = bin * binHz;
            for (int b = 0; b < loudness::kBandCount; ++b) {
                if (hz >= loudness::kBandEdges[b] && hz < loudness::kBandEdges[b + 1]) {
                    bands[size_t(b)] += power;
                    earBands[size_t(b)] += power * earWeight_[size_t(bin)];
                    break;
                }
            }
        }
        recent_[size_t(next_)] = bands;
        earRecent_[size_t(next_)] = earBands;
        next_ = (next_ + 1) % loudness::kWindows;
        for (int b = 0; b < loudness::kBandCount; ++b) {
            bands[size_t(b)] = earBands[size_t(b)] = 0.0;
            for (int w = 0; w < loudness::kWindows; ++w) {
                bands[size_t(b)] += recent_[size_t(w)][size_t(b)] / loudness::kWindows;
                earBands[size_t(b)] += earRecent_[size_t(w)][size_t(b)] / loudness::kWindows;
            }
        }
        loudest_ = std::max(loudest_, loudnessOf(bands));
        earLoudest_ = std::max(earLoudest_, loudnessOf(earBands));
    }
    juce::dsp::FFT fft_;
    std::vector<double> window_;
    double windowPower_ = 1.0;
    std::vector<double> pending_;
    std::vector<std::vector<double>> recent_, earRecent_;     // last kWindows windows
    std::vector<double> earWeight_;
    int next_ = 0;
    double loudest_ = -200.0, earLoudest_ = -200.0;
};

struct PatchMeasurement {
    bool loaded = false;
    double loudnessDb = -200.0;      // zone-weighted band loudness at unity gain
    double sustainPeakDbfs = -200.0; // worst SUSTAINED peak
    double absPeakDbfs = -200.0;     // worst peak incl. attack
    int silentConditions = 0;        // grid cells inaudible against the patch itself
    double worstBreathDipDb = 0.0;   // largest drop caused by MORE breath
    bool chordMeasured = false;      // chord-mode grid (patch forced to chord_polyphony)
    double chordLoudnessDb = -200.0;
    double chordSustainPeakDbfs = -200.0;
    double chordAbsPeakDbfs = -200.0;
    // Per grid note, for the low-note boost: ear-weighted loudness and peaks.
    double noteEarDb[5] = {-200.0, -200.0, -200.0, -200.0, -200.0};
    double noteSustainPeakDbfs[5] = {}, noteAbsPeakDbfs[5] = {};
    double chordEnergyAdjustDb = 0.0; // single-note minus chord K-weighted energy, same patch
    bool chordTried = false;         // the chord grid was run (chordMeasured: and was audible)
};

// Bump when anything that changes a measurement changes (grid, model, timing):
// stored measurements of another version are ignored and rendered again.
constexpr int kMeasureVersion = 2;

// FNV-1a of the file's bytes, "" if unreadable.
static std::string patchContentKey(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "";
    uint64_t h = 1469598103934665603ull, size = 0;
    unsigned char buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) {
        for (size_t i = 0; i < n; ++i) h = (h ^ buf[i]) * 1099511628211ull;
        size += n;
    }
    std::fclose(f);
    char key[48];
    std::snprintf(key, sizeof key, "%016llx-%llu", (unsigned long long) h, (unsigned long long) size);
    return key;
}

// The numeric fields of a measurement, in file order.
static std::vector<double*> measurementFields(PatchMeasurement& m) {
    std::vector<double*> f = {&m.loudnessDb, &m.sustainPeakDbfs, &m.absPeakDbfs, &m.worstBreathDipDb,
                              &m.chordLoudnessDb, &m.chordSustainPeakDbfs, &m.chordAbsPeakDbfs,
                              &m.chordEnergyAdjustDb};
    for (int i = 0; i < 5; ++i) {
        f.push_back(&m.noteEarDb[i]);
        f.push_back(&m.noteSustainPeakDbfs[i]);
        f.push_back(&m.noteAbsPeakDbfs[i]);
    }
    return f;
}

// One line per measurement, the last one for a key wins. The closing "end"
// rejects a line cut short by a power loss.
static std::map<std::string, PatchMeasurement> readMeasurements(const std::string& path) {
    std::map<std::string, PatchMeasurement> out;
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return out;
    char line[1024];
    while (std::fgets(line, sizeof line, f)) {
        int version = 0, silent = 0, tried = 0, measured = 0, used = 0;
        char key[64];
        if (std::sscanf(line, "%d %63s %d %d %d%n", &version, key, &silent, &tried, &measured, &used) != 5
            || version != kMeasureVersion) continue;
        PatchMeasurement m;
        const char* at = line + used;
        bool ok = true;
        for (double* v : measurementFields(m)) {
            char* end = nullptr;
            *v = std::strtod(at, &end);
            if (end == at) { ok = false; break; }
            at = end;
        }
        if (!ok || std::strncmp(at, " end", 4) != 0) continue;
        m.loaded = true;
        m.silentConditions = silent;
        m.chordTried = tried != 0;
        m.chordMeasured = measured != 0;
        out[key] = m;
    }
    std::fclose(f);
    return out;
}

// Appended as soon as a patch is done, so an interrupted run resumes.
static void appendMeasurement(const std::string& path, const std::string& key, PatchMeasurement m) {
    if (key.empty()) return;
    FILE* f = std::fopen(path.c_str(), "a");
    if (!f) {
        std::fprintf(stderr, "normalize: cannot write %s\n", path.c_str());
        return;
    }
    std::string line = std::to_string(kMeasureVersion) + " " + key + " " + std::to_string(m.silentConditions)
                       + (m.chordTried ? " 1" : " 0") + (m.chordMeasured ? " 1" : " 0");
    for (double* v : measurementFields(m)) {
        char num[40];
        std::snprintf(num, sizeof num, " %.4f", *v);
        line += num;
    }
    line += " end\n";
    std::fwrite(line.data(), 1, line.size(), f);
    std::fclose(f);
}

// The levels every patch is matched to.
struct LevelBaseline {
    bool found = false;
    double targetDb = 0.0;    // band loudness a patch is brought to
    double lowRefDb = 0.0;    // ear loudness low notes are raised to
    std::string settings;     // host settings the stored measurements were made with
};

static LevelBaseline readBaseline(const std::string& path) {
    LevelBaseline b;
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return b;
    bool target = false, low = false;
    char line[512], text[256];
    while (std::fgets(line, sizeof line, f)) {
        if (std::sscanf(line, "target %lf", &b.targetDb) == 1) target = true;
        else if (std::sscanf(line, "low_ref %lf", &b.lowRefDb) == 1) low = true;
        else if (std::sscanf(line, "settings %255s", text) == 1) b.settings = text;
    }
    std::fclose(f);
    b.found = target && low;
    return b;
}

// chordsOnly: measure and write .gains.chord only, leaving .gains untouched
// (chord levels are then computed against the patch gains already in effect).
// checkLow: write nothing; play kLowNotes with the gains now in the patch
// directory and the LowShaper applied, and print how loud they come out.
// dumpDir: with checkLow, also write each patch's grid as raw audio (5 notes x 4
// breath levels, 1.6 s each) for checking with other loudness meters.
static int runNormalize(const HostConfig& cfg, bool chordsOnly, bool checkLow = false,
                        const std::string& dumpDir = "") {
    using namespace loudness;
    const PatchList patches = scanPatches(cfg.patch_dir);
    if (patches.paths.empty()) {
        std::fprintf(stderr, "normalize: no patches in %s\n", cfg.patch_dir.c_str());
        return 1;
    }
    static HostSynth synth;
    vital::SoundEngine* eng = synth.getEngine();
    const int sr = 48000;                    // K-weighting coefficients are 48k
    synth.pauseProcessing(true);
    eng->setSampleRate(sr);
    eng->updateAllModulationSwitches();
    eng->setBpm(120.0f);
    synth.pauseProcessing(false);
    vital::Value* macro1 = nullptr;
    vital::Value* polyphonyCtl = nullptr;
    vital::Value* portaTimeCtl = nullptr;
    {
        auto it = synth.getControls().find("macro_control_1");
        if (it != synth.getControls().end()) macro1 = it->second;
        it = synth.getControls().find("polyphony");
        if (it != synth.getControls().end()) polyphonyCtl = it->second;
        it = synth.getControls().find("portamento_time");
        if (it != synth.getControls().end()) portaTimeCtl = it->second;
    }
    const bool measureChords = cfg.chord_cc >= 0 && !checkLow;
    const std::string measuredPath = cfg.patch_dir + "/.gains.measured";
    const std::string baselinePath = cfg.patch_dir + "/.gains.baseline";
    std::map<std::string, PatchMeasurement> stored;
    if (!checkLow) stored = readMeasurements(measuredPath);
    LevelBaseline baseline = readBaseline(baselinePath);
    char settings[128];
    std::snprintf(settings, sizeof settings, "os%d,poly%d,glide%d,chordos%d", int(cfg.oversampling),
                  int(cfg.chord_polyphony), int(cfg.chord_glide), int(cfg.chord_oversampling));
    if (!checkLow && baseline.found && baseline.settings != settings)
        std::fprintf(stderr, "normalize: WARNING host settings are %s but stored measurements used %s; "
                             "delete %s to measure every patch again\n",
                     settings, baseline.settings.c_str(), measuredPath.c_str());
    size_t rendered = 0;
    LowShaper shaper(48000);
    float checkGain = 1.0f, checkBoost = 1.0f;

    const int chunk = vital::kMaxBufferSize;
    const int stride = vital::poly_float::kSize;
    double t = 0.0;
    Biquad shelfL = makeKShelf(), shelfR = makeKShelf();
    Biquad hpL = makeKHighpass(), hpR = makeKHighpass();
    BandLoudness meterL, meterR;
    double peakAbs = 0.0, peakSustain = 0.0;
    double sumSqK = 0.0;                     // K-weighted energy of measured windows
    long countK = 0;

    // Renders `sec` of audio. `measure` feeds the band meters and the sustain
    // peak; `trackPeak` accumulates the true peak. They differ because the note
    // attack must count toward the true peak and the loudest moment but not as
    // sustained level, while the post-allSoundsOff flush is neither — allSoundsOff
    // hard-resets the voices, and that kill transient is an artifact of the
    // measurement rig that would otherwise inflate peaks by up to 4.4 dB.
    FILE* dump = nullptr;                    // --dump: grid audio, stereo float 48 kHz
    auto renderSec = [&](float sec, bool measure, bool trackPeak) {
        const int total = int(sec * float(sr));
        for (int done = 0; done < total; done += chunk) {
            synth.processModulationChanges();
            eng->correctToTime(t);
            eng->process(chunk);
            const float* o = reinterpret_cast<const float*>(eng->output(0)->buffer);
            for (int k = 0; k < chunk; ++k) {
                float outL = o[size_t(stride) * size_t(k)], outR = o[size_t(stride) * size_t(k) + 1];
                if (checkLow) {
                    outL *= checkGain; outR *= checkGain;
                    shaper.process(checkBoost, outL, outR);
                }
                const double rawL = outL, rawR = outR;
                if (trackPeak) {
                    const double mag = std::max(std::fabs(rawL), std::fabs(rawR));
                    peakAbs = std::max(peakAbs, mag);
                    if (measure) peakSustain = std::max(peakSustain, mag);
                }
                if (measure || trackPeak) {              // loudness from the attack on
                    const double kl = hpL.process(shelfL.process(rawL));
                    const double kr = hpR.process(shelfR.process(rawR));
                    meterL.push(kl);
                    meterR.push(kr);
                    if (dump) {
                        const float lr[2] = {outL, outR};
                        std::fwrite(lr, sizeof lr, 1, dump);
                    }
                    if (!measure) continue;
                    sumSqK += 0.5 * (kl * kl + kr * kr);
                    ++countK;
                }
            }
            t += chunk / double(sr);
        }
    };

    // ---- pass 1: measure every patch at unity gain.
    // Each patch is rendered in a fork of this still untouched process. The
    // engine carries oscillator phase and random state from one patch into the
    // next, which moved plucked patches by up to 2 dB depending on what was
    // measured before them; a fork gives a file the same reading every time.
    const size_t measBytes = sizeof(PatchMeasurement) * patches.paths.size();
    void* shared = mmap(nullptr, measBytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (shared == MAP_FAILED) {
        std::fprintf(stderr, "normalize: out of memory\n");
        return 1;
    }
    PatchMeasurement* const forked = static_cast<PatchMeasurement*>(shared);
    std::vector<PatchMeasurement> meas(patches.paths.size());
    auto measure = [&](size_t i, const std::string& key) {
        const auto known = stored.find(key);
        std::string error;
        juce::File file{juce::String(patches.paths[i])};
        if (!synth.loadFromFile(file, error)) {
            std::fprintf(stderr, "normalize: skip %s (%s) -> 0.00 dB\n",
                         patches.names[i].c_str(), error.c_str());
            return;
        }
        if (cfg.oversampling >= 0) {
            auto it = synth.getControls().find("oversampling");
            if (it != synth.getControls().end()) it->second->set(vital::mono_float(cfg.oversampling));
            eng->checkOversampling();
        }
        takeOverDelay(synth, cfg);                       // as played: wheel at rest
        peakAbs = 0.0;
        peakSustain = 0.0;
        double worstDip = 0.0;
        // Measure one discarded note first. Without it the engine state a patch
        // is measured in depends on what ran before it, and the first patch of
        // the bank reads 0.4-0.9 dB quiet against later ones.
        if (macro1) macro1->set(kBreaths[3]);
        eng->noteOn(kNotes[2], 0.79f, 0, 0);
        eng->setChannelAftertouch(0, kBreaths[3], 0);
        renderSec(0.3f, false, false);
        eng->noteOff(kNotes[2], 0.0f, 0, 0);
        eng->allSoundsOff();
        renderSec(0.25f, false, false);

        if (chordsOnly) {
            // Chord levels are relative to the patch's own single notes (measured
            // in the chord grid below), so the bank-wide single-note grid that
            // feeds .gains is not needed -- it is most of the run time.
            meas[i].loaded = true;
            meas[i].loudnessDb = 0.0;
        } else {
            std::vector<double> condDb, condWeight;
            condDb.reserve(20); condWeight.reserve(20);
            std::vector<double> earDb;
            const double toDb = 1e-6;
            double patchPeakAbs = 0.0, patchPeakSustain = 0.0;
            if (!dumpDir.empty()) dump = std::fopen((dumpDir + "/" + patches.names[i] + ".f32").c_str(), "wb");
            FILE* const dumpFile = dump;
            for (int ni = 0; ni < 5; ++ni) {
                dump = dumpFile;
                if (checkLow) {
                    checkGain = patches.gains[i];
                    checkBoost = std::pow(10.0f, 0.05f * cfg.low_note_boost
                                                     * lowBoostAt(patches.lowDb[i].data(), kNotes[ni]));
                }
                double prevBreathDb = -1e9;
                peakAbs = peakSustain = 0.0;             // per note; patch maxima kept beside it
                for (int bi = 0; bi < 4; ++bi) {
                    const float level = kBreaths[bi];
                    if (macro1) macro1->set(level);
                    shelfL.reset(); shelfR.reset(); hpL.reset(); hpR.reset();
                    meterL.reset(); meterR.reset();
                    eng->noteOn(kNotes[ni], 0.79f, 0, 0);
                    eng->setChannelAftertouch(0, level, 0);  // breath_to_at mirroring
                    renderSec(kSettleSec, false, true);      // attack: peak only
                    renderSec(kMeasureSec, true, true);      // sustain: peak + loudness
                    eng->noteOff(kNotes[ni], 0.0f, 0, 0);
                    eng->allSoundsOff();
                    renderSec(0.25f, false, false);          // flush; kill transient ignored
                    // Average the two channels' band loudness in the energy domain
                    // (a dB average would penalize hard-panned or wide patches).
                    const double lDb = meterL.loudnessDb(), rDb = meterR.loudnessDb();
                    const double db = 10.0 * std::log10(
                        0.5 * (std::pow(10.0, lDb / 10.0) + std::pow(10.0, rDb / 10.0)));
                    if (prevBreathDb > -1e8)                 // quieter with MORE breath
                        worstDip = std::max(worstDip, prevBreathDb - db);
                    prevBreathDb = db;
                    condDb.push_back(db);
                    condWeight.push_back(double(kNoteWeights[ni]) * double(kBreathWeights[bi]));
                    earDb.push_back(10.0 * std::log10(
                        0.5 * (std::pow(10.0, meterL.earLoudnessDb() / 10.0)
                               + std::pow(10.0, meterR.earLoudnessDb() / 10.0))));
                }
                dump = nullptr;                          // the repeats below are for peaks only
                const size_t row = size_t(ni) * 4;
                const float loudestBreath = kBreaths[std::max_element(condDb.begin() + row, condDb.begin() + row + 4)
                                                     - (condDb.begin() + row)];
                if (macro1) macro1->set(loudestBreath);
                std::vector<double> attacks;
                for (int a = 0; a < kAttackRepeats; ++a) {
                    peakAbs = 0.0;
                    eng->noteOn(kNotes[ni], 0.79f, 0, 0);
                    eng->setChannelAftertouch(0, loudestBreath, 0);
                    renderSec(kSettleSec, false, true);
                    eng->noteOff(kNotes[ni], 0.0f, 0, 0);
                    eng->allSoundsOff();
                    renderSec(0.1f, false, false);
                    attacks.push_back(peakAbs);
                }
                std::sort(attacks.begin(), attacks.end());
                peakAbs = std::max(peakSustain, attacks[size_t(kAttackPercentile * (kAttackRepeats - 1) + 0.5)]);
                meas[i].noteSustainPeakDbfs[ni] = 20.0 * std::log10(std::max(peakSustain, toDb));
                meas[i].noteAbsPeakDbfs[ni] = 20.0 * std::log10(std::max(peakAbs, toDb));
                patchPeakAbs = std::max(patchPeakAbs, peakAbs);
                patchPeakSustain = std::max(patchPeakSustain, peakSustain);
            }
            if (dumpFile) std::fclose(dumpFile);
            peakAbs = patchPeakAbs;
            peakSustain = patchPeakSustain;
            // Aggregate only over cells that are audible relative to the patch
            // itself. A dead corner of the keyboard is not part of how loud the
            // patch sounds, but in a dB-domain mean it would dominate.
            const double loudest = *std::max_element(condDb.begin(), condDb.end());
            double weighted = 0.0, weightSum = 0.0;
            int silent = 0;
            for (size_t c = 0; c < condDb.size(); ++c) {
                if (condDb[c] < loudest - kAudibleRangeDb) { ++silent; continue; }
                weighted += condDb[c] * condWeight[c];
                weightSum += condWeight[c];
            }
            // Ear loudness per note over the same breath weights. The soft end of
            // the breath range is skipped where the patch is silent there.
            for (size_t ni = 0; ni < 5; ++ni) {
                double sum = 0.0, w = 0.0;
                for (size_t bi = 0; bi < 4; ++bi) {
                    if (condDb[ni * 4 + bi] < loudest - kAudibleRangeDb) continue;
                    sum += earDb[ni * 4 + bi] * double(kBreathWeights[bi]);
                    w += double(kBreathWeights[bi]);
                }
                if (w > 0.0) meas[i].noteEarDb[ni] = sum / w;
            }
            meas[i].loaded = true;
            meas[i].loudnessDb = weightSum > 0.0 ? weighted / weightSum : -200.0;
            meas[i].absPeakDbfs = 20.0 * std::log10(peakAbs > 1e-6 ? peakAbs : 1e-6);
            meas[i].sustainPeakDbfs = 20.0 * std::log10(peakSustain > 1e-6 ? peakSustain : 1e-6);
            meas[i].silentConditions = silent;
            meas[i].worstBreathDipDb = worstDip;
        }

        // ---- chord-mode grid: the patch as vitalsynth plays it while the EWI
        // has chord mode armed (polyphony raised, glide per chord_glide).
        if (!measureChords) {
            if (!checkLow && !chordsOnly) appendMeasurement(measuredPath, key, meas[i]);
            return;
        }
        if (polyphonyCtl && polyphonyCtl->value() < float(cfg.chord_polyphony))
            polyphonyCtl->set(float(cfg.chord_polyphony));
        if (portaTimeCtl && !cfg.chord_glide) portaTimeCtl->set(-10.0f);
        if (cfg.chord_oversampling >= 0) {
            auto it = synth.getControls().find("oversampling");
            if (it != synth.getControls().end()) it->second->set(vital::mono_float(cfg.chord_oversampling));
            eng->checkOversampling();
        }
        auto chordOn = [&](int c) { for (int n : kChords[c]) eng->noteOn(n, kChordVelocity, 0, 0); };
        auto chordOff = [&](int c) { for (int n : kChords[c]) eng->noteOff(n, 0.0f, 0, 0); };
        if (macro1) macro1->set(kChordBreaths[2]);       // discarded warm-up chord, as above
        chordOn(1);
        eng->setChannelAftertouch(0, kChordBreaths[2], 0);
        renderSec(0.3f, false, false);
        chordOff(1);
        eng->allSoundsOff();
        renderSec(0.25f, false, false);
        peakAbs = 0.0;
        peakSustain = 0.0;
        // Chord level is matched to the SAME patch's single notes on K-weighted
        // energy (BS.1770 / LUFS style), not on the band-loudness model .gains
        // uses. Band loudness exists to compare different timbres; here the
        // timbre is identical and only the voice count changes, and that model
        // reads a chord's wider spectrum as far louder (it cut chords 6-15 dB,
        // which played clearly quieter than the patch). The reference is a single
        // note in the middle of the chords, at each of the same breath levels.
        std::vector<double> chordDb;
        double energyDiffSum = 0.0;
        int energyDiffCount = 0;
        auto energyDb = [&]() { return 10.0 * std::log10(countK ? std::max(sumSqK / double(countK), 1e-20) : 1e-20); };
        for (float level : kChordBreaths) {
            if (macro1) macro1->set(level);
            shelfL.reset(); shelfR.reset(); hpL.reset(); hpR.reset();
            meterL.reset(); meterR.reset();
            sumSqK = 0.0; countK = 0;
            eng->noteOn(kChords[1][2], 0.79f, 0, 0);       // single-note reference
            eng->setChannelAftertouch(0, level, 0);
            renderSec(kSettleSec, false, false);
            renderSec(kMeasureSec, true, false);
            eng->noteOff(kChords[1][2], 0.0f, 0, 0);
            eng->allSoundsOff();
            renderSec(0.25f, false, false);
            const double singleE = energyDb();
            double chordESum = 0.0;
            for (int c = 0; c < 3; ++c) {
                shelfL.reset(); shelfR.reset(); hpL.reset(); hpR.reset();
                meterL.reset(); meterR.reset();
                sumSqK = 0.0; countK = 0;
                chordOn(c);
                eng->setChannelAftertouch(0, level, 0);
                renderSec(kSettleSec, false, true);
                renderSec(kMeasureSec, true, true);
                chordOff(c);
                eng->allSoundsOff();
                renderSec(0.25f, false, false);
                chordESum += energyDb();
                const double lDb = meterL.loudnessDb(), rDb = meterR.loudnessDb();
                chordDb.push_back(10.0 * std::log10(
                    0.5 * (std::pow(10.0, lDb / 10.0) + std::pow(10.0, rDb / 10.0))));
            }
            if (singleE > -150.0) {
                energyDiffSum += singleE - chordESum / 3.0;
                ++energyDiffCount;
            }
        }
        meas[i].chordEnergyAdjustDb = energyDiffCount ? energyDiffSum / energyDiffCount : 0.0;
        const double chordLoudest = *std::max_element(chordDb.begin(), chordDb.end());
        double chordSum = 0.0;
        int chordCells = 0;
        for (double db : chordDb)
            if (db >= chordLoudest - kAudibleRangeDb) { chordSum += db; ++chordCells; }
        meas[i].chordMeasured = chordCells > 0;
        meas[i].chordLoudnessDb = chordCells ? chordSum / chordCells : -200.0;
        meas[i].chordAbsPeakDbfs = 20.0 * std::log10(peakAbs > 1e-6 ? peakAbs : 1e-6);
        meas[i].chordSustainPeakDbfs = 20.0 * std::log10(peakSustain > 1e-6 ? peakSustain : 1e-6);
        meas[i].chordTried = true;
        if (!chordsOnly) {
            appendMeasurement(measuredPath, key, meas[i]);
        } else if (known != stored.end()) {              // new chord fields, same single notes
            PatchMeasurement m = known->second;
            m.chordTried = true;
            m.chordMeasured = meas[i].chordMeasured;
            m.chordLoudnessDb = meas[i].chordLoudnessDb;
            m.chordAbsPeakDbfs = meas[i].chordAbsPeakDbfs;
            m.chordSustainPeakDbfs = meas[i].chordSustainPeakDbfs;
            m.chordEnergyAdjustDb = meas[i].chordEnergyAdjustDb;
            appendMeasurement(measuredPath, key, m);
        }
    };
    for (size_t i = 0; i < patches.paths.size(); ++i) {
        const std::string key = checkLow ? "" : patchContentKey(patches.paths[i]);
        const auto known = stored.find(key);
        if (!chordsOnly && known != stored.end() && (known->second.chordTried || !measureChords)) {
            meas[i] = known->second;
            continue;
        }
        ++rendered;
        std::fflush(nullptr);
        const pid_t child = fork();
        if (child == 0) {
            measure(i, key);
            forked[i] = meas[i];
            std::fflush(nullptr);
            _exit(0);
        }
        int status = 0;
        if (child < 0 || waitpid(child, &status, 0) != child || status != 0)
            std::fprintf(stderr, "normalize: measuring %s failed -> 0.00 dB\n", patches.names[i].c_str());
        else
            meas[i] = forked[i];
    }
    munmap(shared, measBytes);
    if (!checkLow)
        std::fprintf(stderr, "normalize: measured %zu of %zu patches, the rest were already known\n",
                     rendered, patches.paths.size());

    if (checkLow) {
        std::vector<double> mid;
        for (const auto& m : meas) if (m.noteEarDb[2] > -150.0) mid.push_back(m.noteEarDb[2]);
        if (mid.empty()) return 1;
        std::sort(mid.begin(), mid.end());
        const double ref = mid[mid.size() / 2];
        for (size_t i = 0; i < meas.size(); ++i) {
            const auto& m = meas[i];
            std::printf("%-30s", patches.names[i].c_str());
            for (double e : m.noteEarDb) std::printf(" %+6.1f", e - ref);
            std::printf("  peak %5.1f\n", m.absPeakDbfs);
        }
        return 0;
    }

    // ---- choose a target every patch can actually reach. Only without a
    // baseline: once chosen, the target stays put.
    // Equal loudness is worthless if the quiet patches have to clip to get
    // there, so the target starts at the bank median and drops toward the
    // least-headroom patch — but by at most kMaxTargetDrop, so one pathological
    // patch cannot drag the whole bank down. Anything still short is capped at
    // its headroom and reported.
    std::vector<double> loud;
    for (const auto& m : meas)
        if (m.loaded) loud.push_back(m.loudnessDb);
    if (loud.empty()) {
        std::fprintf(stderr, "normalize: no patch loaded successfully\n");
        return 1;
    }
    std::vector<double> sorted = loud;
    std::sort(sorted.begin(), sorted.end());
    const double median = sorted[sorted.size() / 2];
    // Headroom is the tighter of the sustained and transient constraints.
    auto headroomOf = [](const PatchMeasurement& m) {
        return std::min(kSustainCeilingDb - kSustainGridMarginDb - m.sustainPeakDbfs,
                        kTruePeakCeilingDb - m.absPeakDbfs);
    };
    // Lower the target toward the least-headroom patch so it can still reach
    // equal loudness — but a patch that cannot be reached even at the full drop
    // is EXCLUDED rather than clamped. Chasing it further would attenuate the
    // whole bank while its own gain, pinned at its headroom, never moves: that
    // is how the first version lost 6 dB for everyone and matched no better.
    double feasible = median;
    for (const auto& m : meas) {
        if (!m.loaded) continue;
        const double reach = m.loudnessDb + headroomOf(m);
        if (reach < median - kMaxTargetDrop) continue;   // unreachable: will be capped
        feasible = std::min(feasible, reach);
    }
    if (baseline.found) feasible = baseline.targetDb;
    std::fprintf(stderr, "normalize: target %.2f dB (%s; bank median %.2f, %zu patches)\n",
                 feasible, baseline.found ? "baseline" : "from this bank", median, loud.size());

    // ---- pass 2: emit gains.
    std::string out, chordOut, lowOut;
    auto patchGainDb = [&](size_t i) {
        return double(clampv(float(std::min(feasible - meas[i].loudnessDb, headroomOf(meas[i]))),
                             -kGainLimitDb, kGainLimitDb));
    };
    // Low-note boost. One gain per patch levels the keyboard AVERAGE, so a patch
    // whose low register fades - and any patch that lives down there - still
    // plays quiet at the bottom. Reference: what the bank sounds like, to the
    // ear, in the middle of the keyboard. Each low note is raised to it, never
    // cut, as far as that note's own peaks allow.
    double earRef = baseline.found ? baseline.lowRefDb : -200.0;
    if (!chordsOnly && !baseline.found) {
        std::vector<double> mid;
        for (size_t i = 0; i < meas.size(); ++i)
            if (meas[i].loaded && meas[i].noteEarDb[2] > -150.0)
                mid.push_back(meas[i].noteEarDb[2] + patchGainDb(i) + 20.0 * std::log10(patches.trims[i]));
        if (!mid.empty()) {
            std::sort(mid.begin(), mid.end());
            earRef = mid[mid.size() / 2];
            if (FILE* g = std::fopen(baselinePath.c_str(), "w")) {
                std::fprintf(g, "# Levels every patch is matched to. Delete this file to choose new ones from the bank.\n"
                                "target %.4f\nlow_ref %.4f\nsettings %s\n", feasible, earRef, settings);
                std::fclose(g);
                std::fprintf(stderr, "normalize: wrote %s\n", baselinePath.c_str());
            } else {
                std::fprintf(stderr, "normalize: cannot write %s\n", baselinePath.c_str());
            }
        }
    }
    auto emitLow = [&](size_t i) {
        const PatchMeasurement& m = meas[i];
        const double g = patchGainDb(i) + 20.0 * std::log10(patches.trims[i]);
        double boost[kLowPoints], before[kLowPoints];
        std::string flags;
        for (int k = 0; k < kLowPoints; ++k) {          // kLowNotes are the first grid notes
            const bool heard = m.noteEarDb[k] > -150.0 && earRef > -150.0;
            before[k] = heard ? m.noteEarDb[k] + g - earRef : -99.0;
            const double headroom = std::min(kSustainCeilingDb - kSustainGridMarginDb - m.noteSustainPeakDbfs[k] - g,
                                             kTruePeakCeilingDb - m.noteAbsPeakDbfs[k] - g);
            const double want = heard ? std::max(0.0, -before[k]) : 0.0;
            boost[k] = std::max(0.0, std::min({want, std::max(0.0, headroom) + double(kLowSatDb), double(kLowMaxDb)}));
            if (want - boost[k] > 1.0) {
                char buf[48];
                std::snprintf(buf, sizeof buf, " n%d %.1f SHORT", kLowNotes[k], want - boost[k]);
                flags += buf;
            }
        }
        char line[400];
        std::snprintf(line, sizeof line, "%s %.2f %.2f %.2f\n", patches.names[i].c_str(), boost[0], boost[1], boost[2]);
        lowOut += line;
        std::fprintf(stderr, "normalize: %-28s low notes %+6.1f %+6.1f %+6.1f dB vs bank -> boost %.1f %.1f %.1f%s\n",
                     patches.names[i].c_str(), before[0], before[1], before[2], boost[0], boost[1], boost[2], flags.c_str());
    };
    // Chord level: make a chord as loud as THIS patch's single notes (both are
    // scaled by the same patch gain live), capped so the chord's own peaks stay
    // inside the same sustained/transient ceilings the patch gain respects.
    auto emitChord = [&](size_t i, double patchGainDb) {
        const PatchMeasurement& m = meas[i];
        if (!m.chordMeasured) return;
        const double want = m.chordEnergyAdjustDb;
        const double headroom = std::min(
            kSustainCeilingDb - kSustainGridMarginDb - (m.chordSustainPeakDbfs + patchGainDb),
            kTruePeakCeilingDb - (m.chordAbsPeakDbfs + patchGainDb));
        const double capped = std::min(want, headroom);
        const float adjust = clampv(float(capped), -kChordGainLimitDb, kChordGainLimitDb);
        char line[320];
        std::snprintf(line, sizeof line, "%s %.2f\n", patches.names[i].c_str(), adjust);
        chordOut += line;
        std::fprintf(stderr, "normalize: %-28s chord energy %+6.2f dB vs single (band model would say %+6.2f), peak %6.1f dBFS -> %+6.2f dB%s\n",
                     patches.names[i].c_str(), -m.chordEnergyAdjustDb, m.chordLoudnessDb - m.loudnessDb,
                     m.chordAbsPeakDbfs, adjust,
                     want - double(adjust) > 0.25 ? " HEADROOM-CAPPED" : "");
    };
    for (size_t i = 0; i < patches.paths.size(); ++i) {
        const PatchMeasurement& m = meas[i];
        if (!m.loaded) {
            // Keep the patch in .gains at unity rather than dropping the line —
            // a missing entry is indistinguishable from "measured 0 dB" later on,
            // and a patch caught mid-copy would silently stay unnormalized.
            char line[320];
            std::snprintf(line, sizeof line, "%s 0.00\n", patches.names[i].c_str());
            out += line;
            continue;
        }
        if (chordsOnly) {   // patch gain stays whatever .gains + trims already give it
            emitChord(i, 20.0 * std::log10(std::max(patches.gains[i], 1e-6f)));
            continue;
        }
        const double headroom = headroomOf(m);
        const double want = feasible - m.loudnessDb;
        const double capped = std::min(want, headroom);
        const float adjust = clampv(float(capped), -kGainLimitDb, kGainLimitDb);
        char line[320];
        std::snprintf(line, sizeof line, "%s %.2f\n", patches.names[i].c_str(), adjust);
        out += line;
        // Report the shortfall against what was actually WRITTEN, so loss to
        // the +/-15 dB clamp cannot slip out silently, and name the cause.
        std::string flags;
        const double shortfall = want - double(adjust);
        if (shortfall > 0.25) {
            char buf[128];
            std::snprintf(buf, sizeof buf, " %s(%.1f dB short)",
                          capped < want - 0.01 ? "HEADROOM-CAPPED" : "CLAMPED", shortfall);
            flags += buf;
        }
        if (m.silentConditions) {
            char buf[64];
            std::snprintf(buf, sizeof buf, " SILENT(%d cells)", m.silentConditions);
            flags += buf;
        }
        if (m.worstBreathDipDb > 3.0) {
            char buf[64];
            std::snprintf(buf, sizeof buf, " BREATH-DIP(%.1f dB)", m.worstBreathDipDb);
            flags += buf;
        }
        std::fprintf(stderr,
                     "normalize: %-28s %7.2f dB loud, sustain %6.1f peak %6.1f dBFS -> %+6.2f dB%s\n",
                     patches.names[i].c_str(), m.loudnessDb, m.sustainPeakDbfs,
                     m.absPeakDbfs, adjust, flags.c_str());
        emitLow(i);
        emitChord(i, double(adjust));
    }
    if (measureChords) {
        const std::string chordPath = cfg.patch_dir + "/.gains.chord";
        if (FILE* g = std::fopen(chordPath.c_str(), "w")) {
            std::fwrite(chordOut.data(), 1, chordOut.size(), g);
            std::fclose(g);
            std::fprintf(stderr, "normalize: wrote %s\n", chordPath.c_str());
        } else {
            std::fprintf(stderr, "normalize: cannot write %s\n", chordPath.c_str());
            return 1;
        }
    }
    if (chordsOnly) return 0;
    {
        const std::string lowPath = cfg.patch_dir + "/.gains.low";
        FILE* g = std::fopen(lowPath.c_str(), "w");
        if (!g) {
            std::fprintf(stderr, "normalize: cannot write %s\n", lowPath.c_str());
            return 1;
        }
        std::fwrite(lowOut.data(), 1, lowOut.size(), g);
        std::fclose(g);
    }
    const std::string gainsPath = cfg.patch_dir + "/.gains";
    if (FILE* g = std::fopen(gainsPath.c_str(), "w")) {
        std::fwrite(out.data(), 1, out.size(), g);
        std::fclose(g);
        std::fprintf(stderr, "normalize: wrote %s\n", gainsPath.c_str());
        return 0;
    }
    std::fprintf(stderr, "normalize: cannot write %s\n", gainsPath.c_str());
    return 1;
}

// --bench: how much of one core each patch needs, mono and as a chord, at the
// patch's oversampling and at 1x. Live audio needs comfortable margin under
// 100% (the period is 1.3 ms), so treat ~70% as the practical ceiling.
static int runBench(const HostConfig& cfg) {
    const PatchList patches = scanPatches(cfg.patch_dir);
    static HostSynth synth;
    vital::SoundEngine* eng = synth.getEngine();
    const int sr = 48000;
    synth.pauseProcessing(true);
    eng->setSampleRate(sr);
    eng->updateAllModulationSwitches();
    eng->setBpm(120.0f);
    synth.pauseProcessing(false);
    auto ctl = [&](const char* n) -> vital::Value* {
        auto it = synth.getControls().find(n);
        return it != synth.getControls().end() ? it->second : nullptr;
    };
    const int chunk = vital::kMaxBufferSize;
    double t = 0.0;
    auto render = [&](double sec) {
        for (int done = 0; done < int(sec * sr); done += chunk) {
            synth.processModulationChanges();
            eng->correctToTime(t);
            eng->process(chunk);
            t += chunk / double(sr);
        }
    };
    static const int chord[4] = {53, 57, 60, 64};
    int lastVoices = 0;
    auto timed = [&](int notes, int os) {
        if (vital::Value* o = ctl("oversampling")) o->set(vital::mono_float(os));
        eng->checkOversampling();
        if (vital::Value* m = ctl("macro_control_1")) m->set(0.8f);
        eng->setChannelAftertouch(0, 0.8f, 0);
        render(0.05);   // let control changes (polyphony) reach the voice handler first
        for (int i = 0; i < notes; ++i) eng->noteOn(chord[i], 0.6f, 0, 0);
        render(0.3);
        lastVoices = eng->getNumActiveVoices();
        const auto t0 = std::chrono::steady_clock::now();
        render(2.0);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (int i = 0; i < notes; ++i) eng->noteOff(chord[i], 0.0f, 0, 0);
        eng->allSoundsOff();
        render(0.1);
        return 100.0 * sec / 2.0;
    };
    std::printf("%-30s %5s %8s %10s %10s\n", "patch", "os", "mono%", "chord@os%", "chord@1x%");
    for (size_t i = 0; i < patches.paths.size(); ++i) {
        std::string error;
        if (!synth.loadFromFile(juce::File(juce::String(patches.paths[i])), error)) continue;
        vital::Value* osCtl = ctl("oversampling");
        const int os = osCtl ? int(osCtl->value()) : 1;
        const double mono = timed(1, os);
        if (vital::Value* pc = ctl("polyphony"))
            if (pc->value() < float(cfg.chord_polyphony)) pc->set(float(cfg.chord_polyphony));
        const double c2 = timed(4, os);
        const int v2 = lastVoices;
        const double c1 = timed(4, 0);
        std::printf("%-30s %4dx %7.0f%% %9.0f%% %9.0f%%  (%d voices)%s\n", patches.names[i].c_str(), 1 << os,
                    mono, c2, c1, v2, c1 > 70.0 ? "  <- too heavy even at 1x" : (c2 > 70.0 ? "  <- needs 1x" : ""));
        std::fflush(stdout);
    }
    return 0;
}

// --bench-changes: chord CHANGES, the way the EWI plays them (all notes off,
// then the next chord's notes on, every 250 ms), at chord-mode settings (1x),
// for each polyphony in {5, 8, 10}: average CPU, worst 128-frame block (as a
// share of its real-time budget), most voices alive, and the click - the
// largest sample-to-sample jump within 15 ms after a change, against the
// largest anywhere else (a ratio well above 1 is a click a steady chord
// does not have).
static int runBenchChanges(const HostConfig& cfg) {
    const PatchList patches = scanPatches(cfg.patch_dir);
    static HostSynth synth;
    vital::SoundEngine* eng = synth.getEngine();
    const int sr = 48000;
    synth.pauseProcessing(true);
    eng->setSampleRate(sr);
    eng->updateAllModulationSwitches();
    eng->setBpm(120.0f);
    synth.pauseProcessing(false);
    auto ctl = [&](const char* n) -> vital::Value* {
        auto it = synth.getControls().find(n);
        return it != synth.getControls().end() ? it->second : nullptr;
    };
    const int chunk = vital::kMaxBufferSize;
    double t = 0.0;
    static const int chords[4][4] = {{53, 57, 60, 64}, {55, 59, 62, 65}, {52, 55, 60, 64}, {53, 57, 60, 62}};
    std::printf("%-28s %5s %7s %8s %7s %8s\n", "patch", "poly", "cpu%", "worst%", "voices", "click");
    for (size_t pi = 0; pi < patches.paths.size(); ++pi) {
        for (int poly : {5, 8, 10}) {
            std::string error;
            if (!synth.loadFromFile(juce::File(juce::String(patches.paths[pi])), error)) break;
            if (vital::Value* o = ctl("oversampling")) o->set(0.0f);
            eng->checkOversampling();
            if (vital::Value* pc = ctl("polyphony")) pc->set(float(poly));
            if (vital::Value* pt = ctl("portamento_time"); pt && !cfg.chord_glide) pt->set(-10.0f);
            if (vital::Value* m = ctl("macro_control_1")) m->set(0.8f);
            eng->setChannelAftertouch(0, 0.8f, 0);
            auto block = [&]() {
                synth.processModulationChanges();
                eng->correctToTime(t);
                eng->process(chunk);
                t += chunk / double(sr);
                return reinterpret_cast<const float*>(eng->output(0)->buffer);
            };
            for (int i = 0; i < 20; ++i) block();
            const int changeFrames = sr / 4, total = 16; // 16 changes, 4 s
            double busy = 0.0, worst = 0.0, jumpNear = 0.0, jumpFar = 0.0;
            int maxVoices = 0;
            float prevL = 0.0f;
            for (int c = 0; c < total; ++c) {
                if (c) for (int k = 0; k < 4; ++k) eng->noteOff(chords[(c - 1) % 4][k], 0.0f, 0, 0);
                for (int k = 0; k < 4; ++k) eng->noteOn(chords[c % 4][k], 1.0f, 0, 0);
                for (int f = 0; f < changeFrames; f += chunk) {
                    const auto t0 = std::chrono::steady_clock::now();
                    const float* out = block();
                    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    busy += dt;
                    worst = std::max(worst, dt / (double(chunk) / sr));
                    maxVoices = std::max(maxVoices, eng->getNumActiveVoices());
                    for (int i = 0; i < chunk; ++i) {
                        const float l = out[i * vital::poly_float::kSize];
                        const double j = std::fabs(double(l - prevL));
                        prevL = l;
                        if (c < 2) continue; // let the first releases start
                        if (f + i < sr * 15 / 1000) jumpNear = std::max(jumpNear, j);
                        else jumpFar = std::max(jumpFar, j);
                    }
                }
            }
            for (int k = 0; k < 4; ++k) eng->noteOff(chords[(total - 1) % 4][k], 0.0f, 0, 0);
            eng->allSoundsOff();
            for (int i = 0; i < 40; ++i) block();
            std::printf("%-28s %5d %6.0f%% %7.0f%% %7d %8.2f\n", patches.names[pi].c_str(), poly,
                        100.0 * busy / (total * double(changeFrames) / sr), 100.0 * worst, maxVoices,
                        jumpFar > 1e-9 ? jumpNear / jumpFar : 0.0);
            std::fflush(stdout);
        }
    }
    return 0;
}

// ---------------------------------------------------------------------- main
static void enableFlushToZero() {
#if defined(__aarch64__)
    uint64_t fpcr;
    asm volatile("mrs %0, fpcr" : "=r"(fpcr));
    fpcr |= (1ull << 24);
    asm volatile("msr fpcr, %0" ::"r"(fpcr));
#elif defined(__SSE__) || defined(__x86_64__)
    unsigned mxcsr;
    asm volatile("stmxcsr %0" : "=m"(mxcsr));
    mxcsr |= 0x8040;
    asm volatile("ldmxcsr %0" ::"m"(mxcsr));
#endif
}

int main(int argc, char** argv) {
    HostConfig cfg;
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--config") && i + 1 < argc) {
            if (!cfg.loadFile(argv[i + 1]))
                std::fprintf(stderr, "config: cannot read %s (defaults)\n", argv[i + 1]);
        }
    bool normalizeMode = false;
    bool chordsOnlyMode = false;
    std::string dumpDir;
    bool benchMode = false, benchChanges = false, checkLowMode = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--device") && i + 1 < argc) cfg.audio_device = argv[++i];
        else if (!std::strcmp(argv[i], "--patch-dir") && i + 1 < argc) cfg.patch_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--normalize")) normalizeMode = true;
        else if (!std::strcmp(argv[i], "--normalize-chords")) normalizeMode = chordsOnlyMode = true;
        else if (!std::strcmp(argv[i], "--bench")) benchMode = true;
        else if (!std::strcmp(argv[i], "--check-low")) checkLowMode = true;
        else if (!std::strcmp(argv[i], "--dump") && i + 1 < argc) dumpDir = argv[++i];
        else if (!std::strcmp(argv[i], "--bench-changes")) benchChanges = true;
        else if (!std::strcmp(argv[i], "--config")) ++i;
        else if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) {
            std::printf("vitalsynth [--config FILE] [--device DEV] [--patch-dir DIR] [--normalize] [--normalize-chords] [--check-low [--dump DIR]] [--bench]\n");
            return 0;
        }
    }
    cfg.sanitize();
    enableFlushToZero();

    if (checkLowMode) return runNormalize(cfg, false, true, dumpDir);
    if (normalizeMode) return runNormalize(cfg, chordsOnlyMode);
    if (benchMode) return runBench(cfg);
    if (benchChanges) return runBenchChanges(cfg);

    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0)
        std::fprintf(stderr, "warning: mlockall failed\n");

    const PatchList patches = scanPatches(cfg.patch_dir);
    if (patches.paths.empty())
        std::fprintf(stderr, "patches: NONE found in %s — running init preset\n",
                     cfg.patch_dir.c_str());
    else {
        std::fprintf(stderr, "patches: %zu found:", patches.paths.size());
        for (const auto& nm : patches.names) std::fprintf(stderr, " [%s]", nm.c_str());
        std::fprintf(stderr, "\n");
    }

    static HostSynth synth; // heavy ctor: builds the whole Vital DSP graph
    static SpscRing<1024> ring;

    if (!patches.paths.empty()) g_requestedPatch.store(0);

    std::thread loader([&] { loaderLoop(synth, cfg, patches); });
    std::thread midi([&] {
        if (midi_in::run(cfg, patches, ring) != 0) g_running.store(false);
    });

    const int rc = audio_out::run(cfg, synth, ring);
    g_running.store(false);
    midi.join();
    loader.join();
    return rc;
}
