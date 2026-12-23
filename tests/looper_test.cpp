// Host test for src/headless/looper.h. No Vital, no ALSA.
//   g++ -std=c++14 -O2 -Wall -Wextra -o /tmp/looper_test tests/looper_test.cpp && /tmp/looper_test
//
// Feeds synthetic "synth output" and checks what the looper plays back, at
// 1 kHz so loops are short and every frame can be inspected.

#include "../src/headless/looper.h"

#include <cmath>
#include <cstdio>

static int failures = 0;
#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (cond) {                                         \
            std::printf("  ok   ");                         \
        } else {                                            \
            std::printf("  FAIL ");                         \
            ++failures;                                     \
        }                                                   \
        std::printf(__VA_ARGS__);                           \
        std::printf("\n");                                  \
    } while (0)

static const int RATE = 1000;   // 1 frame = 1 ms
static const int PERIOD = 16;   // service() every 16 frames, like an audio period

struct Rig {
    Looper lp;
    long t = 0;
    float lastOut = 0.0f;
    Rig() { lp.init(RATE, 20.0f, 0.0f); }
    // Run `ms` frames of constant input; returns the last playback sample.
    float run(int ms, float in) {
        for (int i = 0; i < ms; ++i) {
            if (t % PERIOD == 0) lp.service();
            float l, r;
            lp.process(in, in, l, r);
            lastOut = l;
            ++t;
        }
        return lastOut;
    }
    // Average playback over one full loop (skipping nothing), with silent input.
    float loopMean() {
        const long n = lp.length();
        double sum = 0;
        for (long i = 0; i < n; ++i) sum += run(1, 0.0f);
        return float(sum / double(n));
    }
    void cmd(int c) { lp.command(c); }
};

static bool near(float a, float b, float tol = 0.02f) { return std::fabs(a - b) <= tol; }

int main() {
    std::printf("Looper\n");

    // Record 1 s of 1.0, close; the loop plays 1.0.
    {
        Rig r;
        r.cmd(Looper::Tap);
        r.run(1000, 1.0f);
        r.cmd(Looper::Tap);
        CHECK(r.lp.state() == Looper::Playing && r.lp.length() == 1000, "tap tap: 1 s loop, playing");
        r.run(3000, 0.0f); // let the provisional window and tail pass
        CHECK(near(r.loopMean(), 1.0f), "plays back what was recorded (mean %.3f)", r.loopMean());

        // Overdub one full pass of 0.5.
        r.run(200, 0.0f);
        r.cmd(Looper::Tap);
        CHECK(r.lp.state() == Looper::Overdubbing, "tap: overdub");
        r.run(1000, 0.5f);
        r.cmd(Looper::Tap);
        r.run(2500, 0.0f);
        const float dubbed = r.loopMean();
        CHECK(near(dubbed, 1.5f, 0.03f), "overdub adds (mean %.3f)", dubbed);

        // A second overdub, then hold: the newest layer goes, the first stays.
        r.cmd(Looper::Tap);
        r.run(1000, 0.25f);
        r.cmd(Looper::Tap);
        r.run(2500, 0.0f);
        CHECK(near(r.loopMean(), 1.75f, 0.03f) && r.lp.layers() == 2, "two layers (mean %.3f)", r.loopMean());
        r.cmd(Looper::Hold);
        r.run(200, 0.0f);
        CHECK(near(r.loopMean(), dubbed, 0.001f) && r.lp.layers() == 1, "hold: newest layer undone exactly");

        // Double-tap while playing: the tap starts an overdub, the double takes
        // it back and stops. The loop is untouched.
        r.cmd(Looper::Tap);
        r.run(300, 0.8f);
        r.cmd(Looper::Double);
        r.run(50, 0.0f);
        CHECK(r.lp.state() == Looper::Stopped, "double-tap: stopped");
        CHECK(near(r.run(100, 0.0f), 0.0f, 1e-6f), "stopped is silent");
        r.cmd(Looper::Tap);
        r.run(3000, 0.0f);
        CHECK(r.lp.state() == Looper::Playing && near(r.loopMean(), dubbed, 0.001f),
              "tap from stopped plays; the 300 ms double-tap dub left no trace");

        // Undo still finds the real layer after a taken-back overdub.
        r.cmd(Looper::Hold);
        r.run(200, 0.0f);
        CHECK(near(r.loopMean(), 1.0f) && r.lp.layers() == 0, "undo after a discarded overdub: first layer gone");

        // Volume scales playback and resets with a new loop.
        r.lp.setVolume(0.5f);
        r.run(100, 0.0f);
        CHECK(near(r.loopMean(), 0.5f), "volume 0.5 halves playback (mean %.3f)", r.loopMean());
        r.lp.setVolume(1.0f);
        r.run(100, 0.0f);

        // Hold while stopped clears (the EWI sends HOLD alone there).
        r.cmd(Looper::Double);
        r.run(500, 0.0f);
        r.cmd(Looper::Hold);
        r.run(100, 0.0f);
        CHECK(r.lp.state() == Looper::Empty && r.lp.length() == 0, "hold when stopped: cleared");
        CHECK(near(r.run(500, 1.0f), 0.0f, 1e-6f), "cleared is silent");
    }

    // Hold during playback after a fresh TAP: drop the new dub AND undo the last.
    {
        Rig r;
        r.cmd(Looper::Tap);
        r.run(1000, 1.0f);
        r.cmd(Looper::Tap);
        r.run(3000, 0.0f);
        r.cmd(Looper::Tap);
        r.run(1000, 0.5f);
        r.cmd(Looper::Tap);
        r.run(3000, 0.0f);
        r.cmd(Looper::Tap); // starts a dub of 0.9...
        r.run(1500, 0.9f);
        r.cmd(Looper::Hold); // ...which is a hold: no new dub, previous one undone
        r.run(500, 0.0f);
        CHECK(r.lp.state() == Looper::Playing && near(r.loopMean(), 1.0f),
              "hold while playing: the press's own dub dropped, last overdub undone (mean %.3f)", r.loopMean());
    }

    // CANCEL (Pinky + Special arming) takes back each kind of tap.
    {
        Rig r;
        r.cmd(Looper::Tap);
        r.run(800, 1.0f);
        r.cmd(Looper::Tap); // closes at 0.8 s...
        r.run(400, 1.0f);
        r.cmd(Looper::Cancel); // ...no: carry on recording
        CHECK(r.lp.state() == Looper::Recording, "cancel after closing: recording again");
        r.run(800, 1.0f);
        r.cmd(Looper::Tap);
        CHECK(r.lp.length() == 2000, "and the loop is the whole 2 s take (%ld)", r.lp.length());
        r.run(3000, 0.0f);
        CHECK(near(r.loopMean(), 1.0f), "with no gap where the cancelled close was (mean %.3f)", r.loopMean());

        r.cmd(Looper::Tap); // overdub...
        r.run(300, 0.7f);
        r.cmd(Looper::Cancel); // ...cancelled
        r.run(3000, 0.0f);
        CHECK(r.lp.state() == Looper::Playing && near(r.loopMean(), 1.0f), "cancel after starting an overdub: no dub");

        Rig e;
        e.cmd(Looper::Tap);
        e.run(300, 1.0f);
        e.cmd(Looper::Cancel);
        CHECK(e.lp.state() == Looper::Empty, "cancel after starting a recording: empty");
    }

    // The undo stack: each hold removes one layer, newest first, and with
    // none left clears the loop. A small pool (3 s for a 1 s loop) keeps 3
    // layers undoable; older ones stay in the loop for good.
    {
        Rig r;
        r.lp.init(RATE, 3.0f, 0.0f, 3.0f);
        r.cmd(Looper::Tap);
        r.run(1000, 1.0f);
        r.cmd(Looper::Tap);
        r.run(3000, 0.0f);
        CHECK(r.lp.undoDepth() == 3, "undo depth 3 (%d)", r.lp.undoDepth());
        for (int i = 0; i < 5; ++i) { // five layers of 0.1
            r.cmd(Looper::Tap);
            r.run(1000, 0.1f);
            r.cmd(Looper::Tap);
            r.run(2500, 0.0f);
        }
        CHECK(near(r.loopMean(), 1.5f, 0.03f) && r.lp.layers() == 3, "5 layers, 3 undoable (mean %.3f)", r.loopMean());
        for (int i = 0; i < 3; ++i) {
            r.cmd(Looper::Hold);
            r.run(200, 0.0f);
        }
        CHECK(near(r.loopMean(), 1.2f, 0.03f) && r.lp.state() == Looper::Playing,
              "3 holds: back to the recording plus the 2 kept layers (mean %.3f)", r.loopMean());
        r.cmd(Looper::Hold);
        r.run(100, 0.0f);
        CHECK(r.lp.state() == Looper::Empty, "one more hold: cleared");
    }

    // Lost TAP: DOUBLE and HOLD arriving on their own still do the safe thing.
    {
        Rig r;
        r.cmd(Looper::Tap);
        r.run(1000, 1.0f);
        r.cmd(Looper::Tap);
        r.run(3000, 0.0f);
        r.cmd(Looper::Double);
        r.run(50, 0.0f);
        CHECK(r.lp.state() == Looper::Stopped, "DOUBLE alone: stop");
        r.run(3000, 0.0f);
        r.cmd(Looper::Hold);
        r.run(50, 0.0f);
        CHECK(r.lp.state() == Looper::Empty, "HOLD alone when stopped: clear");
        r.cmd(Looper::Hold);
        CHECK(r.lp.state() == Looper::Empty, "HOLD on empty: nothing");
    }

    // Stray double press while empty never leaves a sliver of a loop.
    {
        Rig r;
        r.cmd(Looper::Tap);
        r.run(120, 1.0f);
        r.cmd(Looper::Double);
        CHECK(r.lp.state() == Looper::Empty && r.lp.length() == 0, "tap + double from empty: nothing recorded");
    }

    // Seam: record a sine whose period does not divide the loop; playback must
    // not jump at the wrap.
    {
        Looper lp;
        lp.init(48000, 4.0f, 0.0f);
        const double f = 220.0 / 48000.0 * 2 * M_PI;
        long n = 0;
        auto step = [&](float& out) {
            if (n % 128 == 0) lp.service();
            const float in = float(0.5 * std::sin(f * double(n)));
            float r;
            lp.process(in, in, out, r);
            ++n;
            return in;
        };
        float o;
        lp.command(Looper::Tap);
        for (int i = 0; i < 48000 + 1234; ++i) step(o);
        lp.command(Looper::Tap);
        for (int i = 0; i < 48000 * 3; ++i) step(o); // first passes, tail done
        float prev = 0, worst = 0;
        double maxStep = 0.5 * f * 1.05; // a 220 Hz sine at 0.5 never moves more than this
        for (long i = 0; i < 2 * lp.length(); ++i) {
            float in;
            float r;
            if (n % 128 == 0) lp.service();
            lp.process(0.0f, 0.0f, in, r);
            ++n;
            if (i) worst = std::max(worst, std::fabs(in - prev));
            prev = in;
        }
        CHECK(worst <= maxStep * 1.5, "seam crossfaded: largest step %.4f (sine's own max %.4f)", worst, maxStep);
    }

    std::printf(failures ? "\n%d check(s) FAILED.\n" : "\nAll looper checks passed.\n", failures);
    return failures ? 1 : 0;
}
