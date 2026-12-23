// One-button audio looper for the headless host, driven by the EWI.
//
// Records the synth's own output (no audio input involved) and plays it back
// under the live synth. Controlled like a single-footswitch looper pedal
// (TC Ditto / Boss RC-1 style), from commands the NuEVI sends as CC loop_cc:
//
//   1 TAP     empty -> record; record -> close loop, play; play -> overdub;
//             overdub -> play; stopped -> play from the top
//   2 DOUBLE  stop (loop kept)
//   3 HOLD    playing: undo the most recent layer - each hold removes one
//             more, newest first; with none left the loop is cleared.
//             stopped: clear the loop
//   4 CANCEL  take back the TAP just sent (it was the start of the EWI's
//             Pinky + Special arming gesture, not a loop action)
//
// The EWI sends TAP the moment the button goes down, because loop timing is
// musical. DOUBLE, HOLD and CANCEL necessarily arrive later, after a TAP that
// has already acted - so for PROV_SECONDS after a TAP it is provisional, and
// those three first take it back, then act on the state from before it.
//
// Undo is a stack. Each overdub pass saves what it overwrote in a slot of the
// undo pool (undoSeconds of audio, split into loop-length slots, at most
// MAX_LAYERS). When the pool is full the oldest pass stays in the loop for
// good, so overdubbing never stops - only the depth of undo is limited.
//
// Volume: setVolume() scales playback (the loop's level against the live
// synth), ramped; it goes back to 1 when the loop is cleared.
//
// Real-time safety: everything is allocated in init(). process() and service()
// never allocate, lock or block. Restoring an overdub (undo, discard) is
// spread over audio periods by service(), JOB_CHUNK frames at a time;
// commands that arrive meanwhile wait in a small queue.
//
// Header-only and free of Vital/ALSA so tests/looper_test.cpp can run it.

#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <new>
#include <utility>
#include <vector>

class Looper {
public:
    enum State : int { Empty = 0, Recording = 1, Playing = 2, Overdubbing = 3, Stopped = 4 };
    enum Cmd : int { Tap = 1, Double = 2, Hold = 3, Cancel = 4 };

    static constexpr int MAX_LAYERS = 32;

    // maxSeconds of stereo loop, plus an undo pool of undoSeconds (at least
    // maxSeconds, so a full-length loop still has one undo).
    bool init(int sampleRate, float maxSeconds, float levelDb, float undoSeconds = 240.0f) {
        rate_ = sampleRate;
        maxFrames_ = long(double(sampleRate) * double(maxSeconds));
        if (maxFrames_ < sampleRate) maxFrames_ = sampleRate;
        level_ = std::pow(10.0f, levelDb * 0.05f);
        xf_ = std::max(1L, long(0.010 * sampleRate));       // seam crossfade, 10 ms
        rampStep_ = 1.0f / std::max(1.0f, 0.005f * float(sampleRate)); // 5 ms gain ramps
        provFrames_ = long(PROV_SECONDS * sampleRate);
        minLen_ = long(0.25 * sampleRate);
        poolFrames_ = std::max(maxFrames_, long(double(sampleRate) * double(undoSeconds)));
        try {
            loop_.assign(size_t(maxFrames_) * 2, 0.0f);
            pool_.assign(size_t(poolFrames_) * 2, 0.0f);
            head_.assign(size_t(xf_) * 2, 0.0f);
        } catch (const std::bad_alloc&) {
            loop_.clear(); pool_.clear();
            return false;
        }
        ok_ = true;
        return true;
    }

    bool ok() const { return ok_; }
    State state() const { return state_; }
    long length() const { return len_; }
    long position() const { return pos_; }
    int layers() const { return stackN_; }   // overdubs that can be undone
    int undoDepth() const { return slotCap_; }
    // Playback level, linear (1 = as recorded). RT thread.
    void setVolume(float gain) { volTarget_ = std::max(0.0f, std::min(4.0f, gain)); }
    float volume() const { return volTarget_; }
    bool busy() const { return job_.kind != JobNone; }
    // Bumped on every state change, so a non-RT thread can log them.
    int changes() const { return changes_.load(std::memory_order_relaxed); }

    // RT thread, on a MIDI command.
    void command(int cmd) {
        if (!ok_ || cmd < Tap || cmd > Cancel) return;
        if (busy() || qn_ > 0) { // after the running job, in order
            if (qn_ < Q) q_[qn_++] = cmd;
            return;
        }
        apply(cmd);
    }

    // RT thread, once per audio period: advance jobs, then run queued commands.
    void service() {
        if (!ok_) return;
        runJob();
        while (!busy() && qn_ > 0) {
            const int c = q_[0];
            for (int i = 1; i < qn_; ++i) q_[i - 1] = q_[i];
            --qn_;
            apply(c);
        }
    }

    // RT thread, every frame. in: the dry synth output. out: loop playback to
    // add to it (never includes the live input, which is already audible).
    void process(float inL, float inR, float& outL, float& outR) {
        outL = outR = 0.0f;
        if (!ok_) return;
        ++now_;

        if (state_ == Recording) {
            if (recHead_ < maxFrames_) {
                loop_[size_t(recHead_) * 2] = inL;
                loop_[size_t(recHead_) * 2 + 1] = inR;
                ++recHead_;
            } else {
                closeLoop(); // out of memory: close it, like a pedal at max time
            }
            return;
        }
        if (len_ <= 0) return;
        if (playTarget_ == 0.0f && playGain_ == 0.0f && !dubbing()) {
            if (clearPending_) reset();
            return;
        }

        const long p = pos_;
        float* L = &loop_[size_t(p) * 2];

        // Playback reads the loop as it was before this frame's overdub.
        if (vol_ < volTarget_) vol_ = std::min(volTarget_, vol_ + rampStep_);
        else if (vol_ > volTarget_) vol_ = std::max(volTarget_, vol_ - rampStep_);
        const float g = playGain_ * level_ * vol_;
        outL = L[0] * g;
        outR = L[1] * g;

        // First pass after closing: keep capturing past the loop end (so a
        // CANCEL can resume recording seamlessly), and fold that continuation
        // into the loop's first 10 ms so the seam crossfades instead of clicking.
        if (tailActive_) {
            const long t = len_ + tail_;
            if (t < maxFrames_) {
                loop_[size_t(t) * 2] = inL;
                loop_[size_t(t) * 2 + 1] = inR;
            }
            if (tail_ < xf_ && p == tail_) {
                const float w = float(p) / float(xf_);
                L[0] = L[0] * w + inL * (1.0f - w);
                L[1] = L[1] * w + inR * (1.0f - w);
            }
            if (++tail_ >= provFrames_) tailActive_ = false;
        }

        // Overdub, ramped in and out so it never clicks.
        if (dubbing()) {
            if (dubGain_ < dubTarget_) dubGain_ = std::min(dubTarget_, dubGain_ + rampStep_);
            else if (dubGain_ > dubTarget_) dubGain_ = std::max(dubTarget_, dubGain_ - rampStep_);
            if (cur_.visited < len_) { // first visit: keep the original for undo
                float* U = &pool_[(size_t(cur_.slot) * size_t(len_) + size_t(p)) * 2];
                U[0] = L[0];
                U[1] = L[1];
                ++cur_.visited;
            }
            L[0] += inL * dubGain_;
            L[1] += inR * dubGain_;
            if (state_ != Overdubbing && dubGain_ == 0.0f) finishPass();
        }

        if (playGain_ < playTarget_) playGain_ = std::min(playTarget_, playGain_ + rampStep_ * 0.5f);
        else if (playGain_ > playTarget_) playGain_ = std::max(playTarget_, playGain_ - rampStep_);

        if (++pos_ >= len_) pos_ = 0;
    }

private:
    static constexpr double PROV_SECONDS = 2.0; // HOLD is sent at 1.5 s, plus slack
    static constexpr long JOB_CHUNK = 32768;    // frames per period: ~0.2 s for a 60 s loop
    static constexpr int Q = 8;

    struct Pass {
        bool valid = false;
        int slot = 0;
        long start = 0;
        long visited = 0; // frames saved in its pool slot from start onwards
    };
    enum JobKind { JobNone = 0, JobRestore = 1 };
    struct Job {
        JobKind kind = JobNone;
        int slot = 0;
        long start = 0, total = 0, done = 0;
    };
    struct Prov {
        bool active = false;
        long at = 0;       // now_ when the TAP acted
        State pre = Empty; // state before it
    };

    bool dubbing() const { return cur_.valid && (state_ == Overdubbing || dubGain_ > 0.0f); }

    void changed() { changes_.fetch_add(1, std::memory_order_relaxed); }

    void reset() {
        state_ = Empty;
        len_ = recHead_ = pos_ = 0;
        playGain_ = playTarget_ = 0.0f;
        dubGain_ = dubTarget_ = 0.0f;
        cur_ = Pass();
        stackN_ = stackBase_ = slotCap_ = 0;
        volTarget_ = 1.0f; // a new loop starts at full level
        tailActive_ = false;
        tail_ = 0; // a CANCEL after this must not reopen an older recording
        clearPending_ = false;
    }

    void clearLoop() {
        // Fade out first; process() resets once silent.
        state_ = Empty;
        playTarget_ = 0.0f;
        dubTarget_ = 0.0f;
        dubGain_ = 0.0f;
        cur_.valid = false;
        clearPending_ = true;
        if (playGain_ == 0.0f) reset();
        changed();
    }

    void closeLoop() {
        len_ = recHead_;
        if (len_ < minLen_) { // a stray double press, not a loop
            reset();
            changed();
            return;
        }
        for (long i = 0; i < xf_ * 2 && i < len_ * 2; ++i) head_[size_t(i)] = loop_[size_t(i)];
        tail_ = 0;
        tailActive_ = true;
        pos_ = 0;
        playGain_ = 0.0f; // fade the first pass in, so the jump to the top is soft
        playTarget_ = 1.0f;
        stackN_ = stackBase_ = 0;
        slotCap_ = int(std::min<long>(MAX_LAYERS, poolFrames_ / len_));
        state_ = Playing;
        changed();
    }

    void startPass() {
        if (cur_.valid) { // the last pass is still fading out: it is finished now
            dubGain_ = 0.0f;
            finishPass();
        }
        cur_ = Pass();
        cur_.valid = true;
        // The next slot of the ring; if the stack is full, the oldest pass
        // stays in the loop for good and its slot is reused.
        if (stackN_ >= slotCap_) {
            stackBase_ = (stackBase_ + 1) % slotCap_;
            --stackN_;
        }
        cur_.slot = (stackBase_ + stackN_) % slotCap_;
        cur_.start = pos_;
        cur_.visited = 0;
        dubTarget_ = 1.0f;
        state_ = Overdubbing;
        changed();
    }

    // The overdub has fully faded out: it goes on the undo stack.
    void finishPass() {
        passes_[cur_.slot] = cur_;
        ++stackN_;
        cur_.valid = false;
    }

    int topSlot() const { return (stackBase_ + stackN_ - 1) % slotCap_; }

    // Undo: remove the most recent layer. With no overdubs left, the
    // recording itself - the loop is cleared.
    void popLayer() {
        if (stackN_ <= 0) {
            clearLoop();
            return;
        }
        startJob(JobRestore, passes_[topSlot()]);
        --stackN_;
        changed();
    }

    void endPassNow() {
        dubTarget_ = 0.0f;
        dubGain_ = 0.0f;
        if (cur_.valid) finishPass();
    }

    // Take back the overdub a provisional TAP started, without keeping it.
    void discardProvisional() {
        dubTarget_ = dubGain_ = 0.0f;
        if (cur_.valid) {
            const Pass p = cur_;
            cur_.valid = false;
            startJob(JobRestore, p);
        } else if (stackN_ > 0) { // already finished: it is the top layer
            startJob(JobRestore, passes_[topSlot()]);
            --stackN_;
        }
    }

    void startJob(JobKind kind, const Pass& p) {
        if (p.visited <= 0 || len_ <= 0) return;
        // One command can need two jobs in sequence (HOLD after a TAP: drop the
        // new overdub, then undo the one before). Finish the first; it is the
        // short one - at most PROV_SECONDS of a just-started overdub.
        while (job_.kind != JobNone) runJob();
        job_.kind = kind;
        job_.slot = p.slot;
        job_.start = p.start;
        job_.total = p.visited;
        job_.done = 0;
        runJob();
    }

    void runJob() {
        if (job_.kind == JobNone) return;
        const long end = std::min(job_.total, job_.done + JOB_CHUNK);
        float* U = pool_.data() + size_t(job_.slot) * size_t(len_) * 2;
        float* L = loop_.data();
        for (long k = job_.done; k < end; ++k) {
            const size_t i = size_t((job_.start + k) % len_) * 2;
            L[i] = U[i];
            L[i + 1] = U[i + 1];
        }
        job_.done = end;
        if (job_.done >= job_.total) job_.kind = JobNone;
    }

    bool provisional() const { return prov_.active && (now_ - prov_.at) <= provFrames_; }

    void apply(int cmd) {
        const bool prov = provisional();
        switch (cmd) {
        case Tap: tap(); break;
        case Double: prov ? doubleAfterTap() : doubleAlone(); prov_.active = false; break;
        case Hold: prov ? holdAfterTap() : holdAlone(); prov_.active = false; break;
        case Cancel: if (prov) cancelTap(); prov_.active = false; break;
        }
    }

    void tap() {
        Prov p;
        p.active = true;
        p.at = now_;
        p.pre = state_;
        switch (state_) {
        case Empty:
            if (clearPending_) reset();
            recHead_ = 0;
            len_ = 0;
            state_ = Recording;
            changed();
            break;
        case Recording:
            closeLoop();
            break;
        case Playing:
            startPass();
            break;
        case Overdubbing:
            dubTarget_ = 0.0f; // ramps out; finishPass() puts it on the undo stack
            state_ = Playing;
            changed();
            break;
        case Stopped:
            pos_ = 0;
            playGain_ = 0.0f;
            playTarget_ = 1.0f;
            state_ = Playing;
            changed();
            break;
        }
        prov_ = p;
    }

    void stop() {
        if (cur_.valid) endPassNow();
        playTarget_ = 0.0f;
        state_ = len_ > 0 ? Stopped : Empty;
        changed();
    }

    void doubleAfterTap() {
        switch (prov_.pre) {
        case Empty: reset(); changed(); break;              // never mind the recording
        case Playing: discardProvisional(); stop(); break;
        default: stop(); break;                             // Recording (loop closed), Overdubbing, Stopped
        }
    }

    void doubleAlone() {
        if (state_ == Recording) closeLoop();
        if (state_ != Empty) stop();
    }

    void holdAfterTap() {
        switch (prov_.pre) {
        case Empty:
        case Recording:
        case Stopped:
            clearLoop();
            break;
        case Playing: // the TAP started an overdub: drop it, then undo the layer before
            discardProvisional();
            state_ = Playing;
            popLayer();
            break;
        case Overdubbing: // the TAP ended an overdub: undo that one
            if (cur_.valid) endPassNow();
            state_ = Playing;
            popLayer();
            break;
        }
    }

    void holdAlone() {
        switch (state_) {
        case Playing: popLayer(); break;
        case Overdubbing: endPassNow(); state_ = Playing; popLayer(); break;
        case Empty: break;
        default: clearLoop(); break; // Stopped, Recording
        }
    }

    void cancelTap() {
        switch (prov_.pre) {
        case Empty:
            reset();
            break;
        case Recording: // reopen: the audio after the "close" was captured, so carry on
            if (tailActive_ || tail_ > 0) {
                for (long i = 0; i < xf_ * 2 && i < len_ * 2; ++i) loop_[size_t(i)] = head_[size_t(i)];
                recHead_ = std::min(maxFrames_, len_ + tail_);
                len_ = 0;
                tailActive_ = false;
                playGain_ = playTarget_ = 0.0f;
                stackN_ = stackBase_ = 0;
                state_ = Recording;
            }
            break;
        case Playing:
            discardProvisional();
            state_ = Playing;
            break;
        case Overdubbing: // carry on with the same pass
            if (!cur_.valid && stackN_ > 0) { // it had finished: take it off the stack again
                cur_ = passes_[topSlot()];
                --stackN_;
            }
            cur_.valid = true;
            dubTarget_ = 1.0f;
            state_ = Overdubbing;
            break;
        case Stopped:
            playTarget_ = 0.0f;
            state_ = Stopped;
            break;
        }
        changed();
    }

    bool ok_ = false;
    int rate_ = 48000;
    long maxFrames_ = 0, xf_ = 480, provFrames_ = 96000, minLen_ = 12000;
    float level_ = 1.0f, rampStep_ = 1.0f / 240.0f;
    long poolFrames_ = 0;
    std::vector<float> loop_, pool_, head_;

    State state_ = Empty;
    long len_ = 0, recHead_ = 0, pos_ = 0;
    long long now_ = 0;
    float playGain_ = 0.0f, playTarget_ = 0.0f;
    float dubGain_ = 0.0f, dubTarget_ = 0.0f;
    bool tailActive_ = false, clearPending_ = false;
    long tail_ = 0;
    Pass cur_;
    Pass passes_[MAX_LAYERS];
    int stackN_ = 0, stackBase_ = 0, slotCap_ = 0;
    float vol_ = 1.0f, volTarget_ = 1.0f;
    Prov prov_;
    Job job_;
    int q_[Q] = {};
    int qn_ = 0;
    std::atomic<int> changes_{0};
};
