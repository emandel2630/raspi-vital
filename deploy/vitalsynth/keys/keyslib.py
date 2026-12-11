"""Helpers for hand-built EWI keyboard patches (see make_keys.py).

Conventions shared with the rest of the RaspiSynth bank:
- mono, legato, ~37 ms legato-only glide, velocity ignored
- breath arrives on macro 1 and drives the oscillator LEVELS from silence
  (amplitude = breath^2), plus some brightness
- macro 1 is stored at 0 so a freshly loaded patch is silent until breath
- nothing may add to an oscillator level except through macro 1, or the patch
  would sound with no breath
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

_S2V = os.environ.get("SOUND2VITAL", os.path.join(os.path.dirname(__file__), "../../../../sound2vital"))
sys.path.insert(0, os.path.abspath(_S2V))

from sound2vital.vital import params as vp  # noqa: E402
from sound2vital.vital.patch import SINE_LFO, VitalPatch  # noqa: E402
from sound2vital.vital.sample import make_sample  # noqa: E402
from sound2vital.vital.wavetable import saw_table, wave_source_table  # noqa: E402

N = 2048
TH = 2 * np.pi * np.arange(N) / N


# ----------------------------------------------------------------- wavetables
def additive(amps: dict[int, float], phases: dict[int, float] | None = None) -> np.ndarray:
    y = np.zeros(N)
    for k, a in amps.items():
        if a and 0 < k < N // 2:
            y += a * np.sin(k * TH + (phases or {}).get(k, 0.0))
    return y


def spectrum(frame: np.ndarray, kmax: int = 64) -> np.ndarray:
    return np.abs(np.fft.rfft(frame))[1:kmax + 1] / (N / 2)


def bandlimit(frame: np.ndarray, kmax: int) -> np.ndarray:
    f = np.fft.rfft(frame)
    f[0] = 0
    f[kmax + 1:] = 0
    return np.fft.irfft(f, N)


def equal_rms(frames: list[np.ndarray], growth: list[float] | None = None) -> list[np.ndarray]:
    out = []
    for i, f in enumerate(frames):
        r = np.sqrt(np.mean(f ** 2)) + 1e-12
        out.append(f / r * (growth[i] if growth else 1.0))
    return out


def table(name: str, frames: list[np.ndarray]) -> dict:
    """Keyframes spread evenly over 0..256, crossfaded linearly in time.
    Scaled by the table's global peak so relative frame levels survive."""
    peak = max(np.max(np.abs(f)) for f in frames) + 1e-12
    frames = [f / peak for f in frames]
    if len(frames) == 1:
        pos = [0]
    else:
        pos = [int(round(i * 256 / (len(frames) - 1))) for i in range(len(frames))]
    return wave_source_table(name, frames, pos, interpolation=0, style=1)


def sine_table() -> dict:
    return table("Sine", [np.sin(TH)])


# ---------------------------------------------------------------------- patch
def base(name: str, comments: str, glide_ms: float = 37.0, style: str = "Keys") -> VitalPatch:
    p = VitalPatch(name, author="RaspiSynth EWI keys", style=style)
    p.comments = comments
    p.name_macro(0, "BREATH")
    p.set_many({
        "polyphony": 1, "legato": 1, "voice_priority": 0, "velocity_track": 0.0,
        "pitch_bend_range": 2, "portamento_force": 0, "portamento_scale": 0,
        "portamento_slope": 0, "portamento_time": math.log2(glide_ms / 1000.0),
        "oversampling": 1, "macro_control_1": 0.0, "mod_wheel": 0.0,
        "volume": 5473.0404,
        "osc_1_on": 0, "osc_2_on": 0, "osc_3_on": 0, "sample_on": 0,
        "filter_1_on": 0, "filter_2_on": 0,
    })
    return p


def env(p: VitalPatch, n: int, a: float, d: float, s: float, r: float,
        dpow: float = -2.0, hold: float = 0.0) -> None:
    p.set_many({
        f"env_{n}_delay": 0.0, f"env_{n}_attack": vp.env_seconds(a), f"env_{n}_hold": vp.env_short_seconds(hold),
        f"env_{n}_decay": vp.env_seconds(d), f"env_{n}_sustain": s, f"env_{n}_release": vp.env_seconds(r),
        f"env_{n}_attack_power": 0.0, f"env_{n}_decay_power": dpow, f"env_{n}_release_power": -2.0,
    })


def osc(p: VitalPatch, i: int, tbl: dict, amp: float, transpose: float = 0, cents: float = 0,
        frame: float = 0, unison: int = 1, detune: float = 2.0, pan: float = 0.0,
        random_phase: float = 1.0, breath: bool = True, spread: float = 1.0) -> int | None:
    """Turn oscillator i on through filter 1. With breath=True the level is 0
    and macro 1 lifts it to `amp` (returns that modulation's slot)."""
    p.set_wavetable(i - 1, tbl)
    p.set_many({
        f"osc_{i}_on": 1, f"osc_{i}_transpose": transpose, f"osc_{i}_tune": cents / 100.0,
        f"osc_{i}_wave_frame": frame, f"osc_{i}_unison_voices": unison, f"osc_{i}_unison_detune": detune,
        f"osc_{i}_pan": pan, f"osc_{i}_random_phase": random_phase, f"osc_{i}_destination": 0,
        f"osc_{i}_stereo_spread": spread, f"filter_1_osc{i}_input": 1,
    })
    if not breath:
        p.set(f"osc_{i}_level", math.sqrt(amp))
        return None
    p.set(f"osc_{i}_level", 0.0)
    return p.add_modulation("macro_control_1", f"osc_{i}_level", math.sqrt(amp))


def osc_gated(p: VitalPatch, i: int, tbl: dict, amp: float, gate: str, **kw) -> int:
    """Oscillator whose breath->level amount is itself scaled by `gate`
    (an envelope or the mod wheel): level = breath * gate * sqrt(amp)."""
    slot = osc(p, i, tbl, 0.0, **kw)
    p.add_modulation(gate, f"modulation_{slot}_amount", math.sqrt(amp) / 2.0)
    return slot


def noise(p: VitalPatch, seconds: float = 0.6, seed: int = 7, color: float = 0.0) -> None:
    rng = np.random.default_rng(seed)
    n = int(44100 * seconds)
    x = rng.standard_normal(n)
    if color:  # one-pole lowpass toward pink/brown
        y = np.zeros(n)
        acc = 0.0
        for j in range(n):
            acc += (x[j] - acc) * (1.0 - color)
            y[j] = acc
        x = y
    x /= np.max(np.abs(x)) + 1e-9
    p.set_sample(make_sample("Noise", x * 0.9, 44100))
    p.set_many({"sample_on": 1, "sample_level": 0.0, "sample_loop": 1, "sample_keytrack": 0,
                "sample_random_phase": 1, "sample_destination": 0, "filter_1_sample_input": 1})


def filt(p: VitalPatch, hz: float, res: float = 0.15, keytrack: float = 0.0, db24: bool = False,
         model: int = 0, breath_semis: float = 0.0, blend: float = 0.0, drive: float = 0.0) -> None:
    p.set_many({
        "filter_1_on": 1, "filter_1_model": model, "filter_1_style": 1 if db24 else 0,
        "filter_1_cutoff": vp.cutoff_midi(vp.hz_to_midi(hz)), "filter_1_resonance": res,
        "filter_1_keytrack": keytrack, "filter_1_blend": blend, "filter_1_drive": drive, "filter_1_mix": 1.0,
    })
    if breath_semis:
        p.add_modulation("macro_control_1", "filter_1_cutoff", breath_semis / 128.0)


def lfo(p: VitalPatch, n: int, hz: float, free: bool = True, phase: float = 0.0, fade: float = 0.0) -> None:
    p.set_lfo(n - 1, dict(SINE_LFO))
    p.set_many({f"lfo_{n}_frequency": vp.lfo_hz(hz), f"lfo_{n}_sync": 0,
                f"lfo_{n}_sync_type": 1 if free else 0, f"lfo_{n}_phase": phase,
                f"lfo_{n}_fade_time": fade, f"lfo_{n}_smooth_mode": 1})


def wheel_scaled(p: VitalPatch, source: str, dest: str, amount: float, bipolar: bool = True,
                 stereo: bool = False, base_amount: float = 0.0) -> int:
    """source -> dest with depth `base_amount` at wheel 0 rising to `amount` at wheel full."""
    slot = p.add_modulation(source, dest, base_amount, bipolar=bipolar, stereo=stereo)
    p.add_modulation("mod_wheel", f"modulation_{slot}_amount", (amount - base_amount) / 2.0)
    return slot


def vol_dip(db: float) -> float:
    """modulation amount on `volume` (default -6 dB) that dips it by `db` dB."""
    raw0 = 5473.0404
    raw1 = (math.sqrt(raw0) - abs(db)) ** 2
    return (raw1 - raw0) / 7399.4404


# -------------------------------------------------------------------- effects
def chorus(p: VitalPatch, wet: float, hz: float = 0.5, depth: float = 0.5, voices: int = 1,
           feedback: float = 0.0, d1_ms: float = 4.0, d2_ms: float = 9.0, cutoff: float = 60.0) -> None:
    p.set_many({"chorus_on": 1, "chorus_dry_wet": wet, "chorus_sync": 0,
                "chorus_frequency": max(-6.0, min(3.0, math.log2(hz))), "chorus_mod_depth": depth,
                "chorus_voices": voices, "chorus_feedback": feedback, "chorus_cutoff": cutoff,
                "chorus_delay_1": math.log2(d1_ms / 1000.0), "chorus_delay_2": math.log2(d2_ms / 1000.0)})


def phaser(p: VitalPatch, wet: float, hz: float = 0.4, center_hz: float = 900.0, depth_semis: float = 24.0,
           feedback: float = 0.4) -> None:
    p.set_many({"phaser_on": 1, "phaser_dry_wet": wet, "phaser_sync": 0,
                "phaser_frequency": max(-5.0, min(2.0, math.log2(hz))),
                "phaser_center": vp.hz_to_midi(center_hz), "phaser_mod_depth": depth_semis,
                "phaser_feedback": feedback, "phaser_blend": 1.0})


def reverb(p: VitalPatch, wet: float, seconds: float = 1.2, size: float = 0.5,
           low_cut: float = 30.0, high_cut: float = 100.0) -> None:
    p.set_many({"reverb_on": 1, "reverb_dry_wet": wet, "reverb_decay_time": math.log2(seconds),
                "reverb_size": size, "reverb_pre_low_cutoff": low_cut, "reverb_pre_high_cutoff": high_cut,
                "reverb_chorus_amount": 0.1})


def drive(p: VitalPatch, db: float, kind: int = 0, mix: float = 1.0) -> None:
    p.set_many({"distortion_on": 1, "distortion_type": kind, "distortion_drive": db, "distortion_mix": mix,
                "distortion_filter_order": 0})


def eq(p: VitalPatch, low: tuple | None = None, band: tuple | None = None, high: tuple | None = None) -> None:
    """low = (hz, gain_db) shelf or (hz, 'cut'); band = (hz, gain_db[, q]);
    high = (hz, gain_db) shelf or (hz, 'cut')."""
    p.set("eq_on", 1)
    if low:
        cut = low[1] == "cut"
        p.set_many({"eq_low_cutoff": vp.hz_to_midi(low[0]), "eq_low_mode": 1 if cut else 0,
                    "eq_low_gain": 0.0 if cut else low[1]})
    if band:
        p.set_many({"eq_band_cutoff": vp.hz_to_midi(band[0]), "eq_band_mode": 0, "eq_band_gain": band[1],
                    "eq_band_resonance": band[2] if len(band) > 2 else 0.4473})
    if high:
        cut = high[1] == "cut"
        p.set_many({"eq_high_cutoff": vp.hz_to_midi(high[0]), "eq_high_mode": 1 if cut else 0,
                    "eq_high_gain": 0.0 if cut else high[1]})
