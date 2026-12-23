#!/usr/bin/env python3
"""Build the EWI "classic keys" patches: electric pianos, keyboards, organs.

    make_keys.py OUTDIR [--start 6] [--audition]

Writes NN-slug.vital files numbered from --start. --audition also stores
breath (macro 1) at 0.85 so the patches sound in a renderer without a breath
controller; never deploy those, a patch must load silent.

Every patch: mono/legato with the bank's glide, breath on macro 1 driving
level (and some brightness), one performance control on the mod wheel, and an
EQ stage tuned against rendered spectra. Needs the sibling sound2vital checkout
for its .vital writer (or $SOUND2VITAL).
"""

from __future__ import annotations

import argparse
import math
import os

import numpy as np

import keyslib as k
from keyslib import N, TH

RNG = np.random.default_rng(1968)


# ------------------------------------------------------------ wavetable recipes
def geometric_table(name: str, r_lo: float, r_hi: float, frames: int, h2: float = 1.0, even: float = 1.0,
                    kmax: int = 32) -> dict:
    """Harmonic k at r^(k-1): r is how hard the note was hit. This is what a
    reed or tine swinging past a pickup gives - one pulse per cycle that
    sharpens as the swing grows."""
    out, growth = [], []
    for i, r in enumerate(np.linspace(r_lo, r_hi, frames)):
        amps = {h: r ** (h - 1) * (even if h % 2 == 0 else 1.0) for h in range(1, kmax + 1)}
        amps[2] *= h2
        out.append(k.additive(amps))
        growth.append(1.0 + 0.3 * i / (frames - 1))
    return k.table(name, k.equal_rms(out, growth))


def rhodes_table(r_hi: float = 0.6, h2: float = 1.5) -> dict:
    """Rhodes tine + pickup: strong fundamental and octave, bark on top."""
    return geometric_table("Rhodes tine", 0.14, r_hi, 13, h2=h2)


def wurli_table() -> dict:
    """Wurlitzer reed + capacitive pickup: hollower (weak evens), reedier."""
    return geometric_table("Wurli reed", 0.2, 0.7, 13, even=0.8)


def fm_tine_table(ratio: int, idx_max: float, frames: int) -> dict:
    """FM tine pair with the carrier's own fundamental removed, so it adds
    only the bell partials (no beating against the body)."""
    out = []
    for i in np.linspace(0.0, idx_max, frames):
        y = np.sin(TH + i * np.sin(ratio * TH))
        y = y - np.sin(TH) * (2.0 * np.mean(y * np.sin(TH)))
        out.append(y)
    return k.table("FM tine", out)


def fm_table(name: str, ratio: int, idx_max: float, frames: int) -> dict:
    return k.table(name, [np.sin(TH + i * np.sin(ratio * TH)) for i in np.linspace(0.0, idx_max, frames)])


def string_table(name: str, strike: float, pickup: float | None, slope: float, kmax: int,
                 damp: float, frames: int = 12, damp_pow: float = 1.0) -> dict:
    """Struck/plucked string: comb from the strike point (and pickup point),
    upper partials dying first as the frames advance."""
    out = []
    for t in np.linspace(0.0, 1.0, frames):
        amps = {}
        for h in range(1, kmax + 1):
            a = abs(math.sin(h * math.pi * strike)) / h ** slope
            if pickup:
                a *= abs(math.sin(h * math.pi * pickup))
            amps[h] = a * math.exp(-damp * t * (h - 1) ** damp_pow)
        ph = {h: (h * 2.399) % (2 * math.pi) for h in amps}
        out.append(k.additive(amps, ph))
    growth = list(np.linspace(1.0, 0.8, frames))
    return k.table(name, k.equal_rms(out, growth))


def _spread_phases(amps: dict[int, float]) -> dict[int, float]:
    return {h: float(RNG.uniform(0, 2 * math.pi)) for h in amps}


DRAWBAR_HARMONICS = [1, 3, 2, 4, 6, 8, 10, 12, 16]  # of the 16' pitch


def hammond_frame(drawbars: str) -> np.ndarray:
    amps: dict[int, float] = {}
    for n, h in zip(drawbars, DRAWBAR_HARMONICS):
        if n != "0":
            amps[h] = amps.get(h, 0.0) + 10 ** (-3.0 * (8 - int(n)) / 20.0)
    # a little tonewheel impurity and leakage, so it is not a lab sine bank
    for h in list(amps):
        amps[h * 2] = amps.get(h * 2, 0.0) + 0.02 * amps[h]
        amps[h * 3] = amps.get(h * 3, 0.0) + 0.012 * amps[h]
    return k.additive(amps, _spread_phases(amps))


def hammond_table(*drawbars: str) -> dict:
    return k.table("Drawbars " + "/".join(drawbars), [hammond_frame(d) for d in drawbars])


def rank(amps: dict[int, float], foot_mult: int, level: float, kind: str) -> None:
    """Add one organ rank to `amps` (harmonic numbers of the 16' pitch)."""
    if kind == "sine":
        spec = {1: 1.0, 2: 0.03}
    elif kind == "reed":                    # transistor divide-down, buzzy
        spec = {h: 1.0 / h for h in range(1, 25)}
    elif kind == "principal":
        spec = dict(zip(range(1, 10), [1, .55, .35, .18, .12, .07, .05, .03, .02]))
    elif kind == "flute":
        spec = {1: 1.0, 2: 0.12, 3: 0.2, 5: 0.04}
    elif kind == "trumpet":
        spec = {h: 1.0 / h ** 0.75 * math.exp(-h / 14.0) for h in range(1, 28)}
    else:
        raise ValueError(kind)
    for h, a in spec.items():
        amps[h * foot_mult] = amps.get(h * foot_mult, 0.0) + level * a


def organ_frame(ranks: list[tuple[int, float, str]]) -> np.ndarray:
    amps: dict[int, float] = {}
    for foot_mult, level, kind in ranks:
        rank(amps, foot_mult, level, kind)
    return k.additive(amps, _spread_phases(amps))


def formant_saw_table(name: str, kmax: int, slope: float, formants: list[tuple[float, float, float]]) -> dict:
    amps = {}
    for h in range(1, kmax + 1):
        g = 1.0 + sum(gain * math.exp(-((h - c) / w) ** 2) for c, w, gain in formants)
        amps[h] = g / h ** slope
    return k.table(name, [k.additive(amps, {h: (h * h * 0.11) % (2 * math.pi) for h in amps})])


# ------------------------------------------------------------- shared wiring
def leslie(p, oscs: list[int], slow: float = 0.75, fast: float = 6.6, pan: float = 0.55,
           dip_db: float = 2.5, cents: float = 7.0, tone_semis: float = 4.0) -> None:
    """Rotary speaker from two quadrature LFOs: pan + level, and doppler +
    horn-tone. The mod wheel runs the rotor from chorale to tremolo."""
    k.lfo(p, 1, slow, free=True, phase=0.0)
    k.lfo(p, 2, slow, free=True, phase=0.25)
    span = (math.log2(fast) - math.log2(slow)) / 16.0
    p.add_modulation("mod_wheel", "lfo_1_frequency", span)
    p.add_modulation("mod_wheel", "lfo_2_frequency", span)
    for i in oscs:
        p.add_modulation("lfo_1", f"osc_{i}_pan", pan, bipolar=True)
        p.add_modulation("lfo_2", f"osc_{i}_tune", cents / 100.0, bipolar=True)
    p.add_modulation("lfo_1", "volume", k.vol_dip(dip_db))
    p.add_modulation("lfo_2", "filter_1_cutoff", 2.0 * tone_semis / 128.0, bipolar=True)


def tape_wow(p, oscs: list[int], base_cents: float, wheel_cents: float) -> None:
    p.set_many({"random_1_frequency": math.log2(0.9), "random_1_sync": 0, "random_1_style": 0})
    k.lfo(p, 3, 7.3, free=True)
    for i in oscs:
        k.wheel_scaled(p, "random_1", f"osc_{i}_tune", wheel_cents / 100.0 * 2, base_amount=base_cents / 100.0 * 2)
        k.wheel_scaled(p, "lfo_3", f"osc_{i}_tune", 0.06, base_amount=0.012)


# -------------------------------------------------------------------- patches
def rhodes_suitcase():
    p = k.base("Rhodes Suitcase - Riders", "Fender Rhodes Mk I suitcase, mellow and round ('Riders on the Storm'). "
               "Tongue a note for the tine and bark, slur for glide. WHEEL: stereo tremolo depth.")
    k.env(p, 1, 0.0015, 3.2, 0.72, 0.16)
    k.env(p, 2, 0.0, 0.55, 0.0, 0.3)
    k.env(p, 3, 0.0, 0.22, 0.0, 0.1)
    k.osc(p, 1, rhodes_table(0.55, 1.6), 0.85, frame=24, random_phase=0)
    p.add_modulation("env_2", "osc_1_wave_frame", 70 / 256)
    p.add_modulation("macro_control_1", "osc_1_wave_frame", 105 / 256)
    k.osc_gated(p, 2, k.sine_table(), 0.05, "env_3", transpose=39, cents=20, random_phase=0)
    k.filt(p, 2300, res=0.1, keytrack=0.3, breath_semis=9)
    k.lfo(p, 1, 5.3, free=True)
    for i in (1, 2):
        k.wheel_scaled(p, "lfo_1", f"osc_{i}_pan", 0.9)
    k.reverb(p, 0.10, 1.1)
    k.eq(p, low=(110, -2.0), band=(450, 1.5), high=(3500, -2.0))
    return p


def rhodes_phaser():
    p = k.base("Rhodes Phaser - Just The Way", "Rhodes Stage through a slow phaser ('Just the Way You Are', Steely Dan). "
               "WHEEL: phaser deeper and faster.")
    k.env(p, 1, 0.0015, 3.0, 0.72, 0.16)
    k.env(p, 2, 0.0, 0.5, 0.0, 0.3)
    k.env(p, 3, 0.0, 0.25, 0.0, 0.1)
    k.osc(p, 1, rhodes_table(0.6, 1.5), 0.85, frame=36, random_phase=0)
    p.add_modulation("env_2", "osc_1_wave_frame", 70 / 256)
    p.add_modulation("macro_control_1", "osc_1_wave_frame", 110 / 256)
    k.osc_gated(p, 2, k.sine_table(), 0.07, "env_3", transpose=39, cents=20, random_phase=0)
    k.filt(p, 3000, res=0.1, keytrack=0.3, breath_semis=9)
    k.phaser(p, 0.5, hz=0.33, center_hz=800, depth_semis=30, feedback=0.45)
    p.add_modulation("mod_wheel", "phaser_dry_wet", 0.5)
    p.add_modulation("mod_wheel", "phaser_frequency", math.log2(1.3 / 0.33) / 7.0)
    k.reverb(p, 0.10, 1.1)
    k.eq(p, low=(110, -2.0), band=(600, 1.0), high=(3500, -1.0))
    return p


def rhodes_dyno():
    p = k.base("Rhodes Dyno - 80s Ballad", "Dyno-My-Piano Rhodes: glassy, bell-forward, scooped ('80s ballad / LA session'). "
               "WHEEL: stereo chorus.")
    k.env(p, 1, 0.0015, 3.2, 0.7, 0.2)
    k.env(p, 2, 0.0, 0.45, 0.0, 0.3)
    k.env(p, 3, 0.0, 0.4, 0.12, 0.15)
    k.osc(p, 1, rhodes_table(0.66, 1.2), 0.8, frame=40, random_phase=0)
    p.add_modulation("env_2", "osc_1_wave_frame", 60 / 256)
    p.add_modulation("macro_control_1", "osc_1_wave_frame", 110 / 256)
    k.osc_gated(p, 2, k.sine_table(), 0.16, "env_3", transpose=36, cents=4, random_phase=0)
    k.filt(p, 5200, res=0.1, keytrack=0.3, breath_semis=8)
    k.chorus(p, 0.12, hz=0.6, depth=0.45, voices=1, d1_ms=5, d2_ms=11, cutoff=40)
    p.add_modulation("mod_wheel", "chorus_dry_wet", 0.45)
    k.reverb(p, 0.14, 1.5)
    k.eq(p, low=(140, -3.0), band=(500, -3.0, 0.3), high=(2500, 2.5))
    return p


def wurlitzer():
    p = k.base("Wurlitzer 200A - Dreamer", "Wurlitzer 200A reed piano: nasal, barks when pushed (Supertramp 'Dreamer', "
               "'What'd I Say'). WHEEL: tremolo depth.")
    k.env(p, 1, 0.0015, 2.2, 0.7, 0.11)
    k.env(p, 2, 0.0, 0.3, 0.0, 0.2)
    k.osc(p, 1, wurli_table(), 0.85, frame=36, random_phase=0)
    p.add_modulation("env_2", "osc_1_wave_frame", 75 / 256)
    p.add_modulation("macro_control_1", "osc_1_wave_frame", 125 / 256)
    k.filt(p, 3000, res=0.2, keytrack=0.3, breath_semis=8)
    k.drive(p, 3.0, kind=0, mix=0.6)
    k.lfo(p, 1, 5.8, free=True)
    k.wheel_scaled(p, "lfo_1", "volume", k.vol_dip(8.0), bipolar=False)
    k.reverb(p, 0.08, 0.9)
    k.eq(p, low=(120, -3.0), band=(900, 2.0), high=(4000, -2.0))
    return p


def dx7_epiano():
    p = k.base("DX7 E.Piano - 80s", "Yamaha DX7 'E.PIANO 1': FM tine over a glassy body, the 80s ballad piano. "
               "WHEEL: stereo chorus.")
    k.env(p, 1, 0.001, 3.6, 0.7, 0.25)
    k.env(p, 2, 0.0, 0.7, 0.0, 0.3)
    k.env(p, 3, 0.0, 0.4, 0.06, 0.2)
    k.osc(p, 1, fm_table("FM 1:1", 1, 2.4, 13), 0.6, frame=16, cents=2, random_phase=0)
    p.add_modulation("env_2", "osc_1_wave_frame", 80 / 256)
    p.add_modulation("macro_control_1", "osc_1_wave_frame", 90 / 256)
    k.osc(p, 2, fm_tine_table(14, 1.5, 9), 0.3, frame=14, cents=-2, random_phase=0)
    p.add_modulation("env_3", "osc_2_wave_frame", 200 / 256)
    k.filt(p, 7000, res=0.05, keytrack=0.3, breath_semis=6)
    k.chorus(p, 0.0, hz=0.7, depth=0.4, voices=1, d1_ms=5, d2_ms=12, cutoff=30)
    p.add_modulation("mod_wheel", "chorus_dry_wet", 0.5)
    k.reverb(p, 0.16, 1.7)
    k.eq(p, low=(120, -2.0), band=(700, -1.5), high=(5000, 1.5))
    return p


def clavinet():
    p = k.base("Clavinet D6 - Superstition", "Hohner Clavinet D6, both pickups, bright and percussive ('Superstition'). "
               "WHEEL: wah pedal (heel to toe = wheel up to down).")
    k.env(p, 1, 0.001, 1.6, 0.7, 0.05)
    k.env(p, 2, 0.0, 0.8, 0.0, 0.2)
    k.osc(p, 1, string_table("Clav string", 0.11, 0.23, 1.0, 48, 0.1), 0.8, frame=120, random_phase=0)
    p.add_modulation("env_2", "osc_1_wave_frame", -120 / 256)
    p.add_modulation("macro_control_1", "osc_1_wave_frame", -60 / 256)
    k.filt(p, 5200, res=0.3, keytrack=0.2, breath_semis=6)
    p.add_modulation("mod_wheel", "filter_1_cutoff", -40 / 128)
    p.add_modulation("mod_wheel", "filter_1_resonance", 0.35)
    k.drive(p, 4.0, kind=0, mix=0.7)
    k.eq(p, low=(130, "cut"), band=(1500, 3.0), high=(5000, 1.0))
    return p


def cp70():
    p = k.base("CP-70 Electric Grand", "Yamaha CP-70 electric grand: real strings on piezo pickups, thin and bright "
               "(Genesis 'That's All', 'New Year's Day'). WHEEL: chorus.")
    k.env(p, 1, 0.001, 3.0, 0.7, 0.2)
    k.env(p, 2, 0.0, 1.2, 0.0, 0.3)
    k.osc(p, 1, string_table("CP string", 0.125, None, 1.05, 40, 0.09), 0.75, frame=140, unison=2, detune=1.4,
          random_phase=0, spread=0.5)
    p.add_modulation("env_2", "osc_1_wave_frame", -140 / 256)
    p.add_modulation("macro_control_1", "osc_1_wave_frame", -50 / 256)
    k.filt(p, 6000, res=0.1, keytrack=0.3, breath_semis=6)
    k.chorus(p, 0.0, hz=0.5, depth=0.5, voices=1, d1_ms=6, d2_ms=13, cutoff=40)
    p.add_modulation("mod_wheel", "chorus_dry_wet", 0.5)
    k.reverb(p, 0.13, 1.4)
    k.eq(p, low=(150, -4.0), band=(2200, 2.5), high=(6000, 1.0))
    return p


def _click(p, level: float, seconds: float = 0.012) -> None:
    k.noise(p, 0.5)
    k.env(p, 3, 0.0, seconds, 0.0, 0.01)
    p.add_modulation("env_3", "sample_level", math.sqrt(level))


def b3_jazz():
    p = k.base("B3 Jazz - Jimmy Smith", "Hammond B3, 888000000 with 3rd-harmonic percussion and key click (Jimmy Smith, "
               "'Green Onions'). Percussion fires on tongued notes only, like the real one. WHEEL: Leslie slow to fast.")
    k.env(p, 1, 0.002, 1.0, 1.0, 0.03)
    k.env(p, 2, 0.0, 0.38, 0.0, 0.1)
    k.osc(p, 1, hammond_table("888000000"), 0.8, transpose=-12)
    k.osc_gated(p, 2, k.sine_table(), 0.4, "env_2", transpose=19, cents=2)
    _click(p, 0.05)
    k.filt(p, 5500, res=0.0, keytrack=0.0, breath_semis=4)
    leslie(p, [1, 2])
    k.drive(p, 4.0, kind=0, mix=0.6)
    k.reverb(p, 0.10, 1.0)
    k.eq(p, low=(90, -2.0), band=(1200, 1.5), high=(5000, -1.0))
    return p


def b3_whiter_shade():
    p = k.base("B3 Ballad - Whiter Shade", "Hammond with soft drawbars 688600000 and scanner chorus ('A Whiter Shade of "
               "Pale'). WHEEL: Leslie slow to fast.")
    k.env(p, 1, 0.004, 1.0, 1.0, 0.05)
    k.osc(p, 1, hammond_table("688600000"), 0.8, transpose=-12)
    _click(p, 0.025)
    k.filt(p, 4500, res=0.0, keytrack=0.0, breath_semis=4)
    leslie(p, [1], slow=0.7, fast=6.4)
    k.chorus(p, 0.22, hz=6.9, depth=0.12, voices=1, d1_ms=1.5, d2_ms=2.5, cutoff=30)
    k.reverb(p, 0.18, 1.8)
    k.eq(p, low=(90, -1.0), band=(700, 1.0), high=(4500, -2.0))
    return p


def b3_rock():
    p = k.base("B3 Rock - Smoke On The Water", "Hammond, all drawbars out, into an overdriven stack (Jon Lord / Deep Purple). "
               "Blow harder for more growl. WHEEL: more overdrive.")
    k.env(p, 1, 0.002, 1.0, 1.0, 0.03)
    k.osc(p, 1, hammond_table("888888888"), 0.85, transpose=-12)
    _click(p, 0.06)
    k.filt(p, 4200, res=0.05, keytrack=0.0, breath_semis=5)
    k.drive(p, 13.0, kind=0, mix=1.0)
    # the clipped stack comes out ~10 dB hotter than the rest of the bank; pull it
    # back here so the Pi's loudness normalizer (+-15 dB) is not pinned at its limit
    p.set("volume", (80.0 - 15.0) ** 2)
    p.add_modulation("mod_wheel", "distortion_drive", 11.0 / 60.0)
    k.chorus(p, 0.18, hz=6.9, depth=0.12, voices=1, d1_ms=1.5, d2_ms=2.5, cutoff=30)
    k.reverb(p, 0.10, 1.0)
    k.eq(p, low=(110, -3.0), band=(1100, 2.5), high=(4500, -3.0))
    return p


def vox_continental():
    p = k.base("Vox Continental - Light My Fire", "Vox Continental transistor organ: thin, bright, reedy ('Light My Fire', "
               "'House of the Rising Sun'). WHEEL: vibrato.")
    k.env(p, 1, 0.002, 1.0, 1.0, 0.03)
    frame = organ_frame([(2, 1.0, "sine"), (2, 0.35, "reed"), (4, 0.7, "sine"), (4, 0.2, "reed"),
                         (6, 0.25, "sine"), (8, 0.3, "sine"), (10, 0.18, "sine"), (16, 0.2, "sine")])
    k.osc(p, 1, k.table("Vox 8+4+IV", [frame]), 0.8, transpose=-12)
    k.filt(p, 6000, res=0.0, keytrack=0.0, breath_semis=4)
    k.lfo(p, 1, 6.6, free=True)
    k.wheel_scaled(p, "lfo_1", "osc_1_tune", 0.2)
    k.reverb(p, 0.10, 1.0)
    k.eq(p, low=(160, -3.0), band=(2200, 2.0), high=(6000, -1.0))
    return p


def farfisa():
    p = k.base("Farfisa Compact - Wooly Bully", "Farfisa combo organ: buzzy, nasal, cheap in the best way ('Wooly Bully', "
               "60s garage). WHEEL: fast vibrato.")
    k.env(p, 1, 0.002, 1.0, 1.0, 0.03)
    amps: dict[int, float] = {}
    for h in range(1, 33):
        amps[h] = amps.get(h, 0.0) + (1.0 / h ** 1.0) * (0.6 if h == 1 else 1.0)       # strings 8'
        amps[2 * h] = amps.get(2 * h, 0.0) + 0.5 / h ** 1.0                           # strings 4'
    k.osc(p, 1, k.table("Farfisa 8+4", [k.additive(amps, _spread_phases(amps))]), 0.75)
    k.filt(p, 3200, res=0.1, keytrack=0.0, breath_semis=4)
    k.lfo(p, 1, 7.0, free=True)
    k.wheel_scaled(p, "lfo_1", "osc_1_tune", 0.3)
    k.reverb(p, 0.12, 1.1)
    k.eq(p, low=(220, -4.0), band=(1800, 3.0), high=(5000, -2.0))
    return p


def pipe_organ():
    p = k.base("Pipe Organ - Toccata", "Church organ: principals 8' 4' 2' in a big room (Bach Toccata in D minor). "
               "WHEEL: pulls the rest of the stops - 16', mixtures and reeds.")
    k.env(p, 1, 0.045, 1.0, 1.0, 0.3)
    soft = organ_frame([(2, 1.0, "principal"), (4, 0.6, "principal"), (8, 0.35, "principal"), (2, 0.3, "flute")])
    full = organ_frame([(1, 0.8, "principal"), (2, 1.0, "principal"), (4, 0.7, "principal"), (8, 0.5, "principal"),
                        (6, 0.35, "principal"), (12, 0.3, "principal"), (16, 0.3, "principal"),
                        (24, 0.18, "principal"), (2, 0.55, "trumpet"), (1, 0.3, "trumpet")])
    k.osc(p, 1, k.table("Organo pleno", [soft * 0.6 / np.max(np.abs(soft)), full / np.max(np.abs(full))]), 0.8,
          transpose=-12)
    p.add_modulation("mod_wheel", "osc_1_wave_frame", 1.0)
    k.noise(p, 0.5, color=0.6)
    k.env(p, 3, 0.0, 0.07, 0.0, 0.05)
    p.add_modulation("env_3", "sample_level", math.sqrt(0.04))
    k.filt(p, 7500, res=0.0, keytrack=0.0, breath_semis=4)
    k.reverb(p, 0.38, 4.0, size=0.85)
    k.eq(p, low=(70, -1.0), band=(2500, 1.5), high=(7000, -1.0))
    return p


def tron_flutes():
    p = k.base("Mellotron Flutes - Strawberry", "Mellotron M400 flute tapes: breathy, wobbly, lo-fi ('Strawberry Fields "
               "Forever'). WHEEL: tape wow and flutter.")
    k.env(p, 1, 0.035, 1.0, 1.0, 0.22)
    amps = {1: 1.0, 2: 0.16, 3: 0.07, 4: 0.025, 5: 0.012, 6: 0.006}
    k.osc(p, 1, k.table("Tron flute", [k.additive(amps)]), 0.8)
    k.noise(p, 0.6, color=0.5)
    p.add_modulation("macro_control_1", "sample_level", math.sqrt(0.01))
    k.filt(p, 3600, res=0.1, keytrack=0.0, breath_semis=4)
    tape_wow(p, [1], 4.0, 40.0)
    k.reverb(p, 0.15, 1.5)
    k.eq(p, low=(80, "cut"), band=(1200, 1.0, 0.3), high=(4000, -3.0))
    return p


def tron_strings():
    p = k.base("Mellotron Strings - White Satin", "Mellotron three-violins tapes: grainy, nasal, haunted ('Nights in White "
               "Satin', 'Kashmir'). WHEEL: tape wow and flutter.")
    k.env(p, 1, 0.07, 1.0, 1.0, 0.3)
    tbl = formant_saw_table("Tron violins", 40, 1.0, [(5.0, 2.5, 1.5), (11.0, 3.0, 0.8)])
    k.osc(p, 1, tbl, 0.7, unison=3, detune=2.3, spread=0.6)
    k.filt(p, 5000, res=0.1, keytrack=0.0, breath_semis=6)
    tape_wow(p, [1], 4.0, 40.0)
    k.reverb(p, 0.18, 1.8)
    k.eq(p, low=(180, "cut"), band=(1800, 3.0), high=(5000, -2.0))
    return p


def solina():
    p = k.base("Solina Strings - Oxygene", "ARP Solina string ensemble: sawtooth through the triple chorus "
               "(Jarre 'Oxygene', 70s disco strings). WHEEL: Small Stone phaser.")
    k.env(p, 1, 0.09, 1.0, 1.0, 0.45)
    k.osc(p, 1, k.saw_table(), 0.5)
    k.osc(p, 2, k.saw_table(), 0.3, transpose=12)
    k.filt(p, 6000, res=0.0, keytrack=0.0, breath_semis=8)
    k.chorus(p, 0.5, hz=0.6, depth=0.6, voices=3, d1_ms=3, d2_ms=12, cutoff=30)
    k.phaser(p, 0.0, hz=0.25, center_hz=1000, depth_semis=30, feedback=0.6)
    p.add_modulation("mod_wheel", "phaser_dry_wet", 0.85)
    k.reverb(p, 0.2, 2.2)
    k.eq(p, low=(140, "cut"), band=(2500, 2.0), high=(7000, -1.0))
    return p


def harpsichord():
    p = k.base("Harpsichord - Golden Brown", "Plucked harpsichord, 8' register ('Golden Brown', baroque). Tongue each note "
               "for the pluck. WHEEL: adds the 4' octave register.")
    k.env(p, 1, 0.001, 1.4, 0.66, 0.07)
    k.env(p, 2, 0.0, 0.9, 0.0, 0.2)
    tbl = string_table("Harpsichord string", 0.13, None, 1.1, 60, 0.05)
    k.osc(p, 1, tbl, 0.7, frame=130, random_phase=0)
    k.osc_gated(p, 2, tbl, 0.35, "mod_wheel", transpose=12, frame=130, random_phase=0)
    for i in (1, 2):
        p.add_modulation("env_2", f"osc_{i}_wave_frame", -130 / 256)
        p.add_modulation("macro_control_1", f"osc_{i}_wave_frame", -50 / 256)
    k.filt(p, 9000, res=0.05, keytrack=0.2, breath_semis=4)
    k.reverb(p, 0.14, 1.3)
    k.eq(p, low=(170, "cut"), band=(3000, 2.0), high=(8000, 1.0))
    return p


def obx_jump():
    p = k.base("OB-Xa Brass - Jump", "Oberheim OB-Xa synth brass: stacked detuned saws, the Van Halen 'Jump' sound. "
               "Breath opens the filter. WHEEL: filter wide open.", style="Lead")
    k.env(p, 1, 0.004, 1.0, 1.0, 0.12)
    k.env(p, 2, 0.006, 0.45, 0.45, 0.2)
    k.osc(p, 1, k.saw_table(), 0.5, unison=4, detune=2.6, spread=0.6)
    k.osc(p, 2, k.saw_table(), 0.3, cents=9)
    k.filt(p, 700, res=0.2, keytrack=0.5, db24=True, breath_semis=30)
    p.add_modulation("env_2", "filter_1_cutoff", 16 / 128)
    p.add_modulation("mod_wheel", "filter_1_cutoff", 24 / 128)
    k.chorus(p, 0.15, hz=0.4, depth=0.4, voices=1, d1_ms=5, d2_ms=11, cutoff=30)
    k.reverb(p, 0.15, 1.6)
    k.eq(p, low=(110, -2.0), band=(1500, 1.5), high=(6000, 1.0))
    return p


PATCHES = [
    ("rhodes-riders-on-the-storm", rhodes_suitcase),
    ("rhodes-phaser-just-the-way", rhodes_phaser),
    ("rhodes-dyno-80s-ballad", rhodes_dyno),
    ("wurlitzer-dreamer", wurlitzer),
    ("dx7-epiano-80s", dx7_epiano),
    ("clavinet-superstition", clavinet),
    ("cp70-electric-grand", cp70),
    ("b3-jazz-jimmy-smith", b3_jazz),
    ("b3-whiter-shade-of-pale", b3_whiter_shade),
    ("b3-rock-smoke-on-the-water", b3_rock),
    ("vox-light-my-fire", vox_continental),
    ("farfisa-wooly-bully", farfisa),
    ("pipe-organ-toccata", pipe_organ),
    ("mellotron-strawberry-flutes", tron_flutes),
    ("mellotron-white-satin-strings", tron_strings),
    ("solina-oxygene-strings", solina),
    ("harpsichord-golden-brown", harpsichord),
    ("obxa-jump-brass", obx_jump),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir")
    ap.add_argument("--start", type=int, default=6, help="number of the first patch")
    ap.add_argument("--audition", action="store_true", help="store breath at 0.85 (renderer use only)")
    ap.add_argument("--breath", type=float, default=0.85)
    ap.add_argument("--wheel", type=float, default=0.0)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    for i, (slug, build) in enumerate(PATCHES):
        if args.only and args.only not in slug:
            continue
        p = build()
        if args.audition:
            p.set("macro_control_1", args.breath)
            p.set("mod_wheel", args.wheel)
        path = os.path.join(args.outdir, f"{args.start + i:02d}-{slug}.vital")
        p.save(path)
        print(f"{path}  ({len(p.modulations)} mods, {os.path.getsize(path) // 1024} KB)")


if __name__ == "__main__":
    main()
