"""
Precomputes authentic 4-part SATB (Soprano, Alto, Tenor, Bass) Auld Lang Syne
singing tracks on desktop for Android Chrome -> StackChan BLE/USB playback:
  1. docs/audio/auld_lang_syne_score.json  (Exact SATB MIDI score with multi-note melismas + phoneme/viseme timeline)
  2. docs/audio/auld_human_choir.adpcm     (16 kHz IMA-ADPCM: Human-Voice Cepstral-Vocoder 4-Part SATB Choir)
  3. docs/audio/auld_organ_choir.adpcm     (16 kHz IMA-ADPCM: Cathedral Pipe Organ + 4-Part Human Choir)

Supports true continuous melisma: a single word/syllable can span multiple notes
with smooth legato pitch glides on the sustained vowel and zero re-articulation!
"""

import json
import math
import struct
import subprocess
import wave
from pathlib import Path

import numpy as np

SR = 16000
BPM = 84.0
BEAT_SEC = 60.0 / BPM

PROJ_DIR = Path(r"C:\Users\Reynolds\.gemini\antigravity\scratch\stackchan-webhid-demo")
OUT_DIR = PROJ_DIR / "docs" / "audio"
SCRATCH_DIR = Path(r"C:\Users\Reynolds\.gemini\antigravity\brain\4a694de7-7113-4c98-b175-c65ee0518a3b\scratch\auld_sapi")

# ============================================================================
# Authentic Traditional "Auld Lang Syne" — 4-Part SATB Organ Chorale in F Major
# Pickup (1 beat) + Verse 1 (32 beats) + Chorus (32 beats) = 65 beats total
#
# Each syllable event:
#   (lyric, sapi_speak, line_display, notes_list, phonemes)
# where notes_list = [(dur_beats, [S, A, T, B] MIDI), ...]
# Multiple tuples in notes_list = TRUE CONTINUOUS MELISMA (word held seamlessly across notes!)
# ============================================================================
SCORE_EVENTS = [
    # ==================== VERSE 1 ====================
    # Pickup (Beat 0..1)
    ("Should",  "should",  "Should auld acquaintance",
     [(1.0, [60, 57, 53, 48])],
     [("SH", 0.22), ("UH", 0.62), ("D", 0.16)]),

    # Bar 1 (Beats 1..5): F (I)
    ("auld",    "old",     "Should auld acquaintance",
     [(1.5, [65, 60, 57, 53])],
     [("AO", 0.68), ("L", 0.18), ("D", 0.14)]),
    ("ac-",     "uh",      "Should auld acquaintance",
     [(0.5, [65, 60, 57, 53])],
     [("AH", 1.0)]),
    ("-quain-", "kwain",   "Should auld acquaintance",
     [(1.0, [65, 60, 57, 53])],
     [("K", 0.14), ("W", 0.14), ("EY", 0.56), ("N", 0.16)]),
    ("-tance",  "tense",   "Should auld acquaintance",
     [(1.0, [69, 65, 60, 53])],
     [("T", 0.15), ("AH", 0.55), ("N", 0.14), ("S", 0.16)]),

    # Bar 2 (Beats 5..9): C7 (V7)
    ("be",      "bee",     "be forgot,",
     [(1.5, [67, 64, 58, 48])],
     [("B", 0.14), ("IY", 0.86)]),
    ("for-",    "for",     "be forgot,",
     [(0.5, [65, 62, 58, 48])],
     [("F", 0.22), ("AO", 0.78)]),
    ("-got,",   "got",     "be forgot,",
     [(1.0, [67, 64, 58, 48])],
     [("G", 0.14), ("AA", 0.70), ("T", 0.16)]),
    ("and",     "and",     "And never brought to mind?",
     [(1.0, [69, 64, 58, 48])],
     [("AE", 0.66), ("N", 0.20), ("D", 0.14)]),

    # Bar 3 (Beats 9..13): F -> Dm
    ("ne-",     "ne_short", "And never brought to mind?",
     [(1.5, [65, 60, 57, 53])],
     [("N", 0.18), ("EH", 0.82)]),
    ("-ver",    "ver_er",   "And never brought to mind?",
     [(0.5, [65, 60, 57, 53])],
     [("V", 0.22), ("ER", 0.78)]),
    ("brought", "brought", "And never brought to mind?",
     [(1.0, [69, 65, 60, 50])],
     [("B", 0.12), ("R", 0.16), ("AO", 0.56), ("T", 0.16)]),
    ("to",      "too",     "And never brought to mind?",
     [(1.0, [72, 65, 60, 50])],
     [("T", 0.18), ("UW", 0.82)]),

    # Bar 4 (Beats 13..17): Bb -> C7
    ("mind?",   "mind",    "And never brought to mind?",
     [(3.0, [74, 70, 65, 46])],
     [("M", 0.10), ("AA", 0.54), ("IY", 0.20), ("N", 0.10), ("D", 0.06)]),
    ("Should",  "should",  "Should auld acquaintance",
     [(1.0, [74, 67, 64, 48])],
     [("SH", 0.22), ("UH", 0.62), ("D", 0.16)]),

    # Bar 5 (Beats 17..21): F
    ("auld",    "old",     "Should auld acquaintance",
     [(1.5, [72, 69, 65, 53])],
     [("AO", 0.68), ("L", 0.18), ("D", 0.14)]),
    ("ac-",     "uh",      "Should auld acquaintance",
     [(0.5, [69, 65, 60, 53])],
     [("AH", 1.0)]),
    ("-quain-", "kwain",   "Should auld acquaintance",
     [(1.0, [69, 65, 60, 53])],
     [("K", 0.14), ("W", 0.14), ("EY", 0.56), ("N", 0.16)]),
    ("-tance",  "tense",   "Should auld acquaintance",
     [(1.0, [65, 60, 57, 53])],
     [("T", 0.15), ("AH", 0.55), ("N", 0.14), ("S", 0.16)]),

    # Bar 6 (Beats 21..25): C7
    ("be",      "bee",     "be forgot,",
     [(1.5, [67, 64, 58, 48])],
     [("B", 0.14), ("IY", 0.86)]),
    ("for-",    "for",     "be forgot,",
     [(0.5, [65, 62, 58, 48])],
     [("F", 0.22), ("AO", 0.78)]),
    ("-got,",   "got",     "be forgot,",
     [(1.0, [67, 64, 58, 48])],
     [("G", 0.14), ("AA", 0.70), ("T", 0.16)]),
    ("and",     "and",     "And days of auld lang syne?",
     [(0.5, [69, 64, 58, 48]), (0.5, [67, 64, 58, 48])],  # Authentic Scottish slur A4->G4!
     [("AE", 0.68), ("N", 0.18), ("D", 0.14)]),

    # Bar 7 (Beats 25..29): Dm -> Bb -> C7
    ("days",    "days",    "And days of auld lang syne?",
     [(1.5, [65, 62, 57, 50])],
     [("D", 0.14), ("EY", 0.70), ("S", 0.16)]),
    ("of",      "of",      "And days of auld lang syne?",
     [(0.5, [62, 58, 53, 46])],
     [("AH", 0.72), ("V", 0.28)]),
    ("auld",    "old",     "And days of auld lang syne?",
     [(1.0, [62, 58, 53, 46])],
     [("AO", 0.68), ("L", 0.18), ("D", 0.14)]),
    ("lang",    "lang",    "And days of auld lang syne?",
     [(1.0, [60, 58, 55, 48])],
     [("L", 0.16), ("AE", 0.62), ("N", 0.22)]),

    # Bar 8 (Beats 29..33): F resolution + Chorus pickup
    ("syne?",   "sine",    "And days of auld lang syne?",
     [(3.0, [65, 60, 57, 53])],
     [("S", 0.12), ("AA", 0.54), ("IY", 0.22), ("N", 0.12)]),
    ("For",     "for",     "For auld lang syne, my dear,",
     [(1.0, [74, 70, 65, 46])],
     [("F", 0.20), ("AO", 0.64), ("R", 0.16)]),

    # ==================== CHORUS ====================
    # Bar 9 (Beats 33..37): F — TRUE 2-NOTE MELISMAS on "auld" (C5->A4) & "lang" (A4->F4)!
    ("auld",    "old",     "For auld lang syne, my dear,",
     [(1.5, [72, 69, 65, 53]), (0.5, [69, 65, 60, 53])],
     [("AO", 0.74), ("L", 0.15), ("D", 0.11)]),
    ("lang",    "lang",    "For auld lang syne, my dear,",
     [(1.0, [69, 65, 60, 53]), (1.0, [65, 60, 57, 53])],
     [("L", 0.12), ("AE", 0.70), ("N", 0.18)]),

    # Bar 10 (Beats 37..41): C7 — "syne, my dear, for" ("dear," is 1 single note!)
    ("syne,",   "sine",    "For auld lang syne, my dear,",
     [(1.5, [67, 64, 58, 48])],
     [("S", 0.14), ("AA", 0.48), ("IY", 0.24), ("N", 0.14)]),
    ("my",      "my",      "For auld lang syne, my dear,",
     [(0.5, [65, 62, 58, 48])],
     [("M", 0.18), ("AA", 0.56), ("IY", 0.26)]),
    ("dear,",   "dear",    "For auld lang syne, my dear,",
     [(1.0, [67, 64, 58, 48])],
     [("D", 0.14), ("IY", 0.56), ("ER", 0.30)]),
    ("for",     "for",     "For auld lang syne!",
     [(1.0, [74, 67, 64, 48])],
     [("F", 0.20), ("AO", 0.64), ("R", 0.16)]),

    # Bar 11 (Beats 41..45): F -> Dm — TRUE 2-NOTE MELISMAS on "auld" (C5->A4) & "lang" (A4->C5)!
    ("auld",    "old",     "For auld lang syne!",
     [(1.5, [72, 69, 65, 53]), (0.5, [69, 65, 60, 53])],
     [("AO", 0.74), ("L", 0.15), ("D", 0.11)]),
    ("lang",    "lang",    "For auld lang syne!",
     [(1.0, [69, 65, 60, 50]), (1.0, [72, 65, 60, 50])],
     [("L", 0.12), ("AE", 0.70), ("N", 0.18)]),

    # Bar 12 (Beats 45..49): Bb -> F (soaring high F5 pickup "We'll"!)
    ("syne!",   "sine",    "For auld lang syne!",
     [(3.0, [74, 70, 65, 46])],
     [("S", 0.10), ("AA", 0.56), ("IY", 0.22), ("N", 0.12)]),
    ("We'll",   "wheel",   "We'll take a cup o' kindness",
     [(1.0, [77, 72, 69, 53])],
     [("W", 0.18), ("IY", 0.64), ("L", 0.18)]),

    # Bar 13 (Beats 49..53): F — "take a cup o'"
    ("take",    "take",    "We'll take a cup o' kindness",
     [(1.5, [72, 69, 65, 53])],
     [("T", 0.14), ("EY", 0.70), ("K", 0.16)]),
    ("a",       "uh",      "We'll take a cup o' kindness",
     [(0.5, [69, 65, 60, 53])],
     [("AH", 1.0)]),
    ("cup",     "cup",     "We'll take a cup o' kindness",
     [(1.0, [69, 65, 60, 53])],
     [("K", 0.16), ("AH", 0.68), ("P", 0.16)]),
    ("o'",      "of",      "We'll take a cup o' kindness",
     [(1.0, [65, 60, 57, 53])],
     [("AH", 0.78), ("V", 0.22)]),

    # Bar 14 (Beats 53..57): C7 — "kind-ness yet, for" (slur A4->G4 on "for"!)
    ("kind-",   "kine",    "We'll take a cup o' kindness",
     [(1.5, [67, 64, 58, 48])],
     [("K", 0.14), ("AA", 0.48), ("IY", 0.24), ("N", 0.14)]),
    ("-ness",   "ness",    "We'll take a cup o' kindness",
     [(0.5, [65, 62, 58, 48])],
     [("N", 0.20), ("EH", 0.58), ("S", 0.22)]),
    ("yet,",    "yet",     "We'll take a cup o' kindness",
     [(1.0, [67, 64, 58, 48])],
     [("Y", 0.16), ("EH", 0.68), ("T", 0.16)]),
    ("for",     "for",     "For auld lang syne!",
     [(0.5, [69, 64, 58, 48]), (0.5, [67, 64, 58, 48])],
     [("F", 0.18), ("AO", 0.66), ("R", 0.16)]),

    # Bar 15 (Beats 57..61): Dm -> Bb -> C7 — TRUE 2-NOTE MELISMAS on "auld" (F4->D4) & "lang" (D4->C4)!
    ("auld",    "old",     "For auld lang syne!",
     [(1.5, [65, 62, 57, 50]), (0.5, [62, 58, 53, 46])],
     [("AO", 0.74), ("L", 0.15), ("D", 0.11)]),
    ("lang",    "lang",    "For auld lang syne!",
     [(1.0, [62, 58, 53, 46]), (1.0, [60, 58, 55, 48])],
     [("L", 0.12), ("AE", 0.70), ("N", 0.18)]),

    # Bar 16 (Beats 61..65): Grand Final F Major Resolution!
    ("syne!",   "sine",    "Happy New Year!!",
     [(4.0, [65, 60, 57, 53])],
     [("S", 0.08), ("AA", 0.58), ("IY", 0.22), ("N", 0.12)]),
]

# Sanity check: total beats MUST equal 1 (pickup) + 32 (verse) + 32 (chorus) = 65.0!
_TOTAL_BEATS = sum(sum(nd for nd, _ in ev[3]) for ev in SCORE_EVENTS)
assert abs(_TOTAL_BEATS - 65.0) < 1e-6, f"Expected 65.0 beats, got {_TOTAL_BEATS}"

# Phoneme -> Viseme (mouthOpen 0..1, mouthRound 0..1: 0=wide smile, 0.5=open, 1=tight 'O')
PHONEME_VISEME = {
    "AA": (0.92, 0.45), "AE": (0.82, 0.28), "AH": (0.72, 0.48),
    "AO": (0.86, 0.78), "EH": (0.68, 0.24), "ER": (0.55, 0.58),
    "EY": (0.64, 0.20), "IY": (0.52, 0.08), "UH": (0.58, 0.75),
    "UW": (0.56, 0.94),
    "M":  (0.05, 0.50), "B":  (0.06, 0.50), "P":  (0.05, 0.50),
    "F":  (0.18, 0.35), "V":  (0.20, 0.35),
    "S":  (0.22, 0.20), "SH": (0.28, 0.72),
    "T":  (0.24, 0.35), "D":  (0.26, 0.35), "K":  (0.32, 0.45), "G": (0.32, 0.45),
    "N":  (0.25, 0.40), "L":  (0.36, 0.42), "R":  (0.38, 0.65), "W": (0.36, 0.88), "Y": (0.34, 0.15),
}


def midi_to_hz(m):
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


# Explicit Microsoft UPS phoneme overrides so SAPI never misreads partial syllables
SAPI_UPS_OVERRIDES = {
    "ne_short": "N S1 EH",  # short 'e' as in "never" / "ever" (not "nay"!)
    "ver_er":   "V ER",     # "-ver" as in "never"
}


def render_sapi_syllables():
    """Render every unique spoken syllable via Windows SAPI (Zira Female + David Male) at 16 kHz mono."""
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    words = sorted(set(ev[1] for ev in SCORE_EVENTS))

    ps_lines = [
        "Add-Type -AssemblyName System.Speech",
        "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)",
    ]
    for voice_key, voice_match in [("f", "Zira"), ("m", "David")]:
        ps_lines.append("$s = New-Object System.Speech.Synthesis.SpeechSynthesizer")
        ps_lines.append(f"$v = ($s.GetInstalledVoices() | Where-Object {{ $_.VoiceInfo.Name -like '*{voice_match}*' }} | Select-Object -First 1).VoiceInfo.Name")
        ps_lines.append("if ($v) { $s.SelectVoice($v) }")
        ps_lines.append("$s.Rate = -2")
        for w in words:
            wav_path = SCRATCH_DIR / f"{voice_key}_{w}.wav"
            if not wav_path.exists():
                ps_lines.append(f"$s.SetOutputToWaveFile('{wav_path}', $fmt)")
                if w in SAPI_UPS_OVERRIDES:
                    ups = SAPI_UPS_OVERRIDES[w]
                    ssml = f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en-US"><phoneme alphabet="x-microsoft-ups" ph="{ups}">{w}</phoneme></speak>'
                    ps_lines.append(f"$s.SpeakSsml('{ssml}')")
                else:
                    ps_lines.append(f"$s.Speak('{w}')")
        ps_lines.append("$s.SetOutputToNull()")
        ps_lines.append("$s.Dispose()")

    ps_script = SCRATCH_DIR / "gen_sapi.ps1"
    ps_script.write_text("\n".join(ps_lines), encoding="utf-8")
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_script)], check=True)

    bank = {}
    for voice_key in ("f", "m"):
        for w in words:
            wav_path = SCRATCH_DIR / f"{voice_key}_{w}.wav"
            with wave.open(str(wav_path), "rb") as wf:
                raw = wf.readframes(wf.getnframes())
            x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            win = 160
            if len(x) > win * 2:
                env = np.convolve(np.abs(x), np.ones(win) / win, mode="same")
                pk = np.max(env) + 1e-6
                idx = np.where(env > pk * 0.04)[0]
                if len(idx) > 100:
                    x = x[max(0, idx[0] - 80):min(len(x), idx[-1] + 120)]
            x = x / (np.max(np.abs(x)) + 1e-6)
            bank[(voice_key, w)] = x
    print(f"Loaded {len(bank)} SAPI human syllables.")
    return bank


def extract_envelope_and_voicing(x, n_fft=512, hop=128, cep_order=26):
    pad = n_fft // 2
    xp = np.pad(x, (pad, pad))
    n_frames = max(1, 1 + (len(xp) - n_fft) // hop)
    win = np.hanning(n_fft).astype(np.float32)
    frames = np.lib.stride_tricks.as_strided(
        xp, shape=(n_frames, n_fft), strides=(xp.strides[0] * hop, xp.strides[0])
    ) * win

    spec = np.fft.rfft(frames, n=n_fft)
    mag = np.abs(spec) + 1e-6
    log_mag = np.log(mag)

    cep = np.fft.irfft(log_mag, n=n_fft)
    lifter = np.zeros(n_fft, dtype=np.float32)
    lifter[0] = 1.0
    lifter[1:cep_order] = 1.0
    lifter[n_fft - cep_order + 1:] = 1.0
    taper = 6
    for k in range(taper):
        w = 0.5 * (1.0 + math.cos(math.pi * (k + 1) / (taper + 1)))
        lifter[cep_order - taper + k] = w
        lifter[n_fft - (cep_order - taper + k)] = w
    env = np.exp(np.fft.rfft(cep * lifter, n=n_fft).real).astype(np.float32)

    freqs = np.fft.rfftfreq(n_fft, 1.0 / SR)
    lo_e = np.sum(mag[:, freqs < 1600] ** 2, axis=1) + 1e-9
    hi_e = np.sum(mag[:, freqs > 2600] ** 2, axis=1)
    ratio = hi_e / (lo_e + hi_e)
    unvoiced = np.clip((ratio - 0.28) / 0.35, 0.0, 1.0).astype(np.float32)
    voiced_e = lo_e * (1.0 - 0.7 * unvoiced)
    return env, unvoiced, voiced_e


def stretch_frames_vowel_preserving(env, unvoiced, voiced_e, target_frames):
    """Stretch ONLY the voiced vowel core so consonants stay crisp even across 3-beat melismas!"""
    src_n = len(voiced_e)
    if src_n <= 2:
        idx = np.linspace(0, src_n - 1, target_frames)
    else:
        ve = voiced_e / (np.max(voiced_e) + 1e-9)
        stretch_w = 0.10 + 0.90 * (ve ** 0.80)
        onset = max(1, int(src_n * 0.16))
        coda = max(1, int(src_n * 0.16))
        stretch_w[:onset] *= 0.20
        stretch_w[-coda:] *= 0.22

        cdf = np.cumsum(stretch_w)
        cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0] + 1e-9)
        target_q = np.linspace(0.0, 1.0, target_frames)
        idx = np.interp(target_q, cdf, np.arange(src_n))

    i0 = np.floor(idx).astype(np.int32)
    i1 = np.minimum(src_n - 1, i0 + 1)
    frac = (idx - i0).astype(np.float32)
    env_out = env[i0] * (1.0 - frac[:, None]) + env[i1] * frac[:, None]
    uv_out = unvoiced[i0] * (1.0 - frac) + unvoiced[i1] * frac
    return env_out, uv_out


def synthesize_vocoder_voice(bank, voice_idx, voice_key, vibrato_hz, vibrato_cents, formant_scale, rng):
    """Synthesize 1 complete SATB voice with TRUE CONTINUOUS MELISMAS across multi-note syllables."""
    total_beats = _TOTAL_BEATS + 2.0
    total_samples = int(math.ceil(total_beats * BEAT_SEC * SR))
    out = np.zeros(total_samples, dtype=np.float32)

    n_fft = 512
    hop = 128
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / SR)

    cur_beat = 0.0
    phase = 0.0
    prev_hz = midi_to_hz(SCORE_EVENTS[0][3][0][1][voice_idx])

    for ev_i, (lyric, sapi_w, _line, notes_list, _phs) in enumerate(SCORE_EVENTS):
        total_dur_beats = sum(nd for nd, _ in notes_list)
        n_samp = int(round(total_dur_beats * BEAT_SEC * SR))
        start_samp = int(round(cur_beat * BEAT_SEC * SR))

        # 1. Extract ONE single syllable envelope stretched across ALL notes of this melisma!
        raw_x = bank[(voice_key, sapi_w)]
        env, unvoiced, voiced_e = extract_envelope_and_voicing(raw_x, n_fft=n_fft, hop=hop)
        n_frames = max(2, int(math.ceil(n_samp / hop)) + 1)
        env_t, uv_t = stretch_frames_vowel_preserving(env, unvoiced, voiced_e, n_frames)

        if abs(formant_scale - 1.0) > 1e-3:
            warped_bins = np.clip(np.arange(len(freqs)) / formant_scale, 0, len(freqs) - 1)
            b0 = np.floor(warped_bins).astype(np.int32)
            b1 = np.minimum(len(freqs) - 1, b0 + 1)
            bf = (warped_bins - b0).astype(np.float32)
            env_t = env_t[:, b0] * (1.0 - bf[None, :]) + env_t[:, b1] * bf[None, :]

        # 2. Build continuous piecewise pitch contour f0(t) gliding smoothly across every note in notes_list!
        f0 = np.zeros(n_samp, dtype=np.float32)
        seg_start = 0
        seg_prev_hz = prev_hz
        for seg_idx, (seg_dur_b, satb) in enumerate(notes_list):
            seg_hz = midi_to_hz(satb[voice_idx])
            if seg_idx == len(notes_list) - 1:
                seg_end = n_samp
            else:
                seg_end = min(n_samp, seg_start + int(round(seg_dur_b * BEAT_SEC * SR)))
            seg_n = max(1, seg_end - seg_start)
            t_seg = np.arange(seg_n, dtype=np.float32) / SR
            # Smooth 24 ms legato portamento glide between melisma notes (zero click, continuous word!)
            glide_tau = 0.024 if seg_idx > 0 else 0.020
            f0[seg_start:seg_end] = seg_hz + (seg_prev_hz - seg_hz) * np.exp(-t_seg / glide_tau)
            seg_prev_hz = seg_hz
            seg_start = seg_end
        prev_hz = seg_prev_hz

        # Gentle choir vibrato on sustained syllables
        t_all = np.arange(n_samp, dtype=np.float32) / SR
        vib_env = np.clip((t_all - 0.16) / 0.25, 0.0, 1.0)
        vib = 2.0 ** ((vibrato_cents * vib_env * np.sin(2.0 * math.pi * vibrato_hz * t_all + ev_i * 1.1)) / 1200.0)
        f0 = f0 * vib

        # Continuous phase integration across the entire melisma!
        dphi = 2.0 * math.pi * f0 / SR
        phi = phase + np.cumsum(dphi)
        phase = float(phi[-1] % (2.0 * math.pi))

        # Bandlimited Rosenberg-style glottal excitation
        exc_voiced = np.zeros(n_samp, dtype=np.float32)
        max_h = min(48, int((SR * 0.45) / max(60.0, float(np.min(f0)))))
        for k in range(1, max_h + 1):
            nyq_mask = np.clip((SR * 0.46 - k * f0) / 800.0, 0.0, 1.0)
            exc_voiced += (1.0 / (k ** 0.78)) * nyq_mask * np.sin(k * phi)
        exc_voiced /= (np.std(exc_voiced) + 1e-6)
        exc_noise = rng.standard_normal(n_samp).astype(np.float32)

        # 3. Overlap-add vocal-tract vocoding
        seg = np.zeros(n_samp + n_fft, dtype=np.float32)
        norm = np.zeros(n_samp + n_fft, dtype=np.float32)
        for fi in range(n_frames):
            pos = fi * hop
            if pos >= n_samp:
                break
            chunk_v = np.zeros(n_fft, dtype=np.float32)
            chunk_n = np.zeros(n_fft, dtype=np.float32)
            avail = min(n_fft, n_samp - pos)
            chunk_v[:avail] = exc_voiced[pos:pos + avail]
            chunk_n[:avail] = exc_noise[pos:pos + avail]

            uv = float(uv_t[fi])
            mix_exc = chunk_v * (1.0 - 0.85 * uv) + chunk_n * (0.04 + 0.96 * uv)
            spec_out = np.fft.rfft(mix_exc * win, n=n_fft) * env_t[fi]
            frame_y = np.fft.irfft(spec_out, n=n_fft).real.astype(np.float32) * win
            seg[pos:pos + n_fft] += frame_y
            norm[pos:pos + n_fft] += win * win

        seg = seg[:n_samp] / (norm[:n_samp] + 1e-5)

        att = min(int(0.018 * SR), n_samp // 4)
        rel = min(int(0.042 * SR), n_samp // 3)
        amp_env = np.ones(n_samp, dtype=np.float32)
        if att > 1:
            amp_env[:att] = np.linspace(0.0, 1.0, att)
        if rel > 1:
            amp_env[-rel:] = np.linspace(1.0, 0.0, rel)
        rms = float(np.sqrt(np.mean(seg * seg)) + 1e-6)
        seg = (seg / rms) * 0.22 * amp_env

        end_samp = min(total_samples, start_samp + n_samp)
        out[start_samp:end_samp] += seg[:end_samp - start_samp]
        cur_beat += total_dur_beats

    return out


def synthesize_cathedral_organ(total_samples):
    """Synthesize warm 4-part SATB Cathedral Pipe Organ stepping through every chord/melisma sub-note."""
    out = np.zeros(total_samples, dtype=np.float32)
    stops_upper = [(1, 0.55), (2, 0.38), (3, 0.16), (4, 0.18), (6, 0.06)]
    stops_bass  = [(0.5, 0.42), (1, 0.62), (2, 0.30), (3, 0.14), (4, 0.10)]
    gains = [0.24, 0.17, 0.17, 0.24]

    cur_beat = 0.0
    for _lyr, _sw, _ln, notes_list, _phs in SCORE_EVENTS:
        for dur_beats, satb in notes_list:
            n_samp = int(round(dur_beats * BEAT_SEC * SR))
            start_samp = int(round(cur_beat * BEAT_SEC * SR))
            t = np.arange(n_samp, dtype=np.float32) / SR

            att = min(int(0.024 * SR), n_samp // 4)
            rel = min(int(0.055 * SR), n_samp // 3)
            env = np.ones(n_samp, dtype=np.float32)
            if att > 1:
                env[:att] = np.linspace(0.0, 1.0, att)
            if rel > 1:
                env[-rel:] = np.linspace(1.0, 0.0, rel)

            chord = np.zeros(n_samp, dtype=np.float32)
            for vi, m in enumerate(satb):
                hz = midi_to_hz(m)
                stops = stops_bass if vi == 3 else stops_upper
                voice = np.zeros(n_samp, dtype=np.float32)
                for mult, amp in stops:
                    f = hz * mult
                    if f < SR * 0.45:
                        voice += amp * np.sin(2.0 * math.pi * f * t + vi * 0.7)
                chord += voice * gains[vi]

            chord *= env * 0.42
            end_samp = min(total_samples, start_samp + n_samp)
            out[start_samp:end_samp] += chord[:end_samp - start_samp]
            cur_beat += dur_beats

    return out


def apply_cathedral_reverb(x, wet=0.22):
    y = np.zeros_like(x)
    for d, g in [(479, 0.62), (563, 0.58), (641, 0.54), (733, 0.50)]:
        buf = np.zeros_like(x)
        for i in range(d, len(x), d):
            end = min(len(x), i + d)
            n = end - i
            buf[i:end] = x[i:end] + g * buf[i - d:i - d + n]
        y += buf * 0.25

    alpha = 0.55
    lp = np.zeros_like(y)
    acc = 0.0
    for i in range(len(y)):
        acc = alpha * y[i] + (1.0 - alpha) * acc
        lp[i] = acc
    return (1.0 - wet) * x + wet * lp


def encode_ima_adpcm_stream(x_float, out_path):
    idx_tab = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8]
    step_tab = [
        7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
        50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307,
        337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
        2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
        15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767
    ]

    pk = float(np.max(np.abs(x_float)) + 1e-6)
    x_norm = np.tanh((x_float / pk) * 1.15) * 0.90
    pcm = np.clip(np.round(x_norm * 32767.0), -32768, 32767).astype(np.int16)

    frame_samples = 401
    payload_bytes = 200
    n_frames = (len(pcm) + frame_samples - 1) // frame_samples
    pcm_pad = np.pad(pcm, (0, n_frames * frame_samples - len(pcm)))

    out_bytes = bytearray()
    out_bytes.extend(struct.pack("<4sHHHH", b"SCAD", SR, frame_samples, 7 + payload_bytes, n_frames))

    step_idx = 0
    for seq in range(n_frames):
        seg = pcm_pad[seq * frame_samples:(seq + 1) * frame_samples]
        pred = int(seg[0])
        idx = step_idx
        out_bytes.extend(struct.pack("<BBHhB", 0x4D, 0x55, seq & 0xFFFF, pred, idx))

        for i in range(1, frame_samples, 2):
            nibbles = []
            for j in (i, i + 1):
                sample = int(seg[j])
                step = step_tab[idx]
                diff = sample - pred
                code = 0
                if diff < 0:
                    code = 8
                    diff = -diff
                vpdiff = step >> 3
                if diff >= step:
                    code |= 4; diff -= step; vpdiff += step
                step >>= 1
                if diff >= step:
                    code |= 2; diff -= step; vpdiff += step
                step >>= 1
                if diff >= step:
                    code |= 1; vpdiff += step
                pred = pred - vpdiff if (code & 8) else pred + vpdiff
                pred = max(-32768, min(32767, pred))
                idx = max(0, min(88, idx + idx_tab[code]))
                nibbles.append(code)
            out_bytes.append(nibbles[0] | (nibbles[1] << 4))
        step_idx = idx

    out_path.write_bytes(bytes(out_bytes))
    print(f"Wrote {out_path.name}: {len(out_bytes)/1024:.1f} KB ({n_frames} frames, {n_frames*frame_samples/SR:.2f}s @ {SR} Hz)")


def write_score_json():
    events = []
    cur_beat = 0.0
    for lyric, _sw, line, notes_list, phs in SCORE_EVENTS:
        total_dur = sum(nd for nd, _ in notes_list)
        ph_list = []
        p_off = 0.0
        for code, w in phs:
            mo, mr = PHONEME_VISEME.get(code, (0.5, 0.5))
            ph_list.append({
                "p": code,
                "t": round(p_off, 3),
                "w": round(w, 3),
                "mo": mo,
                "mr": mr,
            })
            p_off += w
        seg_list = []
        seg_off = 0.0
        for nd, satb in notes_list:
            seg_list.append({
                "t": round(seg_off, 3),
                "d": round(nd, 3),
                "satb": satb,
            })
            seg_off += nd

        events.append({
            "b": round(cur_beat, 3),
            "d": round(total_dur, 3),
            "lyr": lyric,
            "line": line,
            "satb": notes_list[0][1],  # Initial chord (backward compat)
            "notes": seg_list,         # Full continuous melisma note segments!
            "ph": ph_list,
        })
        cur_beat += total_dur

    doc = {
        "title": "Auld Lang Syne (SATB Organ Chorale, F Major)",
        "bpm": BPM,
        "sr": SR,
        "totalBeats": round(cur_beat, 3),
        "events": events,
    }
    p = OUT_DIR / "auld_lang_syne_score.json"
    p.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {p.name}: {p.stat().st_size/1024:.1f} KB ({len(events)} syllables, {cur_beat:.1f} beats = {cur_beat*BEAT_SEC:.1f}s)")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_score_json()
    bank = render_sapi_syllables()
    rng = np.random.default_rng(2026)

    print("Synthesizing 4-part SATB Human-Vocoder Choir with true continuous melismas...")
    s_trk = synthesize_vocoder_voice(bank, 0, "f", vibrato_hz=5.6, vibrato_cents=15.0, formant_scale=1.06, rng=rng)
    a_trk = synthesize_vocoder_voice(bank, 1, "f", vibrato_hz=5.2, vibrato_cents=12.0, formant_scale=0.95, rng=rng)
    t_trk = synthesize_vocoder_voice(bank, 2, "m", vibrato_hz=5.4, vibrato_cents=13.0, formant_scale=1.04, rng=rng)
    b_trk = synthesize_vocoder_voice(bank, 3, "m", vibrato_hz=4.9, vibrato_cents=10.0, formant_scale=0.90, rng=rng)

    choir_dry = s_trk * 0.44 + a_trk * 0.24 + t_trk * 0.24 + b_trk * 0.28
    choir_wet = apply_cathedral_reverb(choir_dry, wet=0.22)

    print("Synthesizing Cathedral Pipe Organ accompaniment...")
    organ_dry = synthesize_cathedral_organ(len(choir_dry))
    organ_wet = apply_cathedral_reverb(organ_dry, wet=0.28)

    organ_plus_choir = choir_wet * 0.72 + organ_wet * 0.46

    encode_ima_adpcm_stream(choir_wet, OUT_DIR / "auld_human_choir.adpcm")
    encode_ima_adpcm_stream(organ_plus_choir, OUT_DIR / "auld_organ_choir.adpcm")

    for name, sig in [("human_choir.wav", choir_wet), ("organ_choir.wav", organ_plus_choir)]:
        pk = float(np.max(np.abs(sig)) + 1e-6)
        pcm = np.clip(np.round(np.tanh((sig / pk) * 1.15) * 0.90 * 32767.0), -32768, 32767).astype(np.int16)
        with wave.open(str(SCRATCH_DIR / name), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
            wf.writeframes(pcm.tobytes())
    print("Done! Melisma SATB tracks regenerated cleanly.")


if __name__ == "__main__":
    main()
