# Strategy: YIN algorithm for fundamental frequency detection

# Note from me: The oldest and most simple algorithm for pitch detection. Worked just as well for many years.
# Though surpassed by BasicPitch (Spotify), it's still a good baseline.

from __future__ import annotations

import argparse
import math
import struct
import wave
from pathlib import Path

from ..postprocess import RawNote
from .base import JudgementStrategy

def _yin_frame(
    buf: list[float],
    sr: int,
    tau_min: int,
    tau_max: int,
    thresh: float = 0.18,
) -> float | None:
    w = len(buf) // 2
    d = [0.0] * (tau_max + 1)
    for tau in range(1, tau_max + 1):
        s = 0.0
        for j in range(w):
            diff = buf[j] - buf[j + tau]
            s += diff * diff
        d[tau] = s

    cmndf = [1.0] * (tau_max + 1)
    running = 0.0
    for tau in range(1, tau_max + 1):
        running += d[tau]
        cmndf[tau] = d[tau] * tau / running if running > 1e-12 else 1.0

    tau_est = -1
    for tau in range(tau_min, tau_max):
        if cmndf[tau] < thresh:
            while tau + 1 < tau_max and cmndf[tau + 1] < cmndf[tau]:
                tau += 1
            tau_est = tau
            break

    if tau_est == -1:
        best_val = 1.0
        for tau in range(tau_min, tau_max):
            if cmndf[tau] < best_val:
                best_val = cmndf[tau]
                tau_est = tau
        if best_val > 0.35:
            return None

    if 1 <= tau_est < tau_max:
        y0, y1, y2 = cmndf[tau_est - 1], cmndf[tau_est], cmndf[tau_est + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            shift = 0.5 * (y0 - y2) / denom
            if abs(shift) < 1.0:
                tau_est = tau_est + shift

    return sr / tau_est


def extract_yin(
    wav_path: Path,
    *,
    min_freq: float = 140.0,
    max_freq: float = 1200.0,
    silence_ratio: float = 0.045,
) -> list[RawNote]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
        samples = [x / 32768.0 for x in struct.unpack(f"<{nframes}h", raw)]

    tau_min = max(2, int(sr / max_freq))
    tau_max = int(sr / min_freq)
    win = max(int(sr * 0.02), tau_max * 2 + 2)
    hop = int(sr * 0.01)  # 10ms hop

    n_frames = max(0, (len(samples) - win) // hop)
    rms_list: list[float] = []
    for i in range(n_frames):
        off = i * hop
        seg = samples[off : off + win]
        rms_list.append(math.sqrt(sum(x * x for x in seg) / win))

    peak_rms = max(rms_list) if rms_list else 1.0
    sil_thresh = peak_rms * silence_ratio

    raw_midi: list[int | None] = []
    for i in range(n_frames):
        if rms_list[i] < sil_thresh:
            raw_midi.append(None)
            continue
        off = i * hop
        f0 = _yin_frame(samples[off : off + win], sr, tau_min, tau_max)
        if f0 is None or f0 < min_freq or f0 > max_freq:
            raw_midi.append(None)
        else:
            raw_midi.append(int(round(69.0 + 12.0 * math.log2(f0 / 440.0))))

    # 50ms median filter
    smooth = list(raw_midi)
    for i in range(2, n_frames - 2):
        window = [raw_midi[k] for k in range(i - 2, i + 3) if raw_midi[k] is not None]
        if len(window) >= 3:
            window.sort()
            smooth[i] = window[len(window) // 2]
        else:
            smooth[i] = None

    # Fill 1-2 frame dips inside the same note
    for i in range(1, n_frames - 2):
        if smooth[i] is None:
            if smooth[i - 1] is not None and smooth[i + 1] == smooth[i - 1]:
                smooth[i] = smooth[i - 1]
            elif (
                i + 2 < n_frames
                and smooth[i + 1] is None
                and smooth[i - 1] is not None
                and smooth[i + 2] == smooth[i - 1]
            ):
                smooth[i] = smooth[i - 1]
                smooth[i + 1] = smooth[i - 1]

    dt = hop / sr
    notes: list[RawNote] = []
    i = 0
    while i < n_frames:
        if smooth[i] is None:
            i += 1
            continue
        pitch = smooth[i]
        assert pitch is not None
        start_i = i
        while i < n_frames and smooth[i] == pitch:
            i += 1
        notes.append(RawNote(pitch=pitch, start=start_i * dt, end=i * dt))

    return notes

class YinStrategy(JudgementStrategy):
    name = "yin"
    sample_rate = 8000

    def extract(
        self,
        wav_path: Path,
        *,
        work_dir: Path,
        args: argparse.Namespace,
    ) -> list[RawNote]:
        return extract_yin(wav_path)
