# Strategy: Basic Pitch (Spotify's ONNX/TensorFlow pitch extraction)
# Github: https://github.com/spotify/basic-pitch

from __future__ import annotations

import argparse
from pathlib import Path

from ..postprocess import RawNote
from .base import JudgementStrategy

def extract_basic_pitch(
    wav_path: Path,
    *,
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.3,
    min_note_len_ms: float = 70.0,
    min_freq: float = 80.0,
    max_freq: float = 1400.0,
) -> list[RawNote]:
    try:
        from basic_pitch.inference import predict
    except ImportError as exc:
        raise RuntimeError(
            "basic-pitch is not installed. Run:\n"
            "  pip install -r requirements.txt\n"
            "Or run with --engine yin for zero-dependency extraction."
        ) from exc

    _model_output, _midi_data, note_events = predict(
        str(wav_path),
        onset_threshold=onset_threshold,
        frame_threshold=frame_threshold,
        minimum_note_length=min_note_len_ms,
        minimum_frequency=min_freq,
        maximum_frequency=max_freq,
        melodia_trick=True,
    )

    raw_notes: list[RawNote] = []
    for event in note_events:
        start_time = float(event[0])
        end_time = float(event[1])
        pitch_midi = int(round(float(event[2])))
        amplitude = float(event[3]) if len(event) > 3 else 1.0
        raw_notes.append(
            RawNote(
                pitch=pitch_midi,
                start=start_time,
                end=end_time,
                confidence=amplitude,
            )
        )
    return raw_notes


class BasicPitchStrategy(JudgementStrategy):
    name = "basic-pitch"
    sample_rate = 22050

    def extract(
        self,
        wav_path: Path,
        *,
        work_dir: Path,
        args: argparse.Namespace,
    ) -> list[RawNote]:
        return extract_basic_pitch(
            wav_path,
            onset_threshold=args.onset_thresh,
            frame_threshold=args.frame_thresh,
            min_note_len_ms=args.min_dur * 1000.0,
        )
