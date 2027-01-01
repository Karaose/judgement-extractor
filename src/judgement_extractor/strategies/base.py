# Base class for judgement extraction strategies

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from pathlib import Path

from ..postprocess import RawNote

def parse_midi_file(midi_path: Path) -> list[RawNote]:
    try:
        import pretty_midi
    except ImportError as exc:
        raise RuntimeError(
            "Parsing MIDI output requires pretty_midi:\n"
            "  pip install pretty_midi"
        ) from exc

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    raw_notes: list[RawNote] = []
    for inst in midi.instruments:
        if inst.is_drum:
            continue
        for note in inst.notes:
            raw_notes.append(
                RawNote(
                    pitch=int(note.pitch),
                    start=float(note.start),
                    end=float(note.end),
                    confidence=float(note.velocity) / 127.0,
                )
            )
    return raw_notes

class JudgementStrategy(ABC):
    name: str
    sample_rate: int = 22050

    def validate_args(
        self,
        args: argparse.Namespace,
        parser: argparse.ArgumentParser,
    ) -> None:
        pass

    @abstractmethod
    def extract(
        self,
        wav_path: Path,
        *,
        work_dir: Path,
        args: argparse.Namespace,
    ) -> list[RawNote]:
        pass
