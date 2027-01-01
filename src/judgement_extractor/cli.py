from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from .audio_io import decode_to_mono_wav, separate_vocals
from .postprocess import clean_monophonic_judgements
from .strategies.registry import STRATEGY_NAMES, get_strategy


def export_midi_file(
    judgements: list[dict[str, float | int]],
    midi_path: Path,
) -> None:
    try:
        import pretty_midi
    except ImportError as exc:
        raise RuntimeError(
            "Exporting MIDI requires pretty_midi: pip install pretty_midi"
        ) from exc

    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0, name="Vocals")
    for item in judgements:
        inst.notes.append(
            pretty_midi.Note(
                velocity=100,
                pitch=int(item["n"]),
                start=float(item["s"]),
                end=float(item["e"]),
            )
        )
    pm.instruments.append(inst)
    pm.write(str(midi_path))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="karaose-judgement",
        description="Extract clean Karaose judgements.json pitch bars from vocal audio.",
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to vocal audio file (or full mix when using --separate).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output judgements.json path (default: <input_dir>/judgements.json).",
    )
    parser.add_argument(
        "--engine",
        choices=list(STRATEGY_NAMES),
        default="basic-pitch",
        help="Pitch-to-MIDI engine (default: basic-pitch).",
    )
    parser.add_argument(
        "--separate",
        action="store_true",
        help="Separate dry vocals first using audio-separator (for full mixed songs).",
    )
    parser.add_argument(
        "--separator-model",
        default="model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        help="Model filename for audio-separator when --separate is set.",
    )
    parser.add_argument(
        "--game-model",
        type=Path,
        default=None,
        help="Path to GAME ONNX model folder (config.json, encoder.onnx, segmenter.onnx, estimator.onnx) or .pt/.ckpt.",
    )
    parser.add_argument(
        "--game-repo",
        type=Path,
        default=None,
        help="Optional path to cloned OpenVPI/GAME repo (only needed for PyTorch .pt/.ckpt models, not ONNX folders).",
    )
    parser.add_argument(
        "--game-lang",
        default="universal",
        help="GAME language key from config.json (default: universal; e.g. ja, en, zh).",
    )
    parser.add_argument(
        "--game-steps",
        type=int,
        default=8,
        help="GAME D3PM segmenter sampling steps (default: 8).",
    )
    parser.add_argument(
        "--game-boundary-thresh",
        type=float,
        default=0.2,
        help="GAME note boundary threshold (default: 0.2).",
    )
    parser.add_argument(
        "--game-presence-thresh",
        type=float,
        default=0.5,
        help="GAME note presence / VUV threshold (default: 0.5).",
    )
    parser.add_argument(
        "--game-chunk-sec",
        type=float,
        default=20.0,
        help="GAME ONNX audio chunk size in seconds to limit attention memory (default: 20.0).",
    )
    parser.add_argument(
        "--game-python",
        type=Path,
        default=None,
        help="Optional Python executable from GAME's own venv (only used with --game-repo).",
    )
    parser.add_argument(
        "--game-extra-args",
        default=None,
        help="Optional extra flags passed through to GAME `infer.py extract`.",
    )
    parser.add_argument(
        "--some-repo",
        type=Path,
        default=None,
        help="Path to cloned OpenVPI/SOME repo (required for --engine some).",
    )
    parser.add_argument(
        "--some-ckpt",
        type=Path,
        default=None,
        help="Path to SOME .ckpt file (required for --engine some).",
    )
    parser.add_argument(
        "--min-dur",
        type=float,
        default=0.07,
        help="Minimum note duration in seconds (default: 0.07).",
    )
    parser.add_argument(
        "--merge-gap",
        type=float,
        default=0.045,
        help="Merge adjacent same-pitch notes within this gap in seconds (default: 0.045).",
    )
    parser.add_argument(
        "--absorb-blip",
        type=float,
        default=0.10,
        help="Absorb 1-semitone vibrato blips shorter than this in seconds (default: 0.10).",
    )
    parser.add_argument(
        "--time-offset",
        type=float,
        default=-0.1,
        help="Shift all generated note timestamps in seconds (default: -0.1 to pull notes 0.1s earlier).",
    )
    parser.add_argument(
        "--min-midi",
        type=int,
        default=40,
        help="Lowest allowed MIDI pitch (default: 40 / E2).",
    )
    parser.add_argument(
        "--max-midi",
        type=int,
        default=95,
        help="Highest allowed MIDI pitch (default: 95 / B6).",
    )
    parser.add_argument(
        "--onset-thresh",
        type=float,
        default=0.5,
        help="Basic Pitch onset threshold (default: 0.5).",
    )
    parser.add_argument(
        "--frame-thresh",
        type=float,
        default=0.3,
        help="Basic Pitch frame threshold (default: 0.3).",
    )
    parser.add_argument(
        "--ffmpeg",
        default=None,
        help="Explicit path to ffmpeg executable (auto-detected if omitted).",
    )
    parser.add_argument(
        "--export-midi",
        type=Path,
        default=None,
        help="Optional path to also write a .mid file for inspection in a DAW.",
    )
    return parser


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    input_path: Path = args.input.resolve()
    if not input_path.is_file():
        parser.error(f"Input file not found: {input_path}")

    strategy = get_strategy(args.engine)
    strategy.validate_args(args, parser)

    output_path: Path = (
        args.output.resolve()
        if args.output
        else input_path.parent / "judgements.json"
    )

    with tempfile.TemporaryDirectory(prefix="karaose_judge_") as tmp:
        work_dir = Path(tmp)
        source_audio = input_path

        if args.separate:
            print("PROGRESS:5:Separating vocals...", flush=True)
            print(f"[1/3] Separating vocals using {args.separator_model}...")
            source_audio = separate_vocals(
                input_path,
                work_dir,
                model_name=args.separator_model,
            )

        sample_rate = strategy.sample_rate
        print("PROGRESS:10:Decoding audio...", flush=True)
        print(f"[2/3] Decoding {source_audio.name} to {sample_rate}Hz mono WAV...")
        mono_wav = decode_to_mono_wav(
            source_audio,
            work_dir / "vocal_mono.wav",
            sample_rate=sample_rate,
            ffmpeg_path=args.ffmpeg,
        )

        print(f"PROGRESS:15:Extracting notes with '{strategy.name}'...", flush=True)
        print(f"[3/3] Extracting notes with engine '{strategy.name}'...")
        raw_notes = strategy.extract(mono_wav, work_dir=work_dir, args=args)

    print("PROGRESS:95:Post-processing notes...", flush=True)
    judgements = clean_monophonic_judgements(
        raw_notes,
        min_midi=args.min_midi,
        max_midi=args.max_midi,
        min_dur=args.min_dur,
        merge_gap=args.merge_gap,
        absorb_blip=args.absorb_blip,
        time_offset=args.time_offset,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(judgements, f, ensure_ascii=False, indent=2)
        f.write("\n")

    if args.export_midi:
        export_midi_file(judgements, args.export_midi.resolve())

    print("PROGRESS:100:Done!", flush=True)

    if judgements:
        pitches = [int(x["n"]) for x in judgements]
        print(
            f"Done! Wrote {len(judgements)} notes to {output_path} "
            f"(MIDI {min(pitches)}..{max(pitches)}, "
            f"{judgements[0]['s']}s -> {judgements[-1]['e']}s)"
        )
    else:
        print(f"Warning: No vocal notes detected. Wrote empty array to {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
