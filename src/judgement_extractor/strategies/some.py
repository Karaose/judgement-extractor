# Strategy: OpenVPI/SOME (ONNX pitch extraction)
# Github: https://github.com/openvpi/SOME

# Note from me: This strategy is outmatched by GAME. Use this if the mentioned doesn't work as good as this

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from ..postprocess import RawNote
from .base import JudgementStrategy, parse_midi_file

def extract_some(
    wav_path: Path,
    *,
    some_repo: Path,
    some_ckpt: Path,
    work_dir: Path,
) -> list[RawNote]:
    infer_script = some_repo / "infer.py"
    if not infer_script.is_file():
        raise FileNotFoundError(
            f"SOME infer.py not found in {some_repo}. "
            "Clone https://github.com/openvpi/SOME and pass --some-repo."
        )
    if not some_ckpt.is_file():
        raise FileNotFoundError(f"SOME checkpoint not found: {some_ckpt}")

    out_mid = work_dir / "some_output.mid"
    cmd = [
        sys.executable,
        str(infer_script),
        "--model",
        str(some_ckpt),
        "--wav",
        str(wav_path),
        "--out",
        str(out_mid),
    ]
    result = subprocess.run(
        cmd,
        cwd=str(some_repo),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 or not out_mid.is_file():
        raise RuntimeError(
            f"SOME inference failed:\n{result.stderr.strip() or result.stdout.strip()}"
        )

    return parse_midi_file(out_mid)

class SomeStrategy(JudgementStrategy):
    name = "some"
    sample_rate = 44100

    def validate_args(
        self,
        args: argparse.Namespace,
        parser: argparse.ArgumentParser,
    ) -> None:
        if not args.some_repo or not args.some_ckpt:
            parser.error(
                "--engine some requires both --some-repo and --some-ckpt."
            )

    def extract(
        self,
        wav_path: Path,
        *,
        work_dir: Path,
        args: argparse.Namespace,
    ) -> list[RawNote]:
        return extract_some(
            wav_path,
            some_repo=args.some_repo.resolve(),
            some_ckpt=args.some_ckpt.resolve(),
            work_dir=work_dir,
        )
