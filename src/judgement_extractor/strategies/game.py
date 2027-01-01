# Strategy: OpenVPI/GAME (ONNX pitch extraction)
# Github: https://github.com/chenzhuo1011/openvpi

from __future__ import annotations

import argparse
import csv
import json
import shlex
import subprocess
import sys
import wave
from pathlib import Path

from ..postprocess import RawNote
from .base import JudgementStrategy, parse_midi_file

def _parse_game_csv(csv_path: Path) -> list[RawNote]:
    raw_notes: list[RawNote] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return raw_notes

        fields = {name.strip().lower(): name for name in reader.fieldnames}
        start_col = next(
            (fields[k] for k in ("start", "onset", "start_time", "s") if k in fields),
            None,
        )
        end_col = next(
            (fields[k] for k in ("end", "offset", "end_time", "e") if k in fields),
            None,
        )
        dur_col = next(
            (fields[k] for k in ("duration", "dur") if k in fields),
            None,
        )
        pitch_col = next(
            (fields[k] for k in ("pitch", "midi", "note", "n") if k in fields),
            None,
        )

        if not start_col or not pitch_col or (not end_col and not dur_col):
            return raw_notes

        for row in reader:
            try:
                s = float(row[start_col])
                e = float(row[end_col]) if end_col else s + float(row[dur_col])  # type: ignore[index]
                p = int(round(float(row[pitch_col])))
            except (TypeError, ValueError):
                continue
            if e > s:
                raw_notes.append(RawNote(pitch=p, start=s, end=e))

    return raw_notes

def _read_mono_wav_float32(wav_path: Path):
    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return sr, samples

def _extract_game_onnx_chunk(
    audio,
    *,
    sr: int,
    enc_sess,
    seg_sess,
    est_sess,
    bd2dur_sess,
    timestep: float,
    lang_id: int,
    d3pm_steps: int,
    boundary_threshold: float,
    presence_threshold: float,
) -> list[RawNote]:
    import numpy as np

    duration_sec = float(len(audio)) / float(sr)
    if duration_sec <= 0.0:
        return []

    # 1. Encoder: waveform [1, L] + duration [1] -> x_seg, x_est, maskT
    enc_inputs = {}
    for inp in enc_sess.get_inputs():
        name = inp.name
        lname = name.lower()
        if "wave" in lname or "audio" in lname or "x" == lname:
            enc_inputs[name] = audio[np.newaxis, :].astype(np.float32)
        elif "dur" in lname:
            enc_inputs[name] = np.array([duration_sec], dtype=np.float32)
    enc_out_names = [o.name for o in enc_sess.get_outputs()]
    enc_outs = dict(zip(enc_out_names, enc_sess.run(enc_out_names, enc_inputs)))

    x_seg = enc_outs.get("x_seg")
    x_est = enc_outs.get("x_est")
    mask_t = enc_outs.get("maskT")
    if x_seg is None or x_est is None:
        # Positional fallback
        vals = list(enc_outs.values())
        x_seg = vals[0]
        x_est = vals[1] if len(vals) > 1 else vals[0]
        mask_t = vals[2] if len(vals) > 2 else np.ones(x_seg.shape[:2], dtype=bool)
    if mask_t is None:
        mask_t = np.ones(x_seg.shape[:2], dtype=bool)

    t_frames = int(x_seg.shape[1])

    # 2. Segmenter: predict note boundaries [1, T]
    seg_in_meta = {inp.name: inp for inp in seg_sess.get_inputs()}
    known_bd = np.zeros((1, t_frames), dtype=bool)
    prev_bd = np.zeros((1, t_frames), dtype=bool)
    boundaries = None

    # Support both single-pass and D3PM multi-step segmenter ONNX graphs
    has_step_input = any(
        "step" in n.lower() or "t" == n.lower() or "prev" in n.lower()
        for n in seg_in_meta
    )
    steps = max(1, int(d3pm_steps)) if has_step_input else 1

    for step_idx in range(steps):
        seg_inputs = {}
        for name, meta in seg_in_meta.items():
            lname = name.lower()
            if "x_seg" in lname or lname == "x":
                seg_inputs[name] = x_seg
            elif "mask" in lname:
                seg_inputs[name] = mask_t
            elif "known" in lname:
                seg_inputs[name] = known_bd
            elif "prev" in lname or "boundaries" in lname:
                seg_inputs[name] = prev_bd
            elif "lang" in lname:
                seg_inputs[name] = np.array([lang_id], dtype=np.int64)
            elif "thresh" in lname:
                seg_inputs[name] = np.array(boundary_threshold, dtype=np.float32)
            elif "radius" in lname:
                seg_inputs[name] = np.array(2, dtype=np.int64)
            elif "step" in lname or lname == "t":
                dtype = np.float32 if "float" in meta.type else np.int64
                val = (
                    float(steps - step_idx) / float(steps)
                    if dtype is np.float32
                    else int(steps - step_idx)
                )
                seg_inputs[name] = np.array([val], dtype=dtype)
        seg_out_names = [o.name for o in seg_sess.get_outputs()]
        seg_outs = dict(zip(seg_out_names, seg_sess.run(seg_out_names, seg_inputs)))
        boundaries = seg_outs.get("boundaries")
        if boundaries is None:
            boundaries = next(iter(seg_outs.values()))
        prev_bd = boundaries.astype(bool)

    assert boundaries is not None
    bd_bool = (boundaries > boundary_threshold) if boundaries.dtype != bool else boundaries

    # 3. Convert frame boundaries -> note durations [1, N]
    if bd2dur_sess is not None:
        bd2dur_in = {}
        for inp in bd2dur_sess.get_inputs():
            lname = inp.name.lower()
            if "bound" in lname or "bd" in lname:
                bd2dur_in[inp.name] = bd_bool
            elif "mask" in lname:
                bd2dur_in[inp.name] = mask_t
        b_names = [o.name for o in bd2dur_sess.get_outputs()]
        b_outs = dict(zip(b_names, bd2dur_sess.run(b_names, bd2dur_in)))
        durations = b_outs.get("durations", next(iter(b_outs.values())))
        note_mask = b_outs.get("maskN")
    else:
        bd_1d = bd_bool[0]
        idxs = np.nonzero(bd_1d)[0].tolist()
        if not idxs or idxs[0] != 0:
            idxs = [0] + idxs
        if idxs[-1] != t_frames:
            idxs.append(t_frames)
        durs = [(idxs[k + 1] - idxs[k]) * timestep for k in range(len(idxs) - 1)]
        durations = np.array([durs], dtype=np.float32)
        note_mask = np.ones((1, len(durs)), dtype=bool)

    # 4. Estimator: x_est + boundaries + maskT -> presence & scores (MIDI pitch)
    est_inputs = {}
    for inp in est_sess.get_inputs():
        lname = inp.name.lower()
        if "x_est" in lname or lname == "x":
            est_inputs[inp.name] = x_est
        elif "bound" in lname or "bd" in lname:
            est_inputs[inp.name] = bd_bool
        elif "maskt" in lname or lname == "mask":
            est_inputs[inp.name] = mask_t
        elif "maskn" in lname and note_mask is not None:
            est_inputs[inp.name] = note_mask
        elif "dur" in lname:
            est_inputs[inp.name] = durations
        elif "thresh" in lname:
            est_inputs[inp.name] = np.array(presence_threshold, dtype=np.float32)

    est_out_names = [o.name for o in est_sess.get_outputs()]
    est_outs = dict(zip(est_out_names, est_sess.run(est_out_names, est_inputs)))

    presence = est_outs.get("presence")
    scores = est_outs.get("scores")
    if scores is None:
        # Look for pitch/midi output
        for k, v in est_outs.items():
            if any(tok in k.lower() for tok in ("score", "pitch", "midi")):
                scores = v
                break
    if presence is None:
        for k, v in est_outs.items():
            if any(tok in k.lower() for tok in ("pres", "vuv", "voice", "rest")):
                presence = v
                break

    if scores is None:
        raise RuntimeError(
            f"Unexpected estimator.onnx outputs: {est_out_names}"
        )

    dur_1d = np.asarray(durations).reshape(-1)
    score_1d = np.asarray(scores).reshape(-1)
    pres_1d = (
        np.asarray(presence).reshape(-1)
        if presence is not None
        else np.ones_like(score_1d, dtype=np.float32)
    )
    mask_1d = (
        np.asarray(note_mask).reshape(-1).astype(bool)
        if note_mask is not None
        else np.ones_like(dur_1d, dtype=bool)
    )

    raw_notes: list[RawNote] = []
    cursor = 0.0
    count = min(len(dur_1d), len(score_1d), len(pres_1d), len(mask_1d))
    for i in range(count):
        d = float(dur_1d[i])
        if d <= 0.0:
            continue
        s = cursor
        e = cursor + d
        cursor = e
        if not mask_1d[i]:
            continue
        p_val = float(pres_1d[i])
        is_voiced = bool(pres_1d[i]) if pres_1d.dtype == bool else (p_val >= presence_threshold)
        midi_val = float(score_1d[i])
        if is_voiced and midi_val > 1.0:
            raw_notes.append(
                RawNote(
                    pitch=int(round(midi_val)),
                    start=s,
                    end=e,
                    confidence=p_val if pres_1d.dtype != bool else 1.0,
                )
            )

    return raw_notes


def extract_game_onnx(
    wav_path: Path,
    *,
    model_dir: Path,
    language: str = "universal",
    d3pm_steps: int = 8,
    boundary_threshold: float = 0.2,
    presence_threshold: float = 0.5,
    chunk_sec: float = 20.0,
    overlap_sec: float = 2.0,
) -> list[RawNote]:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "GAME ONNX inference requires onnxruntime and numpy:\n"
            "  pip install onnxruntime numpy"
        ) from exc

    config_path = model_dir / "config.json"
    encoder_path = model_dir / "encoder.onnx"
    segmenter_path = model_dir / "segmenter.onnx"
    estimator_path = model_dir / "estimator.onnx"
    bd2dur_path = model_dir / "bd2dur.onnx"

    missing = [
        p.name
        for p in (config_path, encoder_path, segmenter_path, estimator_path)
        if not p.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"GAME ONNX folder {model_dir} is missing required files: {', '.join(missing)}"
        )

    config = json.loads(config_path.read_text(encoding="utf-8"))
    timestep = float(config.get("timestep", 0.01))
    lang_map: dict[str, int] = config.get("languages") or {}
    lang_id = 0
    if isinstance(lang_map, dict) and lang_map:
        lang_key = language.strip().lower()
        for k, v in lang_map.items():
            if k.lower() == lang_key:
                lang_id = int(v)
                break

    sr, audio = _read_mono_wav_float32(wav_path)
    duration_sec = float(len(audio)) / float(sr)
    if duration_sec <= 0.0:
        return []

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    available = set(ort.get_available_providers())
    active_providers = [p for p in providers if p in available] or ["CPUExecutionProvider"]

    enc_sess = ort.InferenceSession(str(encoder_path), providers=active_providers)
    seg_sess = ort.InferenceSession(str(segmenter_path), providers=active_providers)
    est_sess = ort.InferenceSession(str(estimator_path), providers=active_providers)
    bd2dur_sess = (
        ort.InferenceSession(str(bd2dur_path), providers=active_providers)
        if bd2dur_path.is_file()
        else None
    )

    total_samples = len(audio)
    chunk_samples = max(1, int(round(chunk_sec * sr)))
    overlap_samples = max(0, min(chunk_samples // 2, int(round(overlap_sec * sr))))
    step_samples = max(1, chunk_samples - overlap_samples)

    if total_samples <= chunk_samples:
        return _extract_game_onnx_chunk(
            audio,
            sr=sr,
            enc_sess=enc_sess,
            seg_sess=seg_sess,
            est_sess=est_sess,
            bd2dur_sess=bd2dur_sess,
            timestep=timestep,
            lang_id=lang_id,
            d3pm_steps=d3pm_steps,
            boundary_threshold=boundary_threshold,
            presence_threshold=presence_threshold,
        )

    # Chunk long audio with overlap so segmenter self-attention stays well within RAM/VRAM.
    all_notes: list[RawNote] = []
    half_overlap_sec = (overlap_samples / float(sr)) * 0.5
    total_chunks = 0
    probe = 0
    while probe < total_samples:
        total_chunks += 1
        if probe + chunk_samples >= total_samples:
            break
        probe += step_samples

    win_start = 0
    chunk_idx = 0
    while win_start < total_samples:
        win_end = min(total_samples, win_start + chunk_samples)
        is_last = win_end >= total_samples
        offset_sec = win_start / float(sr)
        win_end_sec = win_end / float(sr)

        pct = 15 + int(round((chunk_idx / max(1, total_chunks)) * 78))
        print(
            f"PROGRESS:{pct}:GAME chunk {chunk_idx + 1}/{total_chunks} "
            f"({offset_sec:.0f}s–{win_end_sec:.0f}s)...",
            flush=True,
        )

        keep_start = 0.0 if chunk_idx == 0 else offset_sec + half_overlap_sec
        keep_end = duration_sec if is_last else win_end_sec - half_overlap_sec

        chunk_notes = _extract_game_onnx_chunk(
            audio[win_start:win_end],
            sr=sr,
            enc_sess=enc_sess,
            seg_sess=seg_sess,
            est_sess=est_sess,
            bd2dur_sess=bd2dur_sess,
            timestep=timestep,
            lang_id=lang_id,
            d3pm_steps=d3pm_steps,
            boundary_threshold=boundary_threshold,
            presence_threshold=presence_threshold,
        )

        for note in chunk_notes:
            abs_s = note.start + offset_sec
            abs_e = note.end + offset_sec
            clipped_s = max(abs_s, keep_start)
            clipped_e = min(abs_e, keep_end)
            if clipped_e > clipped_s:
                all_notes.append(
                    RawNote(
                        pitch=note.pitch,
                        start=clipped_s,
                        end=clipped_e,
                        confidence=note.confidence,
                    )
                )

        if is_last:
            break
        win_start += step_samples
        chunk_idx += 1

    print("PROGRESS:94:GAME extraction complete...", flush=True)
    return all_notes


def extract_game(
    wav_path: Path,
    *,
    game_model: Path,
    work_dir: Path,
    game_repo: Path | None = None,
    game_python: Path | None = None,
    language: str = "universal",
    d3pm_steps: int = 8,
    boundary_threshold: float = 0.2,
    presence_threshold: float = 0.5,
    chunk_sec: float = 20.0,
    extra_args: str | None = None,
) -> list[RawNote]:
    if game_model.is_dir() and (game_model / "encoder.onnx").is_file():
        return extract_game_onnx(
            wav_path,
            model_dir=game_model,
            language=language,
            d3pm_steps=d3pm_steps,
            boundary_threshold=boundary_threshold,
            presence_threshold=presence_threshold,
            chunk_sec=max(1.0, float(chunk_sec)),
        )

    if not game_repo:
        raise FileNotFoundError(
            "For GAME ONNX inference, pass --game-model <path-to-onnx-folder> "
            "containing config.json, encoder.onnx, segmenter.onnx, and estimator.onnx. "
            "For PyTorch checkpoints, also pass --game-repo <path-to-GAME>."
        )

    infer_script = game_repo / "infer.py"
    if not infer_script.is_file():
        raise FileNotFoundError(
            f"GAME infer.py not found in {game_repo}. "
            "Clone https://github.com/openvpi/GAME and pass --game-repo."
        )
    if not game_model.exists():
        raise FileNotFoundError(f"GAME model not found: {game_model}")

    python_exe = str(game_python) if game_python else sys.executable
    game_dir = work_dir / "game_input"
    game_dir.mkdir(parents=True, exist_ok=True)
    target_wav = game_dir / wav_path.name
    if target_wav != wav_path:
        target_wav.write_bytes(wav_path.read_bytes())

    cmd = [
        python_exe,
        str(infer_script),
        "extract",
        str(game_dir),
        "-m",
        str(game_model),
        "--glob",
        "*.wav",
        "--output-formats",
        "mid,csv",
    ]
    if extra_args:
        cmd.extend(shlex.split(extra_args))

    result = subprocess.run(
        cmd,
        cwd=str(game_repo),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"GAME inference failed:\n{result.stderr.strip() or result.stdout.strip()}"
        )

    csv_candidates = sorted(game_dir.glob("*.csv"))
    mid_candidates = sorted(game_dir.glob("*.mid"))

    if csv_candidates:
        notes = _parse_game_csv(csv_candidates[0])
        if notes:
            return notes

    if mid_candidates:
        return parse_midi_file(mid_candidates[0])

    raise RuntimeError(
        "GAME completed without producing a .csv or .mid output file in "
        f"{game_dir}."
    )


class GameStrategy(JudgementStrategy):
    name = "game"
    sample_rate = 44100

    def validate_args(
        self,
        args: argparse.Namespace,
        parser: argparse.ArgumentParser,
    ) -> None:
        if not args.game_model:
            parser.error(
                "--engine game requires --game-model <onnx-folder-or-model>."
            )

    def extract(
        self,
        wav_path: Path,
        *,
        work_dir: Path,
        args: argparse.Namespace,
    ) -> list[RawNote]:
        return extract_game(
            wav_path,
            game_model=args.game_model.resolve(),
            work_dir=work_dir,
            game_repo=args.game_repo.resolve() if args.game_repo else None,
            game_python=args.game_python.resolve() if args.game_python else None,
            language=args.game_lang,
            d3pm_steps=args.game_steps,
            boundary_threshold=args.game_boundary_thresh,
            presence_threshold=args.game_presence_thresh,
            chunk_sec=args.game_chunk_sec,
            extra_args=args.game_extra_args,
        )
