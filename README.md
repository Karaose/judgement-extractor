# Karaose Judgement Extractor

Local Python CLI for extracting clean Karaose `judgements.json` pitch bars (`[{ "n": MIDI, "s": start, "e": end }]`) from vocal audio.

## Engines

| Engine | Best for | Setup |
| --- | --- | --- |
| `game` | **OpenVPI/GAME** (Generative Adaptive MIDI Extractor, successor to SOME) — highest accuracy on Vocaloid / J-pop / noisy vocals | Requires PyTorch + cloned [OpenVPI/GAME](https://github.com/openvpi/GAME) + `.pt` model |
| `basic-pitch` *(default)* | Neural vocal-to-MIDI (Spotify Basic Pitch via ONNX) — accurate on vibrato, clean onset/offset | `pip install -r requirements.txt` |
| `some` | Singing-Oriented MIDI Extractor (OpenVPI SOME) — predecessor to GAME | Requires PyTorch + SOME repo/checkpoint |
| `yin` | Fast zero-ML fallback on clean isolated vocals | Works with standard library Python (no ML packages needed) |

## Quick Start (Windows PowerShell)

Use Python **3.10 or 3.11** (recommended for `basic-pitch` / `onnxruntime` wheels):

```powershell
cd D:\Coding\Projects\Karaose\karaose-editor\scripts\judgement-extractor
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 1. From an isolated vocal stem (recommended)

```powershell
python extract.py "D:\Coding\Projects\Karaose\Songs\custom\Lettersong\Lettersong_Vocal.mp3"
```

This writes `judgements.json` in the same folder as the input file (or specify `-o path\to\judgements.json`).

### 2. From a full mixed song (auto-isolate vocals first)

Install `audio-separator` once:

```powershell
pip install "audio-separator[cpu]"
```

Then run with `--separate` (uses Mel-Band RoFormer / BS-RoFormer):

```powershell
python extract.py "D:\Coding\Projects\Karaose\Songs\custom\MySong\MySong.mp3" --separate -o "D:\Coding\Projects\Karaose\Songs\custom\MySong\judgements.json"
```

### 3. Zero-dependency fallback (`--engine yin`)

If you want to run immediately with no ML packages installed (uses `ffmpeg` + pure-Python YIN):

```powershell
python extract.py "D:\Coding\Projects\Karaose\Songs\custom\Lettersong\Lettersong_Vocal.mp3" --engine yin
```

### 4. Using GAME (Generative Adaptive MIDI Extractor — ONNX, recommended for singing)

Download a pretrained [OpenVPI/GAME](https://github.com/openvpi/GAME) ONNX model folder (containing `config.json`, `encoder.onnx`, `segmenter.onnx`, `estimator.onnx`, and `bd2dur.onnx`) — **no PyTorch or GAME repo clone required**:

```powershell
python extract.py vocal.mp3 --engine game --game-model "C:\path\to\game-onnx-folder" --game-lang ja --game-steps 8
```

- Automatically decodes input audio to `44.1 kHz` mono WAV, runs `encoder.onnx` → `segmenter.onnx` → `bd2dur.onnx` → `estimator.onnx` via `onnxruntime`, and applies Karaose monophonic post-processing.
- Tuning flags: `--game-lang <universal|ja|en|zh>`, `--game-steps <int>` (default `8`), `--game-boundary-thresh <float>` (default `0.2`), `--game-presence-thresh <float>` (default `0.5`).
- *(Optional: if you have a PyTorch `.pt`/`.ckpt` instead of ONNX, also pass `--game-repo "C:\path\to\GAME"`.)*

### 5. Using SOME (Singing-Oriented MIDI Extractor)

1. Clone [OpenVPI/SOME](https://github.com/openvpi/SOME) and download a pretrained `.ckpt` + `config.yaml`.
2. Run:

```powershell
python extract.py vocal.mp3 --engine some --some-repo "C:\path\to\SOME" --some-ckpt "C:\path\to\model.ckpt"
```

## Useful Flags

- `-o, --output <path>`: Output `judgements.json` path (default: `<input_dir>/judgements.json`)
- `--engine <basic-pitch|game|some|yin>`: Extraction backend (default: `basic-pitch`)
- `--separate`: Separate dry vocals first using `audio-separator`
- `--min-dur <sec>`: Drop micro-notes shorter than this (default: `0.07`)
- `--merge-gap <sec>`: Merge same-pitch notes separated by a tiny gap (default: `0.045`)
- `--absorb-blip <sec>`: Absorb brief 1-semitone vibrato/portamento blips (default: `0.10`)
- `--min-midi <int>` / `--max-midi <int>`: Valid Karaose vocal pitch bounds (default: `40`–`95`)
- `--onset-thresh <float>` / `--frame-thresh <float>`: Basic Pitch sensitivity (default: `0.5` / `0.3`)
- `--ffmpeg <path>`: Explicit path to `ffmpeg.exe` (auto-detects `PATH` and ShareX `ffmpeg.exe`)
