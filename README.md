# PARKOUR AI

A Windows control deck for collecting Subway Surfers demonstrations inside MuMu Player, training an image-based behavior-cloning policy, and deploying it with either PyTorch/CUDA or OpenVINO/CPU.

![PARKOUR AI control deck](docs/ui.png)

## Demo

[▶ Watch the PARKOUR AI demo on Bilibili](https://www.bilibili.com/video/BV1f51uzXEjz/)

## What it does

PARKOUR AI records what the game screen looks like immediately before each keyboard action. Those screenshots become labeled training samples for a ResNet18 classifier. At inference time the same window is captured continuously and the predicted action is replayed through MuMu's keyboard mapping.

```
MuMu game window ──► screenshot ──► label / review ──► ResNet18 SFT
                                                       │
                     keyboard / MaaTouch ◄── policy ◄──┤
                                                       └─► OpenVINO IR (CPU)
```

The project is intentionally limited to one model family and one deployed checkpoint:

- model: **ResNet18**, ImageNet-pretrained, 224×224 input
- checkpoint: **`artifacts/best.pt`**
- actions: `left`, `right`, `jump`, `slide`, `nothing`

## UI

Run `python -m parkour_ai`, or double-click `start.bat` on Windows.

| Page | Purpose |
|---|---|
| **Overview** | Dataset counts, best checkpoint metrics, quick actions |
| **Capture** | Start/stop demonstration recording, undo the latest sample |
| **Review** | Per-sample keep/reject/undo and advanced timeline cleanup |
| **Train** | SFT training and PPO fine-tuning, live logs |
| **Deploy** | Torch/OpenVINO runtime, FP32/INT8, export IR, dry-run/live |
| **Settings** | Capture source, control backend, thresholds, intervals, epochs |

The UI is Tkinter-only. All business logic lives in `services.py`; the UI calls that API and never talks to ADB, OpenVINO, or the training loop directly.

## Requirements

- Windows 10/11
- Python 3.12
- [MuMu Player 12](https://mumu.163.com/) with Subway Surfers installed
- ADB available on `PATH` (or set `adb.path` in `config.yaml`)
- For training: NVIDIA GPU with CUDA (CPU training also works, but is slow)
- For scrcpy capture: `adbutils` and `av` (`.[scrcpy]`)
- For OpenVINO deployment: `openvino` and `nncf` (`.[openvino]`)

MuMu setup:

1. Use a portrait 1080×1920 Android instance.
2. Enable MuMu's keyboard mapping for `A`/`D`/`W`/`S`.
3. Keep the game window title containing `MuMu` (default: `MuMu安卓设备-1`).
4. If using MaaTouch or scrcpy, set the exact ADB serial in Settings, e.g. `127.0.0.1:16416`.

## Installation

```powershell
git clone <repository-url> parkour-ai-mumu
cd parkour-ai-mumu

uv venv .venv
uv pip install --python .venv/Scripts/python.exe -e ".[train,scrcpy,openvino,rl,dev]"

copy config.example.yaml config.yaml
```

Start:

```powershell
.\.venv\Scripts\python.exe -m parkour_ai
```

or double-click `start.bat`.

## Data collection

### Capture sources

| Source | Resolution | Typical latency | Use |
|---|---:|---:|---|
| `window` (default) | 380×676 | ~6–15 ms | MuMu `nemuwin` child window, PrintWindow |
| `scrcpy` | 404×720 @30fps | ~1.5 ms p50 | H.264 stream through scrcpy 5.0.1 |
| `adb` | 1080×1920 | hundreds of ms | Not suitable for real-time control |

`window` and `scrcpy` are **different observation distributions**. A checkpoint records the source it was trained on and deployment refuses to mix sources unless explicitly overridden. Collect, train, and deploy with one source.

### Controls

| Control | Description |
|---|---|
| `keyboard` (default) | Replays `A`/`D`/`W`/`S` through MuMu's key mapping |
| `maatouch` | Sends minitouch touch events over a persistent stream |

ADB swipes are available as a fallback but are too slow for real-time play.

### Collection protocol

1. Start the game and enter normal gameplay.
2. Open **Capture** and click **START CAPTURE**.
3. Demonstrate with the keyboard:

| Key | Action |
|---|---|
| `A` | left |
| `D` | right |
| `W` | jump |
| `S` | slide |
| no key | automatic `nothing` sample |
| `Space` | pause/resume |
| `F9` | mark collision interval |
| `F10` | cancel latest collision mark |
| `F11` | remove latest sample (image + label) |
| `Esc` | stop |

Requirements:

- Capture interval: **40 ms (25 FPS)**.
- Action frame maximum age: **80 ms**.
- Target timing: median key-to-frame age **< 30 ms**, p90 **< 50 ms**.
- Record gameplay only. Remove menus, loading screens, ads, and game-over screens in **Review**.
- Use at least 2 sessions; 3+ is better. Aim for **300–500 real actions per class**, not just idle frames.
- Do not mix `window` and `scrcpy` sessions in one dataset.

Check timing with:

```powershell
.\.venv\Scripts\python.exe scripts\analyze_timing.py --data data
```

### Session layout

```text
data/sessions/<session_id>/
  manifest.jsonl        # one labeled sample per line
  frames/*.png          # full-resolution sample images
  review_frames/*.jpg   # compressed timeline for review
  timeline.jsonl
  exclusions.jsonl      # reversible rejections / collision intervals
```

The collector timestamps screenshots on the monotonic clock at capture start, and the keyboard listener records the key-down timestamp on the same clock. `frame_age_ms` is the gap between them. Frames captured after the key event are rejected at training time.

## Review

The **Review** page lists every session. Double-click a session to open the one-card reviewer:

- `Enter` — keep
- `Delete` — reject
- `Backspace` — undo
- `left/right` — previous/next card

Rejections are reversible events; PNGs are never deleted by review. Use the idle filter to clean menus/loading/game-over frames, or the advanced timeline to reject collision intervals.

## Training

```powershell
.\.venv\Scripts\python.exe -m parkour_ai train
```

Defaults:

| Setting | Value |
|---|---|
| backbone | ResNet18, ImageNet-pretrained |
| input | 224×224 letterbox |
| epochs | 12 |
| batch size | 16 |
| learning rate | 3e-4 |
| validation | full session held out |
| sampling | class-balanced |
| augmentation | horizontal flip 25% (left↔right), color jitter 10% |
| selection | best validation macro F1 |
| output | `artifacts/best.pt` |

`train` continues from the existing `artifacts/best.pt` by default. A new checkpoint replaces it only when validation macro F1 improves. `train --fresh` ignores the current checkpoint and starts from ImageNet weights.

## Model card

| Field | Value |
|---|---|
| Architecture | ResNet18 |
| Parameters | 11.18 M |
| Checkpoint size | 42.7 MB |
| Input | 224×224 RGB |
| Classes | left, right, jump, slide, nothing |
| Training sessions | `20261126T114535_062058e7`, `20261127T112559_fe228b7a`, `20261128T003145_0aa6ec46`, `20261128T132028_a85ee7c5` |
| Validation session | `20261128T114615_5e14e998` |
| Train / validation samples | 4858 / 1782 |
| Validation accuracy | **0.9579** |
| Validation macro F1 | **0.8654** |
| Validation balanced accuracy | **0.9906** |
| SHA-256 | `950c3e35e5177acb4c7892a0b708864ee883b423b91d54c9b03c76d2b40cf9ad` |

Per-class validation results:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| left | 0.672 | 1.000 | 0.804 | 43 |
| right | 0.577 | 1.000 | 0.732 | 45 |
| jump | 0.818 | 1.000 | 0.900 | 63 |
| slide | 0.844 | 1.000 | 0.916 | 38 |
| nothing | 1.000 | 0.953 | 0.976 | 1593 |

Confusion matrix (rows = actual, columns = predicted; order: left, right, jump, slide, nothing):

```text
43   0   0   0    0
 0  45   0   0    0
 0   0  63   0    0
 0   0   0  38    0
21  33  14   7 1518
```

Reproduce:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate.py --checkpoint artifacts/best.pt
```

Action recall is perfect on this held-out session; the main remaining error is idle frames being classified as actions (21 left, 33 right, 14 jump, 7 slide false positives). Left/right precision is therefore 0.67/0.58. The validation session contains 189 action frames; very small differences between checkpoints should not be over-interpreted.

## Stage-2 PPO fine-tuning (optional)

PPO continues from the SFT policy in the live game. The SFT ResNet18 trunk is frozen and used as the PPO feature extractor; a KL term keeps the actor close to the supervised policy.

```powershell
uv pip install --python .venv/Scripts/python.exe -e ".[rl]"
.\.venv\Scripts\python.exe scripts/train_ppo.py --timesteps 10000
```

Or use **Train → ▶ START PPO** in the UI. The game must already be running.

What the RL pipeline includes:

- live Gymnasium environment (`rl_env.py`): window observations, keyboard/MaaTouch actions
- coin counter OCR via **OnnxOCR** (`coin_ocr.py`), rate-limited to prevent jackpot rewards
- survival reward, game-over penalty, action penalty, reward clipping
- automatic game reset through ADB BACK/tap plus OCR start/skip detection
- frozen SFT feature extractor (`rl_policy.py`)
- `SFTAnchoredPPO` with clipped value loss, target KL, and KL-to-SFT loss (`rl_ppo.py`)
- deterministic held-out evaluation every `rl.eval_freq` steps (`rl_eval.py`)
- best PPO checkpoint saved to `artifacts/ppo_best.zip`

Relevant configuration is under `rl:` and `coin:`. The default reward is intentionally small and bounded: coin reward is divided by `coin_reward_scale`, a single step can gain at most `coin_max_delta` coins, and total step reward is clipped to `max_step_reward`.

Data is never committed to the repository; collect your own sessions. PPO does not modify `artifacts/best.pt`.

## Decision-model experiment

`experiments/decision_models/` is a separate sandbox for a **local, image-capable** decision
reader. It runs Laya 0.5.10 with its local 0.8B `vegaml` vision reader on CUDA, asks a
typed `left/right/jump/slide/nothing` question, and can optionally send the chosen action.
It does not modify `best.pt` or the deployed SFT path, and it uses no API key. API-only
models such as JEV are intentionally not part of this experiment. On the 4 GB GTX 1650 it
peaks at 3.47 GB and takes 16–18 s per warm decision, so it is a high-level experiment, not
a real-time controller. See the sandbox README for setup and commands.

## Inference

| Backend | Device | Notes |
|---|---|---|
| `torch` | CUDA | Default; native PyTorch |
| `openvino` | CPU | FP32 or INT8 IR |

UI: **Deploy** → choose `TORCH · CUDA` or `OPENVINO · CPU` → `DRY RUN` or `LIVE EXECUTE`.

CLI:

```powershell
# dry-run, no actions sent
.\.venv\Scripts\python.exe -m parkour_ai play

# live keyboard actions
.\.venv\Scripts\python.exe -m parkour_ai play --execute

# OpenVINO INT8 on CPU
.\.venv\Scripts\python.exe -m parkour_ai play --backend openvino --precision int8 --execute
```

Live inference keeps MuMu focused for keyboard control. Each sent action logs capture, inference, decision latency, and input-call time:

```text
[12:00:00] SENT left via KeyboardDevice conf=0.812 capture=6.1ms infer=10.3ms latency~=18.7ms input_call=81.2ms
```

## OpenVINO

Export both precisions:

```powershell
.\.venv\Scripts\python.exe -m parkour_ai export-openvino --precision both
```

Outputs:

```text
artifacts/openvino/best_fp32.xml / .bin
artifacts/openvino/best_int8.xml / .bin
artifacts/openvino/deployment.json
```

The exporter uses static `[1,3,224,224]` shapes, a persistent infer request, and numpy preprocessing. INT8 calibration is stratified across actions.

CPU measurements (i7-9750H, 6 threads, batch 1):

| Backend | End-to-end p50 | End-to-end p90 | Accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| PyTorch FP32 | 47.3 ms | 50.2 ms | 0.9579 | 0.8654 |
| OpenVINO FP32 | 22.2 ms | 28.1 ms | 0.9579 | 0.8654 |
| OpenVINO INT8 | **10.7 ms** | **13.8 ms** | 0.9585 | 0.8661 |

- FP32 IR reproduces PyTorch exactly (100% action agreement).
- INT8 agrees with PyTorch on **99.72%** of held-out frames.
- Keep the FP32 IR as a fallback if INT8 behaves differently on a particular machine.

## Settings

Most runtime choices are available in **Settings** and are written to `config.yaml`:

- capture source: `window` / `scrcpy`
- control: `keyboard` / `maatouch`
- ADB serial
- inference backend: `torch` / `openvino`
- OpenVINO precision: `int8` / `fp32`
- confidence threshold
- play interval
- collector interval
- training epochs

Changing the capture source changes the model's input distribution. `best.pt` was trained on `window` 380×676 data; to deploy with scrcpy, collect a new dataset with scrcpy and retrain. The Settings page warns about this.

## Project structure

```text
src/parkour_ai/
  cli.py             command-line entry point
  services.py        UI-independent project/process API
  ui.py              Tkinter control deck
  collector.py       keyboard demonstration recorder
  dataset.py         manifests, filters, session split
  review.py          per-sample and timeline review
  model.py           ResNet18 + SFT training/evaluation
  play.py            real-time policy loop
  ov_backend.py      OpenVINO runtime
  ov_export.py       FP32/INT8 IR export
  preprocess.py      letterbox + numpy preprocessing
  coin_ocr.py        OnnxOCR coin counter and UI text reader
  rl_env.py          live PPO environment
  rl_policy.py       frozen SFT feature extractor
  rl_ppo.py          KL-anchored PPO
  rl_eval.py         held-out PPO evaluation callback
  window.py          Win32 focus helpers
  device/            adb, window capture, keyboard, MaaTouch, scrcpy
scripts/
  analyze_timing.py  collection timing report
  evaluate.py        held-out checkpoint evaluation
  train_ppo.py       stage-2 PPO training
tests/               core data/model/inference/UI-command tests
experiments/decision_models/  local GPU Laya image-decision sandbox
artifacts/best.pt    deployed checkpoint
docs/ui.png          UI screenshot
vendor/runtime/  MaaTouch and scrcpy server assets
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Current suite: **75 passed, 1 skipped**.

OpenVINO tests are skipped by default because OpenVINO keeps non-daemon worker threads alive. Run them explicitly:

```powershell
$env:RUN_OPENVINO_TESTS="1"
.\.venv\Scripts\python.exe -c "import pytest,sys,os; c=pytest.main(['tests/test_ov_backend.py','-q']); sys.stdout.flush(); os._exit(c)"
```

## Model and data licensing

The code and the `best.pt` checkpoint in this repository are released under the Apache License 2.0. Training data is not committed; collect your own demonstrations. The checkpoint is about 42.7 MB; use Git LFS if your hosting platform has a small file limit.

## License

Apache License 2.0. See [LICENSE](LICENSE).

## Third-party assets

- `vendor/runtime/` contains bundled MaaTouch and scrcpy runtime assets. Their GPL-3.0 license is included at `vendor/runtime/LICENSE`.
- The scrcpy server JAR is distributed by the scrcpy project under its upstream license.
- These third-party assets are redistributed as separate components; the Apache-2.0 license above applies to the original PARKOUR AI code and checkpoint.
