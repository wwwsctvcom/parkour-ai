# Local GPU decision-model experiment

This directory is a separate sandbox for running a **local, image-capable decision
model** on MuMu screenshots. It does not modify `artifacts/best.pt`, the UI, the SFT
training path, or the deployed policy.

The deployed controller is still the ResNet18 SFT checkpoint in `artifacts/best.pt`. The
model here is an experiment: a general-purpose typed decision reader, not a classifier
trained on this game.

## What runs here

[Laya](https://huggingface.co/convaiinnovations/laya) 0.5.10 is an Apache-2.0 local
decision runtime. Its image path is `vegaml`, a local 0.8B universal reader. The probe asks
one typed choice question per frame:

```text
action = left | right | jump | slide | nothing
```

and logs the answer, probability distribution, routing decision and end-to-end latency.
It is dry-run by default; `--execute` sends the chosen action through the same
keyboard/MaaTouch control used by the main project.

No API key is used. The model is downloaded once from Hugging Face and then runs locally
on CUDA.

## Setup

The project venv already contains CUDA PyTorch (currently `2.13.0+cu126`). Install Laya's
vision extra and the fast linear-attention kernels into that venv so they reuse the CUDA
build:

```powershell
cd D:\pyworkspace\parkour-ai-mumu
uv pip install --python .venv\Scripts\python.exe `
  "laya[vision]>=0.5.10" "flash-linear-attention>=0.6.0" "triton-windows>=3.9,<3.10"
```

`requirements.txt` lists the experiment's direct dependencies. A separate venv is also
possible, but it must contain a CUDA build of PyTorch and torchvision; otherwise Laya will
silently run on CPU.

`causal-conv1d` has no Windows wheel for this PyTorch build, so Transformers prints a
fallback warning for its convolution kernel. That warning is expected; the
`flash-linear-attention` + Triton path is what removes the worst slowdown.

## Run on the local GPU

The quickest check does not need MuMu or a running game: point the probe at one gameplay
screenshot.

```powershell
$env:LAYA_CUDA_AMP = "fp16"
.\.venv\Scripts\python.exe experiments\decision_models\laya_probe.py `
  --device cuda --image D:\path\to\frame.png
```

For a live dry run, open MuMu and the game first. The first run downloads the 0.8B reader
and loads the vision tower, so it can take several minutes.

```powershell
$env:LAYA_CUDA_AMP = "fp16"
.\.venv\Scripts\python.exe experiments\decision_models\laya_probe.py `
  --device cuda --max-frames 5 --interval-ms 1500
```

If the decisions look sensible, run continuously and send actions:

```powershell
$env:LAYA_CUDA_AMP = "fp16"
.\.venv\Scripts\python.exe experiments\decision_models\laya_probe.py `
  --device cuda --interval-ms 1000 --execute
```

Useful options:

- `--image PATH` — one decision on a still image; no capture or control device is opened.
- `--device cuda|cpu` — CUDA is the intended path; CPU is only a fallback.
- `--vision-dtype auto|fp16|bf16|fp32` — defaults to FP16 on CUDA. The vision tower
  otherwise loads in FP32 even when the text reader is half precision.
- `--model <hub-id-or-path>` — another Laya/vega checkpoint or a local directory.
- `--interval-ms` — requested cadence. The loop never runs faster than the model; on this
  GPU the model itself takes far longer than the interval.
- `--execute` — send actions. Without it the probe only observes.
- `--max-frames` — stop after N decisions; `0` runs until Ctrl+C.

### GTX 1650 / 4 GB measurements

Measured on the project's GTX 1650 (4 GB), 1080×1920 MuMu frame, FP16 reader and FP16
vision tower:

| Measurement | Result |
|---|---:|
| Cached model load | ~20 s |
| First image decision (cold Triton autotune) | 27–49 s |
| Warm image decision | 16–18 s |
| Peak GPU memory | 3.47 GB / 4.00 GB |
| Test-frame answer | `right` 0.426, `route=review`, `abstain=true` |

The reader therefore fits, but it is **not a real-time controller**. It is a slow
high-level policy at best; the 25 Hz path remains the SFT/OpenVINO policy. Without
`flash-linear-attention`, the first vision call took about nine minutes and warm calls
were still tens of seconds.

Close other GPU applications before the first run. If CUDA still runs out of memory, the
honest fallback is `--device cpu` (much slower) or a smaller local checkpoint via
`--model`; there is no API-key fallback in this experiment.

## Why JEV is not included

JEV is an API product: it requires `TYPESAFE_API_KEY`, Python >= 3.14, network access for
every decision, and a text state rather than raw pixels. It is therefore not a local GPU
model and is intentionally excluded from this sandbox.

## Evaluation

Do not judge the reader from one clip. Compare it against the SFT policy on the same
frames:

- action agreement with `best.pt`;
- latency p50/p90, including the first-call model load separately;
- coins collected and survival time over several short runs;
- whether it mostly returns `nothing` or routes answers to `review`.

The single test frame above was answered `right` with confidence 0.426 and the engine
abstained, so it should be treated as `review`, not as a trusted action. If Laya produces
useful high-level decisions but cannot sustain real-time control, the sensible
architecture is two-level: SFT for 25 Hz control, Laya for slower strategic decisions.
This experiment is for measuring that option, not for replacing `best.pt`.
