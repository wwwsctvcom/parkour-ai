# Decision-model experiments (JEV / Laya)

This directory is deliberately separate from the main `parkour_ai` package. The deployed
policy is still the ResNet18 SFT checkpoint in `artifacts/best.pt`; nothing here changes
`best.pt`, the UI, or the training path.

## Why a separate experiment?

JEV and Laya are **typed decision models**, not image classifiers trained for this game.
They answer structured questions (choice / score / yes-no) over a text or image state.
The current policy answers one question at 25 Hz from a 224×224 screenshot. Those are
different levels of the control stack:

| Approach | Input | Output | Typical role |
|---|---|---|---|
| Current SFT ResNet18 | 380×676 game frame | one of 5 actions | real-time low-level control |
| Laya 0.5.10 | text, image, audio, video | typed choice/score/yes-no + probabilities | high-level decision / evaluator |
| JEV (TypeSafe) | text state | typed choice/score/yes-no | API-based decision layer |

Laya is local and open source (Apache-2.0). JEV is an API product, requires Python 3.14
and a TypeSafe API key, and generates no text; it is not a local frame-by-frame controller.
Use Laya first for a real experiment.

## Laya probe

`laya_probe.py` captures the MuMu game window, asks Laya:

```text
action = left | right | jump | slide | nothing
```

and logs the choice, probability distribution and end-to-end latency. It is dry-run by
default; `--execute` sends the chosen action through the same control device used by the
main project.

### Setup (isolated venv)

```powershell
cd D:\pyworkspace\parkour-ai-mumu
uv venv .venv-laya --python 3.12
uv pip install --python .venv-laya\Scripts\python.exe -r experiments\decision_models\requirements.txt
```

The first Laya run downloads its model from Hugging Face. The default Laya agent is a
0.8B reader; a 4 GB GPU may be tight. Start with `--device cpu` if CUDA runs out of memory.

### Run

Open MuMu and the game first, then:

```powershell
# observe only, no input
.\.venv-laya\Scripts\python.exe experiments\decision_models\laya_probe.py --interval-ms 1000

# send selected actions (game already running)
.\.venv-laya\Scripts\python.exe experiments\decision_models\laya_probe.py --interval-ms 1000 --execute

# bounded test
.\.venv-laya\Scripts\python.exe experiments\decision_models\laya_probe.py --max-frames 20 --device cpu
```

Useful options:

- `--device cpu|cuda` — Laya device; omit for automatic.
- `--model <hub-id-or-path>` — use another Laya/vega checkpoint.
- `--interval-ms` — decision cadence; 1000 ms is a realistic starting point for a 0.8B model.
- `--execute` — actually call the configured keyboard/MaaTouch control path.
- `--max-frames` — stop after N decisions.

## JEV

See [`jev_notes.md`](jev_notes.md). JEV is not usable from the main Python 3.12
environment: the `jev` package requires Python >= 3.14 and a `TYPESAFE_API_KEY`.
It also expects a **state summary**, not raw pixels. A realistic JEV experiment would
need a visual state extractor (lanes, nearest obstacle, coin positions) and would add
network latency, so it is not a candidate for the 25 Hz control loop.

## Evaluation

Do not judge these models by a single clip. Compare:

- action agreement with the current SFT policy on the same frames;
- latency p50/p90;
- coins collected and survival time over several short runs;
- whether the model mostly abstains or returns `nothing`.

If Laya shows useful high-level decisions but is too slow, the sensible architecture is
a two-level policy: SFT for 25 Hz control, Laya for slower strategic decisions.
