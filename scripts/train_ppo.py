"""PPO fine-tuning of the SFT ResNet18 policy on the live game."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3.common.callbacks import CallbackList  # noqa: E402

from parkour_ai.cli import load_config  # noqa: E402
from parkour_ai.dataset import load_samples  # noqa: E402
from parkour_ai.rl_env import SubwaySurferEnv  # noqa: E402
from parkour_ai.rl_eval import OfflineActionEvalCallback  # noqa: E402
from parkour_ai.rl_policy import SFTResNetFeatureExtractor  # noqa: E402
from parkour_ai.rl_ppo import SFTAnchoredPPO  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="PPO stage-2 fine-tuning with an SFT KL anchor")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--kl-coef", type=float, default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", default=None)
    parser.add_argument("--eval-session", default=None)
    parser.add_argument("--eval-frames", type=int, default=128)
    parser.add_argument("--eval-freq", type=int, default=2048)
    parser.add_argument("--no-eval", action="store_true")
    args = parser.parse_args()

    config = load_config(ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    rl = config.get("rl", {}) if isinstance(config.get("rl"), dict) else {}
    play = config.get("play", {}) if isinstance(config.get("play"), dict) else {}
    sft = Path(str(rl.get("sft_checkpoint") or play.get("model") or "artifacts/best.pt"))
    if not sft.is_absolute():
        sft = ROOT / sft
    if not sft.is_file():
        raise FileNotFoundError(f"SFT checkpoint not found: {sft}")
    output = Path(str(args.output or rl.get("output", "artifacts/ppo_best.zip")))
    if not output.is_absolute():
        output = ROOT / output
    timesteps = int(args.timesteps or rl.get("timesteps", 10000))
    kl_coef = float(args.kl_coef if args.kl_coef is not None else rl.get("kl_coef", 0.2))

    env = SubwaySurferEnv(config, str(sft))
    callbacks = []
    if not args.no_eval:
        import torch

        checkpoint = torch.load(sft, map_location="cpu", weights_only=True)
        session = args.eval_session or rl.get("eval_session") or (checkpoint.get("validation_sessions") or [None])[0]
        data_root = Path(str((config.get("paths") or {}).get("data", "data")))
        if not data_root.is_absolute():
            data_root = ROOT / data_root
        samples, _warnings = load_samples(data_root, max_action_frame_age_ms=80)
        if session:
            samples = [sample for sample in samples if sample.session_id == session]
        if len(samples) > args.eval_frames:
            step = max(1, len(samples) // args.eval_frames)
            samples = samples[::step][: args.eval_frames]
        if samples:
            callbacks.append(
                OfflineActionEvalCallback(
                    samples,
                    output_path=output,
                    log_path=ROOT / "data" / "ppo_eval.jsonl",
                    image_size=int(checkpoint.get("image_size", 224)),
                    eval_freq=args.eval_freq,
                    baseline_macro_f1=checkpoint.get("best_validation_macro_f1"),
                )
            )
            print(f"Offline eval: session={session} frames={len(samples)}")
        else:
            print("No offline eval frames found; training without offline eval.")

    policy_kwargs = {
        "features_extractor_class": SFTResNetFeatureExtractor,
        "features_extractor_kwargs": {"checkpoint_path": str(sft), "features_dim": 512},
        "net_arch": {"pi": [256], "vf": [256]},
    }
    model = SFTAnchoredPPO(
        "MlpPolicy",
        env,
        reference_checkpoint=str(sft),
        kl_coef=kl_coef,
        learning_rate=float(rl.get("learning_rate", 1e-4)),
        n_steps=int(rl.get("n_steps", 256)),
        batch_size=int(rl.get("batch_size", 64)),
        n_epochs=int(rl.get("n_epochs", 4)),
        gamma=float(rl.get("gamma", 0.99)),
        gae_lambda=float(rl.get("gae_lambda", 0.95)),
        clip_range=float(rl.get("clip_range", 0.2)),
        clip_range_vf=float(rl.get("clip_range_vf", 0.2)),
        target_kl=float(rl.get("target_kl", 0.02)),
        ent_coef=float(rl.get("ent_coef", 0.01)),
        vf_coef=float(rl.get("vf_coef", 1.0)),
        max_grad_norm=float(rl.get("max_grad_norm", 0.5)),
        policy_kwargs=policy_kwargs,
        tensorboard_log=None,
        verbose=1,
        device=args.device,
    )
    print(f"PPO: sft={sft} output={output} timesteps={timesteps} kl_coef={kl_coef}")
    try:
        model.learn(total_timesteps=timesteps, callback=CallbackList(callbacks) if callbacks else None)
    finally:
        env.close()
    if callbacks:
        last = output.with_name(f"{output.stem}_last{output.suffix}")
        model.save(str(last))
        print(f"PPO final policy saved to {last}; best eval policy (if improved) is {output}")
    else:
        model.save(str(output))
        print(f"PPO checkpoint saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
