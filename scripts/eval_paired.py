#!/usr/bin/env python3
"""
Paired evaluation of SmolVLA on LIBERO-Object across k-word neutral adverb suffixes.
Reuses LeRobot's exact env, env_preprocessor, env_postprocessor, preprocessor,
and postprocessor pipeline so k=0 matches eval_baseline.sh.

- Uses the 20-adverb cycle from Section 4.2 (arXiv:2611.38676) with deterministic
  rotation across (task_id, init_state_id).
- Resets each (task_id, init_state_id) to the identical physics state for every k.
- Logs all outcomes (pass & fail) to CSV for paired metrics and resumability.
- Saves .mp4 videos ONLY for failed episodes (success == 0).
"""
import argparse
import csv
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from libero.libero import benchmark
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.utils import (
    close_envs,
    prepare_canonical_observation,
    preprocess_observation,
)
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor import (
    policy_output_to_transition,
    transition_to_policy_action,
)
from lerobot.sim.integrations.libero import canonical_observation
from lerobot.utils.constants import ACTION

# Fixed 20-adverb cycle from Section 4.2 (arXiv:2611.38676)
ADVERB_CYCLE = [
    "perhaps", "otherwise", "certainly", "usually", "rather",
    "somewhat", "eventually", "briefly", "apparently", "indeed",
    "thereby", "likewise", "moreover", "namely", "hence",
    "besides", "altogether", "instead", "presumably", "meanwhile",
]

DEFAULT_RUNS = [
    f"smolvla_libero_obj_s{s}_d{d}"
    for s in (42, 43, 44)
    for d in ("10", "25", "all")
]

DEFAULT_RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}

FIELDNAMES = [
    "run_name", "seed", "data_size", "task_id", "init_state_id",
    "k", "suffix", "prompt", "success", "steps", "elapsed_s", "video_path",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    p.add_argument("--k_values", nargs="+", type=int, default=[0, 1, 2, 4])
    p.add_argument("--n_episodes", type=int, default=10, help="init_states per task (max 50)")
    p.add_argument("--max_steps", type=int, default=280)
    p.add_argument("--n_action_steps", type=int, default=10)
    p.add_argument("--n_dummy_steps", type=int, default=10, help="settle steps after set_init_state")
    p.add_argument("--obs_res", type=int, default=360)
    p.add_argument("--checkpoint_step", type=str, default="020000")
    p.add_argument("--out_csv", type=str, default="eval_logs/paired/results.csv")
    p.add_argument("--fail_video_dir", type=str, default="eval_logs/paired/fail_videos")
    p.add_argument("--video_fps", type=int, default=20)
    p.add_argument("--no_save_fail_videos", action="store_true")
    return p.parse_args()


def load_completed(csv_path: Path) -> set[tuple[str, int, int, int]]:
    done = set()
    if csv_path.exists():
        with csv_path.open("r", newline="") as f:
            for row in csv.DictReader(f):
                done.add((row["run_name"], int(row["task_id"]), int(row["init_state_id"]), int(row["k"])))
    return done


def build_prompt(
    base_instruction: str,
    k: int,
    task_id: int,
    ep: int,
    n_episodes: int,
) -> tuple[str, str]:
    if k == 0:
        return "", base_instruction
    n = len(ADVERB_CYCLE)
    start = (task_id * n_episodes + ep) % n
    words = [ADVERB_CYCLE[(start + j) % n] for j in range(k)]
    suffix = " ".join(words)
    return suffix, f"{base_instruction} {suffix}"


def _extract_frame(raw_obs: dict) -> np.ndarray | None:
    """Pull an HWC uint8 agentview frame for fail-only video saving."""
    if not isinstance(raw_obs, dict):
        return None
    for key in ("observation.images.image", "observation.images.camera1"):
        if key in raw_obs:
            arr = np.asarray(raw_obs[key])
            if arr.ndim == 4:
                arr = arr[0]
            if arr.shape[0] == 3 and arr.ndim == 3:
                arr = arr.transpose(1, 2, 0)
            return np.ascontiguousarray(arr)
    pixels = raw_obs.get("pixels")
    if isinstance(pixels, dict):
        for key in ("image", "agentview_image"):
            if key in pixels:
                arr = np.asarray(pixels[key])
                if arr.ndim == 4:
                    arr = arr[0]
                return np.ascontiguousarray(arr[::-1, ::-1])
    return None


def _batchify_obs(single_obs: dict) -> dict:
    """Add batch dim=1 to leaf numpy arrays inside nested dict."""
    out = {}
    for k, v in single_obs.items():
        if isinstance(v, dict):
            out[k] = _batchify_obs(v)
        elif isinstance(v, np.ndarray):
            out[k] = v[None, ...]
        else:
            out[k] = v
    return out


def reset_to_init_state(vec_env, init_state: np.ndarray, n_dummy: int) -> dict:
    """Reset the single SyncVectorEnv sub-env to the exact physics init_state."""
    raw_obs, _ = vec_env.reset()
    sub_env = (vec_env.envs if hasattr(vec_env, "envs") else vec_env._envs)[0]
    sub_env._env.set_init_state(init_state)
    dummy_action = np.zeros(7, dtype=np.float32)
    sim_raw = None
    for _ in range(n_dummy):
        sim_raw, _, _, _ = sub_env._env.step(dummy_action)
    if sim_raw is not None:
        return _batchify_obs(canonical_observation(sub_env._format_raw_obs(sim_raw)))
    return raw_obs


def run_episode(
    vec_env,
    prepare_observation,
    env_preprocessor,
    env_postprocessor,
    policy,
    preprocessor,
    postprocessor,
    init_state: np.ndarray,
    prompt: str,
    max_steps: int,
    n_dummy: int,
    record_frames: bool,
):
    observation = reset_to_init_state(vec_env, init_state, n_dummy)
    policy.reset()
    t0 = time.time()
    success = 0
    steps = 0
    frames = []

    while steps < max_steps:
        if record_frames:
            frame = _extract_frame(observation)
            if frame is not None:
                frames.append(frame)

        obs_t = prepare_observation(observation)
        obs_t["task"] = [prompt]
        obs_t = env_preprocessor(obs_t)
        obs_t = preprocessor(obs_t)

        with torch.inference_mode():
            action = transition_to_policy_action(
                policy_output_to_transition(policy.select_action(obs_t))
            )

        action = postprocessor(action)
        action_transition = env_postprocessor({ACTION: action})
        action_numpy = action_transition[ACTION].to("cpu").numpy()
        assert action_numpy.ndim == 2, f"Expected (batch, action_dim), got {action_numpy.shape}"

        observation, reward, terminated, truncated, info = vec_env.step(action_numpy)
        steps += 1

        is_success = False
        if isinstance(info, dict) and "is_success" in info:
            val = info["is_success"]
            is_success = bool(val[0]) if hasattr(val, "__len__") else bool(val)
        elif isinstance(info, dict) and "final_info" in info:
            fi = info["final_info"]
            if isinstance(fi, dict) and "is_success" in fi:
                val = fi["is_success"]
                is_success = bool(val[0]) if hasattr(val, "__len__") else bool(val)

        if is_success:
            success = 1
            break
        if bool(np.any(terminated)) or bool(np.any(truncated)):
            break

    return success, steps, time.time() - t0, frames


def main():
    args = parse_args()
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    save_videos = not args.no_save_fail_videos
    fail_root = Path(args.fail_video_dir)
    if save_videos:
        fail_root.mkdir(parents=True, exist_ok=True)

    completed = load_completed(out_csv)

    write_header = not out_csv.exists()
    csv_f = out_csv.open("a", newline="")
    writer = csv.DictWriter(csv_f, fieldnames=FIELDNAMES)
    if write_header:
        writer.writeheader()
        csv_f.flush()

    task_suite = benchmark.get_benchmark_dict()["libero_object"]()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env_cfg = LiberoEnvConfig(
        task="libero_object",
        camera_name="agentview_image,robot0_eye_in_hand_image",
        control_mode="relative",
        disable_env_checker=True,
        fps=20,
        hard_reset=True,
        init_states=True,
        obs_type="pixels_agent_pos",
        observation_height=args.obs_res,
        observation_width=args.obs_res,
        render_mode="rgb_array",
    )

    for run_name in args.runs:
        parts = run_name.split("_")
        seed = parts[-2].lstrip("s")
        data_size = parts[-1].lstrip("d")
        model_dir = f"outputs/{run_name}/checkpoints/{args.checkpoint_step}/pretrained_model"

        print(f"\n[MODEL] Loading {run_name} from {model_dir}")
        policy = SmolVLAPolicy.from_pretrained(model_dir).to(device)
        policy.config.n_action_steps = args.n_action_steps
        policy.eval()

        envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
        env_preprocessor, env_postprocessor = make_env_pre_post_processors(
            env_cfg=env_cfg, policy_cfg=policy.config
        )
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy.config,
            pretrained_path=model_dir,
            preprocessor_overrides={
                "rename_observations_processor": {"rename_map": DEFAULT_RENAME_MAP}
            },
        )

        try:
            task_envs = envs["libero_object"]
            for task_id in sorted(task_envs.keys()):
                pending = [
                    (ep, k)
                    for ep in range(args.n_episodes)
                    for k in args.k_values
                    if (run_name, task_id, ep, k) not in completed
                ]
                if not pending:
                    continue

                vec_env = task_envs[task_id]
                prepare_observation = (
                    prepare_canonical_observation
                    if vec_env.metadata.get("canonical_observations", False)
                    else preprocess_observation
                )
                base_instruction = task_suite.get_task(task_id).language
                init_states = task_suite.get_task_init_states(task_id)

                for ep, k in pending:
                    suffix, prompt = build_prompt(base_instruction, k, task_id, ep, args.n_episodes)
                    success, steps, elapsed, frames = run_episode(
                        vec_env,
                        prepare_observation,
                        env_preprocessor,
                        env_postprocessor,
                        policy,
                        preprocessor,
                        postprocessor,
                        init_states[ep],
                        prompt,
                        args.max_steps,
                        args.n_dummy_steps,
                        record_frames=save_videos,
                    )

                    video_path = ""
                    if save_videos and success == 0 and frames:
                        vid_dir = fail_root / run_name
                        vid_dir.mkdir(parents=True, exist_ok=True)
                        vp = vid_dir / f"t{task_id}_ep{ep}_k{k}.mp4"
                        imageio.mimsave(str(vp), frames, fps=args.video_fps)
                        video_path = str(vp)

                    frames.clear()

                    writer.writerow({
                        "run_name": run_name,
                        "seed": seed,
                        "data_size": data_size,
                        "task_id": task_id,
                        "init_state_id": ep,
                        "k": k,
                        "suffix": suffix,
                        "prompt": prompt,
                        "success": success,
                        "steps": steps,
                        "elapsed_s": round(elapsed, 2),
                        "video_path": video_path,
                    })
                    csv_f.flush()
                    completed.add((run_name, task_id, ep, k))
                    tag = "OK" if success else ("FAIL (vid saved)" if video_path else "FAIL")
                    print(f"  {run_name} | t{task_id} ep{ep} k={k} [{suffix or 'orig'}]: {tag} ({steps} steps, {elapsed:.1f}s)")
        finally:
            close_envs(envs)
            del policy
            torch.cuda.empty_cache()

    csv_f.close()
    print(f"\n[DONE] Paired results written to {out_csv}")


if __name__ == "__main__":
    main()