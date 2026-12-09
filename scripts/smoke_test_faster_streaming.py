"""End-to-end smoke test for SLA + FASTER async and streaming WebSocket inference on real G1 v3.0 data."""

import argparse
import json
import pathlib
import time

import numpy as np
from openpi_client import websocket_client_policy

from openpi.training.data_loader import LocalLeRobotV3Dataset


def build_real_obs(dataset_root: str, frame_idx: int, delay: int) -> tuple[dict, np.ndarray]:
    root = pathlib.Path(dataset_root)
    with (root / "meta" / "info.json").open("r", encoding="utf-8") as f:
        info = json.load(f)
    fps = int(info["fps"])
    ds = LocalLeRobotV3Dataset(
        str(root),
        info,
        delta_timestamps={"action": [t / fps for t in range(50)]},
    )
    sample = ds[frame_idx]
    gt_actions = np.asarray(sample["action"], dtype=np.float32)  # (50, 16)
    obs = {
        "images": {
            "head_right": (np.asarray(sample["observation.images.head_right"]) * 255).clip(0, 255).astype(np.uint8),
            "left_arm": (np.asarray(sample["observation.images.left_arm"]) * 255).clip(0, 255).astype(np.uint8),
            "right_arm": (np.asarray(sample["observation.images.right_arm"]) * 255).clip(0, 255).astype(np.uint8),
        },
        "state": np.asarray(sample["observation.state"], dtype=np.float32),
        "prompt": str(sample["task"]),
    }
    if delay > 0:
        obs["delay"] = np.int32(delay)
        obs["action_prefix"] = gt_actions[:delay].copy()
    return obs, gt_actions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dataset", default="/mnt/data3/jiangxirui/datasets/processed/parcel_gapping_lerobot_v3_rel50")
    parser.add_argument("--frame-idx", type=int, default=100)
    parser.add_argument("--delay", type=int, default=2)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()

    obs, gt_actions = build_real_obs(args.dataset, args.frame_idx, args.delay)
    client = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)

    ttfa_list: list[float] = []
    total_list: list[float] = []
    last_actions = None
    partial_counts: list[int] = []

    for run_idx in range(args.warmup + args.runs):
        t0 = time.monotonic()
        first_action_ms = None
        partials = []

        if args.streaming:
            def on_ready(actions_chunk):
                nonlocal first_action_ms
                if first_action_ms is None:
                    first_action_ms = (time.monotonic() - t0) * 1000.0
                partials.append(np.asarray(actions_chunk))

            resp = client.infer_streaming(obs, on_actions_ready=on_ready)
        else:
            resp = client.infer(obs)

        total_ms = (time.monotonic() - t0) * 1000.0
        actions = np.asarray(resp["actions"], dtype=np.float32)
        last_actions = actions

        if args.streaming:
            assert first_action_ms is not None, "Streaming server emitted no partial actions!"
            streamed_actions = np.concatenate(partials, axis=0)
            streamed_count = int(streamed_actions.shape[0])
            expected_horizon = min(50, args.delay + streamed_count)
            assert actions.shape in (
                (expected_horizon, 16),
                (50, 16),
            ), f"Unexpected action shape: {actions.shape} (expected ({expected_horizon}, 16) or (50, 16))"
            assert resp.get("valid_action_horizon") == actions.shape[0], (
                f"valid_action_horizon ({resp.get('valid_action_horizon')}) != actions.shape[0] ({actions.shape[0]})"
            )
            assert np.allclose(
                actions[args.delay : args.delay + streamed_count],
                streamed_actions,
                atol=1e-4,
            ), "Streamed partial actions do not match final actions slice!"
        else:
            assert actions.shape == (50, 16), f"Unexpected action shape: {actions.shape}"
        assert np.isfinite(actions).all(), "Predicted actions contain NaN or Inf!"

        if args.delay > 0:
            prefix_err = float(np.max(np.abs(actions[: args.delay] - gt_actions[: args.delay])))
            assert prefix_err < 1e-4, f"Prefix mismatch: max abs diff={prefix_err}"

        if run_idx >= args.warmup:
            total_list.append(total_ms)
            if args.streaming:
                ttfa_list.append(first_action_ms)
                partial_counts.append(streamed_count)

    mode = "STREAMING (HAS)" if args.streaming else "ASYNC (HAS)"
    print(f"=== {mode} SMOKE TEST PASSED ===")
    print(f"Action shape: {last_actions.shape}, finite: True, delay={args.delay}")
    if args.delay > 0:
        prefix_err = float(np.max(np.abs(last_actions[: args.delay] - gt_actions[: args.delay])))
        print(f"Prefix alignment max_abs_err: {prefix_err:.6e}")
    print(f"Total round-trip latency (ms): mean={np.mean(total_list):.2f}, min={np.min(total_list):.2f}, max={np.max(total_list):.2f}")
    if args.streaming:
        print(f"TTFA (ms): mean={np.mean(ttfa_list):.2f}, min={np.min(ttfa_list):.2f}, max={np.max(ttfa_list):.2f}")
        print(f"Streamed actions emitted per call: {partial_counts}")


if __name__ == "__main__":
    main()
