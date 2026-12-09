#!/usr/bin/env python3
"""Galbot One G1 30 Hz async / streaming real-robot inference client for SLA + FASTER.

Implements:
  1. `FASTERAsyncActionController`: pure Python/NumPy asynchronous & progressive-streaming
     action controller adhering strictly to the SLA + FASTER coordinate-space contract:
       - Cold start (`len(queue) == 0`): sends `{"images", "state": s_t, "prompt"}` (omits
         `delay` and `action_prefix`), unblocks on the first streaming `partial` chunk (TTFA).
       - Steady-state (`len(queue) <= delay` and no request in flight): captures CURRENT raw
         sensor state `s_t` (never rolled-forward `a_{t+d-1}`), `d = min(len(queue), max_delay)`,
         and `action_prefix = [a_t .. a_{t+d-1}]` in raw unnormalized absolute coordinates, with
         handover at `t + d`.
  2. `GalbotG1Adapter` (lazy-imports `galbot_sdk.g1` only when not mocking) and
     `MockGalbotG1Adapter` with:
       - RGB camera decoding (`cv2.imdecode` + mandatory `BGR -> RGB` conversion) and optional
         client-side 224x224 letterbox padding (28px top/bottom black pad for 640x480).
       - 16-DOF left-first state `[left_arm(7), left_gripper(1), right_arm(7), right_gripper(1)]`
         with gripper meters <-> `[0..100]` scaling.
       - Non-blocking 30 Hz arm streaming (`set_joint_commands`), 2mm gripper deadband
         (`set_gripper_command(..., is_blocking=False)`), first-command jump guard, per-tick
         velocity clamp, soft joint limits, and graceful `finally` shutdown.
  3. Built-in `--self-test` unit suite (plus `--self-test --live-ws` 25-tick closed-loop
     mock-robot rollout against a live WebSocket server).
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import logging
import os
import signal
import sys
import threading
import time
from typing import Any, Callable, Protocol

import cv2
import numpy as np

logger = logging.getLogger("infer_g1_faster_async")

EXPECTED_CAMERAS: tuple[str, ...] = ("head_right", "left_arm", "right_arm")
ACTION_DIM: int = 16
LEFT_ARM_SLICE = slice(0, 7)
LEFT_GRIPPER_IDX = 7
RIGHT_ARM_SLICE = slice(8, 15)
RIGHT_GRIPPER_IDX = 15
LEFT_ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"left_arm_joint{i}" for i in range(1, 8))
RIGHT_ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"right_arm_joint{i}" for i in range(1, 8))
ARM_JOINT_NAMES: list[str] = list(LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES)


# ---------------------------------------------------------------------------
# Pure image & gripper conversion utilities
# ---------------------------------------------------------------------------


def decode_compressed_rgb(compressed_image: dict[str, Any] | bytes | bytearray | np.ndarray) -> np.ndarray:
    """Decode a compressed camera frame to HxWx3 uint8 RGB.

    Fixes the GalbotSDK `get_camera_data.py` example bug where `cv2.imdecode`
    returns BGR without converting to RGB.
    """
    if isinstance(compressed_image, dict):
        if "data" not in compressed_image:
            raise ValueError(f"Compressed image dict missing 'data' key: {list(compressed_image.keys())}")
        raw_bytes = compressed_image["data"]
    else:
        raw_bytes = compressed_image

    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("cv2.imdecode failed to decode compressed camera image")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def letterbox_rgb(img_rgb: np.ndarray, size: int = 224) -> np.ndarray:
    """Letterbox-resize an HxWx3 uint8 RGB image to `(size, size, 3)` with black padding.

    Matches `convert_mcap_to_internvla_lerobot_v3.py`:
      - For 640x480 -> 224x224: resizes to 224x168 with `cv2.INTER_LINEAR` and pads
        28px black bars on top and bottom.
    """
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {img_rgb.shape}")
    h, w = img_rgb.shape[:2]
    if h == size and w == size:
        return np.array(img_rgb, dtype=np.uint8, copy=True)

    scale = min(size / float(w), size / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    pad_top = (size - new_h) // 2
    pad_left = (size - new_w) // 2
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized
    return canvas


def gripper_m_to_dataset(width_m: float, gripper_min_m: float = 0.0, gripper_max_m: float = 0.10) -> float:
    """Convert gripper width in meters to dataset `[0..100]` scale (clamped to `[0.0, 115.0]`)."""
    if gripper_max_m <= gripper_min_m:
        raise ValueError(f"gripper_max_m ({gripper_max_m}) must be > gripper_min_m ({gripper_min_m})")
    scaled = (float(width_m) - gripper_min_m) / (gripper_max_m - gripper_min_m) * 100.0
    return float(np.clip(scaled, 0.0, 115.0))


def dataset_to_gripper_m(value_ds: float, gripper_min_m: float = 0.0, gripper_max_m: float = 0.10) -> float:
    """Convert dataset `[0..100]` gripper value to meters (clamped to `[gripper_min_m, gripper_max_m]`)."""
    if gripper_max_m <= gripper_min_m:
        raise ValueError(f"gripper_max_m ({gripper_max_m}) must be > gripper_min_m ({gripper_min_m})")
    width_m = gripper_min_m + (float(value_ds) / 100.0) * (gripper_max_m - gripper_min_m)
    return float(np.clip(width_m, gripper_min_m, gripper_max_m))


def extract_arm_14(vec16: np.ndarray) -> np.ndarray:
    """Extract 14-DOF `[left_arm(7), right_arm(7)]` from 16-DOF G1 state/action."""
    v = np.asarray(vec16, dtype=np.float32)
    return np.concatenate([v[LEFT_ARM_SLICE], v[RIGHT_ARM_SLICE]], axis=0)


# ---------------------------------------------------------------------------
# Policy client protocol
# ---------------------------------------------------------------------------


class PolicyClientProtocol(Protocol):
    def infer(self, obs: dict[str, Any]) -> dict[str, Any]: ...

    def infer_streaming(
        self, obs: dict[str, Any], *, on_actions_ready: Callable[[np.ndarray], None] | None = None
    ) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# FASTER Async / Streaming Action Controller
# ---------------------------------------------------------------------------


class FASTERAsyncActionController:
    """Pure Python/NumPy 30 Hz async & progressive-streaming controller for SLA + FASTER."""

    def __init__(
        self,
        client: PolicyClientProtocol,
        *,
        fps: float = 30.0,
        action_horizon: int = 50,
        max_delay: int = 10,
        delay: int = 3,
        exec_horizon: int = 8,
        early_stop_actions: int | None = 8,
        streaming: bool = True,
        infer_timeout_s: float = 0.5,
    ) -> None:
        if fps <= 0:
            raise ValueError(f"fps must be > 0, got {fps}")
        if infer_timeout_s <= 0:
            raise ValueError(f"infer_timeout_s must be > 0, got {infer_timeout_s}")
        if not (0 <= delay <= max_delay < action_horizon):
            raise ValueError(
                f"Invariant violated: 0 <= delay ({delay}) <= max_delay ({max_delay}) "
                f"< action_horizon ({action_horizon})"
            )
        if not (max(1, delay) <= exec_horizon <= action_horizon - delay):
            raise ValueError(
                f"Invariant violated: max(1, delay) ({max(1, delay)}) <= exec_horizon ({exec_horizon}) "
                f"<= action_horizon - delay ({action_horizon - delay})"
            )
        if streaming and early_stop_actions is not None:
            if not (delay <= exec_horizon <= early_stop_actions):
                raise ValueError(
                    f"Invariant violated (streaming): delay ({delay}) <= exec_horizon ({exec_horizon}) "
                    f"<= early_stop_actions ({early_stop_actions})"
                )

        self.client = client
        self.fps = float(fps)
        self.action_horizon = int(action_horizon)
        self.max_delay = int(max_delay)
        self.delay = int(delay)
        self.exec_horizon = int(exec_horizon)
        self.early_stop_actions = None if early_stop_actions is None else int(early_stop_actions)
        self.streaming = bool(streaming)
        self.infer_timeout_s = float(infer_timeout_s)

        self._cond = threading.Condition()
        self._queue: collections.deque[np.ndarray] = collections.deque()
        self._step: int = 0
        self._in_flight: bool = False
        self._in_flight_start: float | None = None
        self._worker_thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._request_seq: int = 0

        # Telemetry
        self.num_requests: int = 0
        self.num_overruns: int = 0
        self.ttfa_ms_history: list[float] = []
        self.total_infer_ms_history: list[float] = []
        self.last_server_timing: dict[str, Any] = {}

    @property
    def step(self) -> int:
        with self._cond:
            return self._step

    @property
    def queue_len(self) -> int:
        with self._cond:
            return len(self._queue)

    @property
    def in_flight(self) -> bool:
        with self._cond:
            return self._in_flight

    def _build_obs_and_launch_locked(
        self,
        images_rgb: dict[str, np.ndarray],
        raw_state_16: np.ndarray,
        prompt: str,
        *,
        cold_start: bool,
    ) -> None:
        """Must be called while holding `self._cond`."""
        imgs_copy = {k: np.array(v, dtype=np.uint8, copy=True) for k, v in images_rgb.items()}
        state_copy = np.asarray(raw_state_16, dtype=np.float32).copy()
        if state_copy.shape != (ACTION_DIM,):
            raise ValueError(f"Expected raw state shape ({ACTION_DIM},), got {state_copy.shape}")

        obs: dict[str, Any] = {
            "images": imgs_copy,
            "state": state_copy,
            "prompt": prompt,
        }

        if cold_start:
            d = 0
            handover_step = self._step
        else:
            d = min(len(self._queue), self.max_delay)
            handover_step = self._step + d
            if d > 0:
                prefix_list = list(self._queue)[:d]
                action_prefix = np.stack(prefix_list, axis=0).astype(np.float32, copy=True)
                obs["delay"] = np.int32(d)
                obs["action_prefix"] = action_prefix

        self._request_seq += 1
        req_id = self._request_seq
        self._in_flight = True
        self._in_flight_start = time.monotonic()
        self.num_requests += 1

        t = threading.Thread(
            target=self._infer_worker,
            args=(req_id, obs, d, handover_step, self._in_flight_start),
            name=f"faster-infer-{req_id}",
            daemon=True,
        )
        self._worker_thread = t
        t.start()

    def _ingest_chunk_locked(
        self,
        chunk: np.ndarray,
        *,
        handover_step: int,
        state: dict[str, Any],
    ) -> None:
        """Ingest newly ready action chunk `(k, 16)` under `self._cond`."""
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] < ACTION_DIM:
            raise ValueError(f"Unexpected action chunk shape {arr.shape}; expected (k, >={ACTION_DIM})")
        arr = arr[:, :ACTION_DIM]
        if not np.isfinite(arr).all():
            raise ValueError("Policy returned non-finite (NaN/Inf) actions")

        if not state["first_chunk_handled"]:
            state["first_chunk_handled"] = True
            if self._step <= handover_step:
                keep = handover_step - self._step
                if len(self._queue) > keep:
                    kept = list(self._queue)[:keep]
                    self._queue = collections.deque(kept)
                state["overdue_remaining"] = 0
            else:
                overdue = self._step - handover_step
                self._queue.clear()
                state["overdue_remaining"] = overdue
                self.num_overruns += 1
                logger.warning(
                    "Inference overrun (step=%d > handover_step=%d, overdue=%d): clearing queue and skipping %d actions",
                    self._step,
                    handover_step,
                    overdue,
                    overdue,
                )

        if state["overdue_remaining"] > 0 and arr.shape[0] > 0:
            skip = min(state["overdue_remaining"], arr.shape[0])
            arr = arr[skip:]
            state["overdue_remaining"] -= skip
            state["received_count"] += skip

        remaining = self.exec_horizon - state["received_count"]
        if remaining > 0 and arr.shape[0] > 0:
            take = min(remaining, arr.shape[0])
            for i in range(take):
                self._queue.append(arr[i].copy())
            state["received_count"] += take

        self._cond.notify_all()

    def _infer_worker(
        self,
        req_id: int,
        obs: dict[str, Any],
        d: int,
        handover_step: int,
        t0: float,
    ) -> None:
        chunk_state: dict[str, Any] = {
            "first_chunk_handled": False,
            "overdue_remaining": 0,
            "received_count": 0,
            "ttfa_recorded": False,
        }
        try:
            if self.streaming:

                def on_actions_ready(ready_actions: np.ndarray) -> None:
                    now = time.monotonic()
                    with self._cond:
                        if not chunk_state["ttfa_recorded"]:
                            chunk_state["ttfa_recorded"] = True
                            self.ttfa_ms_history.append((now - t0) * 1000.0)
                        self._ingest_chunk_locked(
                            ready_actions,
                            handover_step=handover_step,
                            state=chunk_state,
                        )

                resp = self.client.infer_streaming(obs, on_actions_ready=on_actions_ready)
                total_ms = (time.monotonic() - t0) * 1000.0
                with self._cond:
                    if not chunk_state["first_chunk_handled"] and "actions" in resp:
                        logger.warning(
                            "Streaming request #%d received no partial chunks before final; falling back to final slice",
                            req_id,
                        )
                        actions = np.asarray(resp["actions"], dtype=np.float32)
                        sliced = actions[d : d + self.exec_horizon, :ACTION_DIM]
                        self._ingest_chunk_locked(sliced, handover_step=handover_step, state=chunk_state)
                    self.total_infer_ms_history.append(total_ms)
                    if isinstance(resp, dict) and "server_timing" in resp:
                        self.last_server_timing = dict(resp["server_timing"])
            else:
                resp = self.client.infer(obs)
                now = time.monotonic()
                total_ms = (now - t0) * 1000.0
                actions = np.asarray(resp["actions"], dtype=np.float32)
                if actions.ndim != 2 or actions.shape[0] < d + self.exec_horizon:
                    raise ValueError(
                        f"Non-streaming infer returned shape {actions.shape}, need at least "
                        f"({d + self.exec_horizon}, {ACTION_DIM})"
                    )
                # Strictly slice [d : d + exec_horizon] (never touch indices >= d + early_stop_actions)
                sliced = actions[d : d + self.exec_horizon, :ACTION_DIM]
                with self._cond:
                    self.ttfa_ms_history.append(total_ms)
                    self.total_infer_ms_history.append(total_ms)
                    if isinstance(resp, dict) and "server_timing" in resp:
                        self.last_server_timing = dict(resp["server_timing"])
                    self._ingest_chunk_locked(sliced, handover_step=handover_step, state=chunk_state)
        except BaseException as exc:  # noqa: BLE001
            with self._cond:
                self._error = exc
                self._cond.notify_all()
        finally:
            with self._cond:
                self._in_flight = False
                self._in_flight_start = None
                self._cond.notify_all()

    def get_action(
        self,
        images_rgb: dict[str, np.ndarray],
        raw_state_16: np.ndarray,
        prompt: str,
    ) -> np.ndarray:
        """Control-tick entry point at tick `t` BEFORE popping `a_t`.

        Triggers cold-start or async steady-state inference when appropriate, enforces
        the inference watchdog, and returns the next 16-DOF raw absolute action `a_t`.
        """
        with self._cond:
            if self._error is not None:
                raise RuntimeError(f"Background inference worker failed: {self._error}") from self._error

            if self._in_flight and self._in_flight_start is not None:
                elapsed = time.monotonic() - self._in_flight_start
                if elapsed > self.infer_timeout_s:
                    raise TimeoutError(
                        f"Inference watchdog timeout after {elapsed:.3f}s (limit={self.infer_timeout_s:.3f}s)"
                    )

            # Trigger BEFORE popping a_t
            if not self._in_flight:
                if len(self._queue) == 0:
                    self._build_obs_and_launch_locked(images_rgb, raw_state_16, prompt, cold_start=True)
                elif len(self._queue) <= self.delay:
                    self._build_obs_and_launch_locked(images_rgb, raw_state_16, prompt, cold_start=False)

            # Wait if queue is currently empty (cold start or severe overrun)
            while len(self._queue) == 0:
                if self._error is not None:
                    raise RuntimeError(f"Background inference worker failed: {self._error}") from self._error
                if not self._in_flight:
                    # Edge case: overrun skipped all actions of previous request -> launch fresh cold start
                    self._build_obs_and_launch_locked(images_rgb, raw_state_16, prompt, cold_start=True)
                assert self._in_flight_start is not None
                elapsed = time.monotonic() - self._in_flight_start
                remaining_wait = self.infer_timeout_s - elapsed
                if remaining_wait <= 0.0:
                    raise TimeoutError(
                        f"Inference watchdog timeout after {elapsed:.3f}s (limit={self.infer_timeout_s:.3f}s)"
                    )
                self._cond.wait(timeout=remaining_wait)

            action = self._queue.popleft()
            self._step += 1
            return action

    def wait_idle(self, timeout_s: float = 2.0) -> None:
        """Wait for any in-flight worker thread to finish (for clean shutdown/testing)."""
        with self._cond:
            t = self._worker_thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout_s)


# ---------------------------------------------------------------------------
# Safety guard (pure NumPy, shared by real and mock adapters)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class SafetyConfig:
    fps: float = 30.0
    max_first_delta_rad: float = 0.25
    auto_approach_start: bool = False
    approach_speed_rad_s: float = 0.25
    max_joint_vel_rad_s: float = 1.5
    max_tracking_lead_rad: float = 0.25
    max_tracking_stall_ticks: int = 15
    abort_on_tracking_stall: bool = True
    joint_min_rad: float = -2.60
    joint_max_rad: float = 2.60
    gripper_min_m: float = 0.0
    gripper_max_m: float = 0.10
    gripper_deadband_m: float = 0.002


class ActionSafetyGuard:
    """Enforces first-command jump guard, per-tick velocity clamp, tracking-lead guard, soft limits, and gripper deadband."""

    def __init__(self, cfg: SafetyConfig) -> None:
        self.cfg = cfg
        self.max_step_rad = cfg.max_joint_vel_rad_s / cfg.fps
        self._first_cmd_checked = False
        self._last_cmd_arm_14: np.ndarray | None = None
        self._last_sent_left_gripper_m: float | None = None
        self._last_sent_right_gripper_m: float | None = None
        self._stall_anchor_arm_14: np.ndarray | None = None
        self._stall_ticks: int = 0
        self.last_tracking_lead_rad: float = 0.0
        self.last_lead_clamped: bool = False

    def reset(self) -> None:
        self._first_cmd_checked = False
        self._last_cmd_arm_14 = None
        self._last_sent_left_gripper_m = None
        self._last_sent_right_gripper_m = None
        self._stall_anchor_arm_14 = None
        self._stall_ticks = 0
        self.last_tracking_lead_rad = 0.0
        self.last_lead_clamped = False

    def process_command(
        self,
        raw_action_16: np.ndarray,
        current_state_16: np.ndarray,
        *,
        approach_fn: Callable[[np.ndarray], None] | None = None,
    ) -> tuple[np.ndarray, float | None, float | None]:
        """Validate and clamp a 16-DOF policy action.

        Returns:
            `(arm_14_rad, left_gripper_m_or_None, right_gripper_m_or_None)`
            where gripper values are `None` if suppressed by the 2mm deadband.
        """
        action = np.asarray(raw_action_16, dtype=np.float32)
        state = np.asarray(current_state_16, dtype=np.float32)
        if not np.isfinite(action).all():
            raise RuntimeError("Safety abort: action contains NaN/Inf")

        target_arm = extract_arm_14(action)
        current_arm = extract_arm_14(state)

        # Soft joint position limits
        target_arm = np.clip(target_arm, self.cfg.joint_min_rad, self.cfg.joint_max_rad)

        # First-command jump guard
        if not self._first_cmd_checked:
            max_delta = float(np.max(np.abs(target_arm - current_arm)))
            if max_delta > self.cfg.max_first_delta_rad:
                if self.cfg.auto_approach_start:
                    logger.warning(
                        "First command delta %.4f rad > limit %.4f rad; smoothly approaching start pose at %.2f rad/s",
                        max_delta,
                        self.cfg.max_first_delta_rad,
                        self.cfg.approach_speed_rad_s,
                    )
                    if approach_fn is not None:
                        approach_fn(target_arm)
                    self._last_cmd_arm_14 = target_arm.copy()
                    self._first_cmd_checked = True
                else:
                    raise RuntimeError(
                        f"Safety abort: first command jump {max_delta:.4f} rad exceeds "
                        f"--max-first-delta-rad={self.cfg.max_first_delta_rad:.4f} rad "
                        f"(pass --auto-approach-start to smoothly approach)."
                    )
            else:
                self._last_cmd_arm_14 = current_arm.copy()
                self._first_cmd_checked = True

        # Per-tick velocity clamp relative to last commanded arm pose
        assert self._last_cmd_arm_14 is not None
        delta = np.clip(target_arm - self._last_cmd_arm_14, -self.max_step_rad, self.max_step_rad)
        clamped_arm = np.clip(
            self._last_cmd_arm_14 + delta,
            self.cfg.joint_min_rad,
            self.cfg.joint_max_rad,
        ).astype(np.float32)

        # Real-time tracking-lead guard: prevent open-loop command runaway far ahead of physical joints
        lead_before_clamp = float(np.max(np.abs(clamped_arm - current_arm)))
        self.last_lead_clamped = False
        if self.cfg.max_tracking_lead_rad > 0.0:
            if lead_before_clamp > self.cfg.max_tracking_lead_rad:
                self.last_lead_clamped = True
                if self._stall_anchor_arm_14 is None:
                    self._stall_anchor_arm_14 = current_arm.copy()
                    self._stall_ticks = 1
                else:
                    moved = float(np.max(np.abs(current_arm - self._stall_anchor_arm_14)))
                    if moved < 0.005:
                        self._stall_ticks += 1
                    else:
                        self._stall_anchor_arm_14 = current_arm.copy()
                        self._stall_ticks = 1
                if (
                    self.cfg.abort_on_tracking_stall
                    and self.cfg.max_tracking_stall_ticks > 0
                    and self._stall_ticks >= self.cfg.max_tracking_stall_ticks
                ):
                    raise RuntimeError(
                        f"Safety abort: arm failed to follow commands for {self._stall_ticks} consecutive ticks "
                        f"(lead={lead_before_clamp:.4f} rad > limit={self.cfg.max_tracking_lead_rad:.4f} rad, "
                        f"physical motion < 0.005 rad). Check controller status / E-stop."
                    )
                clamped_arm = np.clip(
                    clamped_arm,
                    current_arm - self.cfg.max_tracking_lead_rad,
                    current_arm + self.cfg.max_tracking_lead_rad,
                ).astype(np.float32)
                clamped_arm = np.clip(clamped_arm, self.cfg.joint_min_rad, self.cfg.joint_max_rad).astype(np.float32)
            else:
                self._stall_anchor_arm_14 = None
                self._stall_ticks = 0

        self.last_tracking_lead_rad = float(np.max(np.abs(clamped_arm - current_arm)))
        self._last_cmd_arm_14 = clamped_arm.copy()

        # Gripper conversion & 2mm deadband
        left_m = dataset_to_gripper_m(
            float(action[LEFT_GRIPPER_IDX]),
            self.cfg.gripper_min_m,
            self.cfg.gripper_max_m,
        )
        right_m = dataset_to_gripper_m(
            float(action[RIGHT_GRIPPER_IDX]),
            self.cfg.gripper_min_m,
            self.cfg.gripper_max_m,
        )

        send_left: float | None = None
        if (
            self._last_sent_left_gripper_m is None
            or abs(left_m - self._last_sent_left_gripper_m) >= self.cfg.gripper_deadband_m
        ):
            send_left = left_m
            self._last_sent_left_gripper_m = left_m

        send_right: float | None = None
        if (
            self._last_sent_right_gripper_m is None
            or abs(right_m - self._last_sent_right_gripper_m) >= self.cfg.gripper_deadband_m
        ):
            send_right = right_m
            self._last_sent_right_gripper_m = right_m

        return clamped_arm, send_left, send_right


# ---------------------------------------------------------------------------
# Robot Adapters (Real GalbotG1Adapter with lazy SDK import + Mock adapter)
# ---------------------------------------------------------------------------


class BaseRobotAdapter(Protocol):
    def connect(self) -> None: ...

    def is_running(self) -> bool: ...

    def get_observation(self) -> tuple[dict[str, np.ndarray], np.ndarray]: ...

    def send_action(self, action_16: np.ndarray, current_state_16: np.ndarray) -> None: ...

    def close(self) -> None: ...


class GalbotG1Adapter:
    """Real Galbot One G1 robot adapter (lazy-imports `galbot_sdk.g1` on `connect()`)."""

    def __init__(
        self,
        *,
        safety_cfg: SafetyConfig,
        client_letterbox_224: bool = True,
        gripper_velocity_mps: float = 0.08,
        gripper_effort: float = 30.0,
        gripper_path: str = "joint",
        time_from_start_s: float = 0.0,
        start_controller: bool = True,
        dry_run: bool = False,
        init_timeout_s: float = 8.0,
    ) -> None:
        if gripper_path not in ("joint", "cmd"):
            raise ValueError(f"gripper_path must be 'joint' or 'cmd', got {gripper_path!r}")
        self.safety = ActionSafetyGuard(safety_cfg)
        self.client_letterbox_224 = client_letterbox_224
        self.gripper_velocity_mps = float(gripper_velocity_mps)
        self.gripper_effort = float(gripper_effort)
        self.gripper_path = gripper_path
        self.time_from_start_s = float(time_from_start_s)
        self.start_controller = bool(start_controller)
        self.dry_run = bool(dry_run)
        self.init_timeout_s = float(init_timeout_s)

        self._robot: Any = None
        self._SensorType: Any = None
        self._G1JointGroup: Any = None
        self._JointCommand: Any = None
        self._ControlStatus: Any = None
        self._joint_cmds_14: list[Any] = []
        self._connected = False
        self.last_command_record: dict[str, Any] = {}

    def connect(self) -> None:
        from galbot_sdk.g1 import ControlStatus, G1JointGroup, GalbotRobot, JointCommand, SensorType

        self._SensorType = SensorType
        self._G1JointGroup = G1JointGroup
        self._JointCommand = JointCommand
        self._ControlStatus = ControlStatus

        self._robot = GalbotRobot()
        enable_sensor_set = {
            SensorType.HEAD_RIGHT_CAMERA,
            SensorType.LEFT_ARM_CAMERA,
            SensorType.RIGHT_ARM_CAMERA,
        }
        if not self._robot.init(enable_sensor_set):
            raise RuntimeError("GalbotRobot.init() failed")

        self._joint_cmds_14 = [JointCommand() for _ in range(14)]
        self._connected = True

        # Wait until sensors & joint states publish their first valid frame
        deadline = time.monotonic() + self.init_timeout_s
        while time.monotonic() < deadline:
            if not self._robot.is_running():
                raise RuntimeError("GalbotRobot stopped running during initialization")
            try:
                self.get_observation()
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.05)
        else:
            raise TimeoutError(f"Timed out after {self.init_timeout_s:.1f}s waiting for G1 cameras/joint states")

        if self.dry_run:
            logger.info("GalbotG1Adapter initialized in DRY-RUN mode: sensors ready, controller NOT actuated")
            return

        if self.start_controller:
            last_status: Any = None
            for attempt in range(1, 4):
                last_status = self._robot.start_controller("all")
                logger.info("start_controller('all') attempt %d/3 -> %s", attempt, last_status)
                if last_status == self._ControlStatus.SUCCESS:
                    break
                time.sleep(1.0)
            if last_status != self._ControlStatus.SUCCESS:
                raise RuntimeError(
                    f"GalbotRobot.start_controller('all') failed with status {last_status}. "
                    "Check robot enable state and E-stop."
                )

        logger.info(
            "GalbotG1Adapter initialized: 3 cameras + 16-DOF state ready "
            "(time_from_start_s=%.4f, gripper_path=%s)",
            self.time_from_start_s,
            self.gripper_path,
        )

    def is_running(self) -> bool:
        return bool(self._robot is not None and self._robot.is_running())

    def get_observation(self) -> tuple[dict[str, np.ndarray], np.ndarray]:
        assert self._robot is not None
        sensor_map = {
            "head_right": self._SensorType.HEAD_RIGHT_CAMERA,
            "left_arm": self._SensorType.LEFT_ARM_CAMERA,
            "right_arm": self._SensorType.RIGHT_ARM_CAMERA,
        }
        images: dict[str, np.ndarray] = {}
        for cam_key, sensor_enum in sensor_map.items():
            raw = self._robot.get_rgb_data(sensor_enum)
            if not raw:
                raise RuntimeError(f"Camera {cam_key} returned no RGB data")
            rgb = decode_compressed_rgb(raw)
            if self.client_letterbox_224:
                rgb = letterbox_rgb(rgb, size=224)
            images[cam_key] = rgb

        arm_positions = self._robot.get_joint_positions([], ARM_JOINT_NAMES)
        if len(arm_positions) != 14:
            raise RuntimeError(f"Expected 14 arm joint positions, got {len(arm_positions)}")

        left_g = self._robot.get_gripper_state(self._G1JointGroup.left_gripper)
        right_g = self._robot.get_gripper_state(self._G1JointGroup.right_gripper)
        if left_g is None or right_g is None:
            raise RuntimeError("Failed to read left/right gripper state")

        cfg = self.safety.cfg
        state = np.empty((ACTION_DIM,), dtype=np.float32)
        state[LEFT_ARM_SLICE] = np.asarray(arm_positions[:7], dtype=np.float32)
        state[LEFT_GRIPPER_IDX] = gripper_m_to_dataset(left_g.width, cfg.gripper_min_m, cfg.gripper_max_m)
        state[RIGHT_ARM_SLICE] = np.asarray(arm_positions[7:14], dtype=np.float32)
        state[RIGHT_GRIPPER_IDX] = gripper_m_to_dataset(right_g.width, cfg.gripper_min_m, cfg.gripper_max_m)
        return images, state

    def _approach_start_pose(self, target_arm_14: np.ndarray) -> None:
        if self.dry_run:
            logger.info("[DRY-RUN] Skipping blocking auto-approach set_joint_positions")
            return
        assert self._robot is not None
        status = self._robot.set_joint_positions(
            [float(x) for x in target_arm_14],
            [],
            ARM_JOINT_NAMES,
            True,
            float(self.safety.cfg.approach_speed_rad_s),
            15.0,
        )
        if status != self._ControlStatus.SUCCESS:
            raise RuntimeError(f"Auto-approach set_joint_positions failed with status {status}")

    def send_action(self, action_16: np.ndarray, current_state_16: np.ndarray) -> None:
        assert self._robot is not None
        arm_14, left_m, right_m = self.safety.process_command(
            action_16,
            current_state_16,
            approach_fn=self._approach_start_pose,
        )
        self.last_command_record = {
            "sdk_arm_14": arm_14.tolist(),
            "sdk_left_gripper_m": left_m,
            "sdk_right_gripper_m": right_m,
            "tracking_lead_rad": self.safety.last_tracking_lead_rad,
            "lead_clamped": self.safety.last_lead_clamped,
            "dry_run": self.dry_run,
        }
        if self.dry_run:
            return

        for i in range(14):
            self._joint_cmds_14[i].position = float(arm_14[i])

        status = self._robot.set_joint_commands(
            self._joint_cmds_14,
            [],
            ARM_JOINT_NAMES,
            self.time_from_start_s,
        )
        if status != self._ControlStatus.SUCCESS:
            raise RuntimeError(
                f"Safety abort: set_joint_commands returned non-SUCCESS status: {status}"
            )

        if self.gripper_path == "joint":
            grip_cmds: list[Any] = []
            grip_groups: list[Any] = []
            if left_m is not None:
                c = self._JointCommand()
                c.position = float(left_m)
                c.velocity = self.gripper_velocity_mps
                c.effort = self.gripper_effort
                grip_cmds.append(c)
                grip_groups.append(self._G1JointGroup.left_gripper)
            if right_m is not None:
                c = self._JointCommand()
                c.position = float(right_m)
                c.velocity = self.gripper_velocity_mps
                c.effort = self.gripper_effort
                grip_cmds.append(c)
                grip_groups.append(self._G1JointGroup.right_gripper)
            if grip_cmds:
                g_status = self._robot.set_joint_commands(
                    grip_cmds,
                    grip_groups,
                    [],
                    self.time_from_start_s,
                )
                if g_status != self._ControlStatus.SUCCESS:
                    logger.warning("gripper set_joint_commands returned %s", g_status)
        else:
            if left_m is not None:
                g_status = self._robot.set_gripper_command(
                    self._G1JointGroup.left_gripper,
                    left_m,
                    self.gripper_velocity_mps,
                    self.gripper_effort,
                    False,
                )
                if g_status != self._ControlStatus.SUCCESS:
                    logger.warning("left_gripper set_gripper_command returned %s", g_status)

            if right_m is not None:
                g_status = self._robot.set_gripper_command(
                    self._G1JointGroup.right_gripper,
                    right_m,
                    self.gripper_velocity_mps,
                    self.gripper_effort,
                    False,
                )
                if g_status != self._ControlStatus.SUCCESS:
                    logger.warning("right_gripper set_gripper_command returned %s", g_status)

    def close(self) -> None:
        if self._robot is None or not self._connected:
            return
        self._connected = False
        if not self.dry_run:
            try:
                self._robot.stop_trajectory_execution()
            except Exception as exc:  # noqa: BLE001
                logger.warning("stop_trajectory_execution failed during shutdown: %s", exc)
        try:
            self._robot.request_shutdown()
            self._robot.wait_for_shutdown()
            self._robot.destroy()
        except Exception as exc:  # noqa: BLE001
            logger.warning("GalbotRobot shutdown/destroy failed: %s", exc)


class MockGalbotG1Adapter:
    """In-memory mock Galbot G1 adapter for `--mock-robot` and `--self-test`."""

    def __init__(
        self,
        *,
        safety_cfg: SafetyConfig,
        client_letterbox_224: bool = True,
        initial_state_16: np.ndarray | None = None,
    ) -> None:
        self.safety = ActionSafetyGuard(safety_cfg)
        self.client_letterbox_224 = client_letterbox_224
        self._running = True
        self._state = (
            np.zeros((ACTION_DIM,), dtype=np.float32)
            if initial_state_16 is None
            else np.asarray(initial_state_16, dtype=np.float32).copy()
        )
        self.sent_arms: list[np.ndarray] = []
        self.sent_left_grippers: list[float] = []
        self.sent_right_grippers: list[float] = []
        self.approach_calls: list[np.ndarray] = []
        self.closed = False

    def connect(self) -> None:
        self._running = True

    def is_running(self) -> bool:
        return self._running

    def get_observation(self) -> tuple[dict[str, np.ndarray], np.ndarray]:
        # Synthetic 480x640 RGB frames (optionally letterboxed to 224x224)
        base = np.full((480, 640, 3), 120, dtype=np.uint8)
        imgs: dict[str, np.ndarray] = {}
        for cam in EXPECTED_CAMERAS:
            frame = letterbox_rgb(base, size=224) if self.client_letterbox_224 else base.copy()
            imgs[cam] = frame
        return imgs, self._state.copy()

    def _approach_start_pose(self, target_arm_14: np.ndarray) -> None:
        self.approach_calls.append(target_arm_14.copy())
        self._state[LEFT_ARM_SLICE] = target_arm_14[:7]
        self._state[RIGHT_ARM_SLICE] = target_arm_14[7:14]

    def send_action(self, action_16: np.ndarray, current_state_16: np.ndarray) -> None:
        arm_14, left_m, right_m = self.safety.process_command(
            action_16,
            current_state_16,
            approach_fn=self._approach_start_pose,
        )
        self.sent_arms.append(arm_14.copy())
        self._state[LEFT_ARM_SLICE] = arm_14[:7]
        self._state[RIGHT_ARM_SLICE] = arm_14[7:14]
        cfg = self.safety.cfg
        if left_m is not None:
            self.sent_left_grippers.append(left_m)
            self._state[LEFT_GRIPPER_IDX] = gripper_m_to_dataset(left_m, cfg.gripper_min_m, cfg.gripper_max_m)
        if right_m is not None:
            self.sent_right_grippers.append(right_m)
            self._state[RIGHT_GRIPPER_IDX] = gripper_m_to_dataset(right_m, cfg.gripper_min_m, cfg.gripper_max_m)

    def close(self) -> None:
        self._running = False
        self.closed = True


# ---------------------------------------------------------------------------
# 30 Hz closed-loop control runner
# ---------------------------------------------------------------------------


def run_control_loop(
    robot: BaseRobotAdapter,
    controller: FASTERAsyncActionController,
    *,
    prompt: str,
    max_steps: int = 0,
    log_interval: int = 30,
    record_trace: str | None = None,
) -> dict[str, Any]:
    """Run the 30 Hz closed-loop control loop with SIGINT/SIGTERM handling and `finally` shutdown."""
    stop_event = threading.Event()
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("Received signal %d; stopping control loop cleanly...", signum)
        stop_event.set()

    is_main_thread = threading.current_thread() is threading.main_thread()
    if is_main_thread:
        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

    dt = 1.0 / controller.fps
    ticks = 0
    tick_durations_ms: list[float] = []
    trace_records: list[dict[str, Any]] = []

    robot.connect()
    try:
        next_tick = time.monotonic()
        while not stop_event.is_set() and robot.is_running():
            if max_steps > 0 and ticks >= max_steps:
                break

            tick_start = time.monotonic()
            images_rgb, raw_state_16 = robot.get_observation()
            action_16 = controller.get_action(images_rgb, raw_state_16, prompt)
            robot.send_action(action_16, raw_state_16)

            ticks += 1
            tick_ms = (time.monotonic() - tick_start) * 1000.0
            tick_durations_ms.append(tick_ms)

            if record_trace:
                cmd_rec = getattr(robot, "last_command_record", {})
                raw_arm = extract_arm_14(action_16)
                st_arm = extract_arm_14(raw_state_16)
                trace_records.append(
                    {
                        "tick": ticks - 1,
                        "t_monotonic": tick_start,
                        "tick_ms": tick_ms,
                        "queue_len": controller.queue_len,
                        "num_requests": controller.num_requests,
                        "obs_state_16": np.asarray(raw_state_16, dtype=np.float32).tolist(),
                        "raw_action_16": np.asarray(action_16, dtype=np.float32).tolist(),
                        "max_abs_raw_minus_state_arm": float(np.max(np.abs(raw_arm - st_arm))),
                        **cmd_rec,
                    }
                )

            if log_interval > 0 and ticks % log_interval == 0:
                mean_ttfa = float(np.mean(controller.ttfa_ms_history)) if controller.ttfa_ms_history else 0.0
                mean_total = (
                    float(np.mean(controller.total_infer_ms_history)) if controller.total_infer_ms_history else 0.0
                )
                lead_rad = getattr(getattr(robot, "safety", None), "last_tracking_lead_rad", 0.0)
                logger.info(
                    "tick=%d queue=%d reqs=%d overruns=%d ttfa_ms=%.1f total_infer_ms=%.1f tick_ms=%.1f lead_rad=%.3f",
                    ticks,
                    controller.queue_len,
                    controller.num_requests,
                    controller.num_overruns,
                    mean_ttfa,
                    mean_total,
                    tick_ms,
                    lead_rad,
                )

            next_tick += dt
            sleep_s = next_tick - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)
            else:
                # Resync clock if a tick overran (e.g. cold start wait)
                next_tick = time.monotonic()
    finally:
        controller.wait_idle(timeout_s=2.0)
        robot.close()
        if is_main_thread:
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)
        if record_trace:
            out_dir = os.path.dirname(os.path.abspath(record_trace))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(record_trace, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "ticks": ticks,
                        "num_requests": controller.num_requests,
                        "num_overruns": controller.num_overruns,
                        "ttfa_ms": list(controller.ttfa_ms_history),
                        "total_infer_ms": list(controller.total_infer_ms_history),
                        "trace": trace_records,
                    },
                    f,
                    indent=2,
                )
            logger.info("Saved %d tick trace records to %s", len(trace_records), record_trace)

    return {
        "ticks": ticks,
        "num_requests": controller.num_requests,
        "num_overruns": controller.num_overruns,
        "ttfa_ms": list(controller.ttfa_ms_history),
        "total_infer_ms": list(controller.total_infer_ms_history),
        "tick_ms": tick_durations_ms,
    }


# ---------------------------------------------------------------------------
# Built-in `--self-test` suite (unit tests + optional `--live-ws` rollout)
# ---------------------------------------------------------------------------


def _run_unit_self_tests() -> None:
    print("[self-test] 1/9 Testing BGR -> RGB compressed image decoding...")
    # Create a pure RGB red image (R=255, G=10, B=5), convert to BGR as cv2 expects for imencode
    orig_rgb = np.zeros((32, 48, 3), dtype=np.uint8)
    orig_rgb[:, :, 0] = 255
    orig_rgb[:, :, 1] = 10
    orig_rgb[:, :, 2] = 5
    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".png", orig_bgr)
    assert ok, "cv2.imencode failed"
    decoded = decode_compressed_rgb({"format": "rgb8", "data": encoded.tobytes()})
    assert decoded.shape == (32, 48, 3) and decoded.dtype == np.uint8
    assert np.array_equal(decoded, orig_rgb), f"BGR->RGB mismatch: got pixel {decoded[0, 0]}, expected {orig_rgb[0, 0]}"

    print("[self-test] 2/9 Testing 224x224 letterbox padding (640x480 -> 28px top/bottom black pad)...")
    img_480_640 = np.full((480, 640, 3), 200, dtype=np.uint8)
    lb = letterbox_rgb(img_480_640, size=224)
    assert lb.shape == (224, 224, 3) and lb.dtype == np.uint8
    assert np.all(lb[:28, :, :] == 0), "Top 28px letterbox bar must be black (0)"
    assert np.all(lb[196:, :, :] == 0), "Bottom 28px letterbox bar must be black (0)"
    assert np.all(lb[28:196, :, :] == 200), "Active 168x224 region must preserve pixel values"

    print("[self-test] 3/9 Testing gripper m <-> [0..100] round-trip & clamping...")
    for width_m, expected_ds in [(0.0, 0.0), (0.02, 20.0), (0.10, 100.0)]:
        ds_val = gripper_m_to_dataset(width_m, 0.0, 0.10)
        assert abs(ds_val - expected_ds) < 1e-6, f"Expected {expected_ds}, got {ds_val}"
        back_m = dataset_to_gripper_m(ds_val, 0.0, 0.10)
        assert abs(back_m - width_m) < 1e-6, f"Round-trip failed: {width_m} -> {ds_val} -> {back_m}"
    assert abs(gripper_m_to_dataset(0.15, 0.0, 0.10) - 115.0) < 1e-6
    assert abs(dataset_to_gripper_m(120.0, 0.0, 0.10) - 0.10) < 1e-6

    print("[self-test] 4/9 Testing controller hard invariants...")

    class _DummyClient:
        def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
            return {"actions": np.zeros((50, 16), dtype=np.float32)}

        def infer_streaming(self, obs: dict[str, Any], *, on_actions_ready=None) -> dict[str, Any]:
            return {"actions": np.zeros((50, 16), dtype=np.float32)}

    invalid_kwargs_list = [
        {"delay": -1},
        {"delay": 11, "max_delay": 10},
        {"max_delay": 50, "action_horizon": 50},
        {"delay": 3, "exec_horizon": 2},
        {"delay": 3, "exec_horizon": 48, "action_horizon": 50},
        {"delay": 3, "exec_horizon": 9, "early_stop_actions": 8, "streaming": True},
        {"delay": 5, "exec_horizon": 5, "early_stop_actions": 4, "streaming": True},
    ]
    for kw in invalid_kwargs_list:
        raised = False
        try:
            FASTERAsyncActionController(_DummyClient(), **kw)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for invalid controller kwargs: {kw}"

    print("[self-test] 5/9 Testing progressive TTFA wakeup on first partial before final...")

    class _SlowFinalStreamingClient:
        def __init__(self) -> None:
            self.final_finished = threading.Event()

        def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
            raise NotImplementedError

        def infer_streaming(self, obs: dict[str, Any], *, on_actions_ready=None) -> dict[str, Any]:
            time.sleep(0.015)
            first_chunk = np.full((2, 16), 0.123, dtype=np.float32)
            if on_actions_ready is not None:
                on_actions_ready(first_chunk)
            time.sleep(0.18)
            rest_chunk = np.full((6, 16), 0.456, dtype=np.float32)
            if on_actions_ready is not None:
                on_actions_ready(rest_chunk)
            self.final_finished.set()
            return {"actions": np.full((50, 16), 0.456, dtype=np.float32)}

    ttfa_client = _SlowFinalStreamingClient()
    ctrl_ttfa = FASTERAsyncActionController(
        ttfa_client, fps=30.0, delay=3, exec_horizon=8, early_stop_actions=8, streaming=True, infer_timeout_s=0.5
    )
    dummy_imgs = {k: np.zeros((224, 224, 3), dtype=np.uint8) for k in EXPECTED_CAMERAS}
    t0 = time.monotonic()
    a0 = ctrl_ttfa.get_action(dummy_imgs, np.zeros((16,), dtype=np.float32), "test")
    wakeup_ms = (time.monotonic() - t0) * 1000.0
    assert not ttfa_client.final_finished.is_set(), "Controller must unblock on first partial BEFORE final!"
    assert wakeup_ms < 120.0, f"TTFA wakeup took too long: {wakeup_ms:.1f} ms"
    assert np.allclose(a0, 0.123), f"Unexpected first action: {a0}"
    ctrl_ttfa.wait_idle(timeout_s=1.0)

    print("[self-test] 6/9 Testing SLA+FASTER s_t + action_prefix handover at t + d (streaming & async)...")

    class _RecordingStreamingClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
            req_idx = len(self.calls)
            self.calls.append(obs)
            d = int(obs.get("delay", 0))
            full = np.full((50, 16), np.nan, dtype=np.float32)
            if d > 0:
                full[:d] = obs["action_prefix"]
            for i in range(8):
                full[d + i] = float(req_idx * 100 + i)
            return {"actions": full}

        def infer_streaming(self, obs: dict[str, Any], *, on_actions_ready=None) -> dict[str, Any]:
            req_idx = len(self.calls)
            self.calls.append(obs)
            # Emit 8 actions across two partial chunks (3 + 5)
            chunk1 = np.stack([np.full((16,), float(req_idx * 100 + i), dtype=np.float32) for i in range(3)], axis=0)
            chunk2 = np.stack([np.full((16,), float(req_idx * 100 + i), dtype=np.float32) for i in range(3, 8)], axis=0)
            if on_actions_ready is not None:
                on_actions_ready(chunk1)
                on_actions_ready(chunk2)
            return {"actions": np.zeros((50, 16), dtype=np.float32)}

    # 6a: Streaming mode
    rec_stream = _RecordingStreamingClient()
    ctrl_s = FASTERAsyncActionController(
        rec_stream, fps=30.0, delay=3, exec_horizon=8, early_stop_actions=8, streaming=True, infer_timeout_s=0.5
    )
    executed_s: list[float] = []
    for tick in range(16):
        sensor_state = np.full((16,), 1000.0 + tick, dtype=np.float32)
        act = ctrl_s.get_action(dummy_imgs, sensor_state, "prompt")
        executed_s.append(float(act[0]))
        ctrl_s.wait_idle(timeout_s=1.0)

    # Req 0 at t=0 (cold start): no delay, no action_prefix, state == s_0 (1000.0)
    assert "delay" not in rec_stream.calls[0] and "action_prefix" not in rec_stream.calls[0]
    assert np.allclose(rec_stream.calls[0]["state"], 1000.0)
    # Req 1 triggers at t=5 (when len(queue)==3 == delay): state == s_5 (1005.0), prefix == [5, 6, 7]
    assert int(rec_stream.calls[1]["delay"]) == 3
    assert np.allclose(rec_stream.calls[1]["state"], 1005.0), "Must send raw sensor s_t, NOT rolled-forward action!"
    expected_prefix = np.stack([np.full((16,), float(v), dtype=np.float32) for v in (5, 6, 7)], axis=0)
    assert np.allclose(rec_stream.calls[1]["action_prefix"], expected_prefix)
    # Handover at t=8 (5+3): executed[0..7] == 0..7, executed[8..15] == 100..107
    assert executed_s[:8] == [float(i) for i in range(8)], f"Unexpected pre-handover actions: {executed_s[:8]}"
    assert executed_s[8:16] == [float(100 + i) for i in range(8)], f"Unexpected post-handover actions: {executed_s[8:16]}"

    # 6b: Non-streaming async mode (proves strict [d : d + exec_horizon] slicing; indices >= d+8 are NaN!)
    rec_async = _RecordingStreamingClient()
    ctrl_a = FASTERAsyncActionController(
        rec_async, fps=30.0, delay=3, exec_horizon=8, early_stop_actions=None, streaming=False, infer_timeout_s=0.5
    )
    executed_a: list[float] = []
    for tick in range(16):
        sensor_state = np.full((16,), 2000.0 + tick, dtype=np.float32)
        act = ctrl_a.get_action(dummy_imgs, sensor_state, "prompt")
        executed_a.append(float(act[0]))
        ctrl_a.wait_idle(timeout_s=1.0)
    assert executed_a[:8] == [float(i) for i in range(8)]
    assert executed_a[8:16] == [float(100 + i) for i in range(8)]

    print("[self-test] 7/9 Testing overdue skip on slow inference...")
    ctrl_ov = FASTERAsyncActionController(
        _DummyClient(), fps=30.0, delay=3, exec_horizon=8, early_stop_actions=8, streaming=True, infer_timeout_s=0.5
    )
    with ctrl_ov._cond:
        # Simulate current step = 10, stale item in queue, incoming handover_step = 8 -> overdue = 2
        ctrl_ov._step = 10
        ctrl_ov._queue.append(np.full((16,), -1.0, dtype=np.float32))
        st = {"first_chunk_handled": False, "overdue_remaining": 0, "received_count": 0}
        incoming = np.stack([np.full((16,), float(50 + i), dtype=np.float32) for i in range(8)], axis=0)
        ctrl_ov._ingest_chunk_locked(incoming, handover_step=8, state=st)
        remaining_vals = [float(a[0]) for a in ctrl_ov._queue]
    assert ctrl_ov.num_overruns == 1
    assert remaining_vals == [52.0, 53.0, 54.0, 55.0, 56.0, 57.0], f"Overdue skip mismatch: {remaining_vals}"

    print(
        "[self-test] 8/9 Testing safety guards (first-jump abort/approach, velocity clamp, tracking-lead/stall guard, soft limits, gripper deadband)..."
    )
    cfg_abort = SafetyConfig(
        fps=30.0,
        max_first_delta_rad=0.25,
        auto_approach_start=False,
        max_joint_vel_rad_s=2.5,
        max_tracking_lead_rad=0.0,
        joint_min_rad=-2.6,
        joint_max_rad=2.6,
    )
    guard_abort = ActionSafetyGuard(cfg_abort)
    cur0 = np.zeros((16,), dtype=np.float32)
    big_jump = np.zeros((16,), dtype=np.float32)
    big_jump[0] = 0.50
    aborted = False
    try:
        guard_abort.process_command(big_jump, cur0)
    except RuntimeError:
        aborted = True
    assert aborted, "Expected first-command jump guard to raise RuntimeError when auto_approach_start=False"

    cfg_approach = SafetyConfig(
        fps=30.0,
        max_first_delta_rad=0.25,
        auto_approach_start=True,
        max_joint_vel_rad_s=2.5,
        max_tracking_lead_rad=0.0,
        joint_min_rad=-2.6,
        joint_max_rad=2.6,
    )
    guard_ok = ActionSafetyGuard(cfg_approach)
    approached: list[np.ndarray] = []
    arm1, lg1, rg1 = guard_ok.process_command(big_jump, cur0, approach_fn=lambda a: approached.append(a.copy()))
    assert len(approached) == 1 and abs(arm1[0] - 0.50) < 1e-6
    assert lg1 is not None and rg1 is not None  # first gripper command always sent

    # Velocity clamp + soft limit + gripper 2mm deadband
    next_act = np.zeros((16,), dtype=np.float32)
    next_act[0] = 3.5  # exceeds both velocity clamp (0.0833 rad/tick) and soft limit (2.60)
    next_act[LEFT_GRIPPER_IDX] = 1.0  # 0.001 m < 0.002 m deadband -> suppressed!
    next_act[RIGHT_GRIPPER_IDX] = 5.0  # 0.005 m >= 0.002 m -> sent!
    arm2, lg2, rg2 = guard_ok.process_command(next_act, cur0)
    expected_step = 2.5 / 30.0
    assert abs((arm2[0] - arm1[0]) - expected_step) < 1e-5, f"Velocity clamp failed: delta={arm2[0] - arm1[0]}"
    assert lg2 is None, f"Expected left gripper suppressed by 2mm deadband, got {lg2}"
    assert rg2 is not None and abs(rg2 - 0.005) < 1e-6

    # Repeated steps hit soft joint limit 2.60
    arm_cur = arm2
    for _ in range(40):
        arm_cur, _, _ = guard_ok.process_command(next_act, cur0)
    assert abs(arm_cur[0] - 2.60) < 1e-5, f"Soft joint limit failed: {arm_cur[0]}"

    # Tracking-lead clamp + stall abort when physical arm does not follow commands
    cfg_lead = SafetyConfig(
        fps=30.0,
        max_first_delta_rad=0.25,
        max_joint_vel_rad_s=3.0,  # 0.10 rad/tick
        max_tracking_lead_rad=0.20,
        max_tracking_stall_ticks=4,
        abort_on_tracking_stall=True,
    )
    guard_lead = ActionSafetyGuard(cfg_lead)
    ramp_act = np.zeros((16,), dtype=np.float32)
    ramp_act[0] = 0.25
    # Tick 1: 0.10 <= 0.20; Tick 2: 0.20 <= 0.20; Tick 3..5: exceeds 0.20 (clamped to 0.20); Tick 6: stall abort!
    ramp_act_far = np.zeros((16,), dtype=np.float32)
    ramp_act_far[0] = 1.0
    a_t1, _, _ = guard_lead.process_command(ramp_act, cur0)
    assert abs(a_t1[0] - 0.10) < 1e-5
    a_t2, _, _ = guard_lead.process_command(ramp_act_far, cur0)
    assert abs(a_t2[0] - 0.20) < 1e-5
    stall_aborted = False
    for _ in range(5):
        try:
            a_clamped, _, _ = guard_lead.process_command(ramp_act_far, cur0)
            assert abs(a_clamped[0] - 0.20) < 1e-5, f"Expected lead clamp at 0.20, got {a_clamped[0]}"
        except RuntimeError as exc:
            stall_aborted = "failed to follow commands" in str(exc)
            break
    assert stall_aborted, "Expected tracking-stall RuntimeError when arm remains immobile"

    print("[self-test] 9/9 Testing watchdog timeout & worker exception propagation...")

    class _HangingClient:
        def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
            time.sleep(0.12)
            return {"actions": np.zeros((50, 16), dtype=np.float32)}

        def infer_streaming(self, obs: dict[str, Any], *, on_actions_ready=None) -> dict[str, Any]:
            time.sleep(0.12)
            if on_actions_ready is not None:
                on_actions_ready(np.zeros((8, 16), dtype=np.float32))
            return {"actions": np.zeros((50, 16), dtype=np.float32)}

    ctrl_to = FASTERAsyncActionController(
        _HangingClient(), fps=30.0, delay=3, exec_horizon=8, early_stop_actions=8, streaming=True, infer_timeout_s=0.04
    )
    t_start = time.monotonic()
    timed_out = False
    try:
        ctrl_to.get_action(dummy_imgs, cur0, "prompt")
    except TimeoutError:
        timed_out = True
    dt_to = time.monotonic() - t_start
    ctrl_to.wait_idle(timeout_s=0.5)
    assert timed_out, "Expected watchdog TimeoutError on hanging inference"
    assert dt_to < 0.20, f"Watchdog took too long to fire: {dt_to:.3f}s"

    class _FailingClient:
        def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
            raise ConnectionResetError("ws boom")

        def infer_streaming(self, obs: dict[str, Any], *, on_actions_ready=None) -> dict[str, Any]:
            raise ConnectionResetError("ws boom")

    ctrl_err = FASTERAsyncActionController(
        _FailingClient(), fps=30.0, delay=3, exec_horizon=8, early_stop_actions=8, streaming=True, infer_timeout_s=0.5
    )
    errored = False
    try:
        ctrl_err.get_action(dummy_imgs, cur0, "prompt")
    except RuntimeError as exc:
        errored = "ws boom" in str(exc)
    assert errored, "Expected worker exception to propagate cleanly"

    print("=== ALL 9 UNIT SELF-TESTS PASSED ===")


def _run_live_ws_self_test(args: argparse.Namespace) -> None:
    from openpi_client import websocket_client_policy

    print(f"[self-test --live-ws] Connecting to ws://{args.host}:{args.port} (mode={args.mode})...")
    client = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port, api_key=args.api_key)
    streaming = args.mode == "streaming"
    early_stop = args.early_stop_actions if streaming else None
    controller = FASTERAsyncActionController(
        client,
        fps=args.fps,
        action_horizon=args.action_horizon,
        max_delay=args.max_delay,
        delay=args.delay,
        exec_horizon=args.exec_horizon,
        early_stop_actions=early_stop,
        streaming=streaming,
        infer_timeout_s=max(args.infer_timeout_s, 5.0),  # allow first JIT warmup if server is cold
    )
    safety_cfg = SafetyConfig(
        fps=args.fps,
        max_first_delta_rad=args.max_first_delta_rad,
        auto_approach_start=True,
        approach_speed_rad_s=args.approach_speed_rad_s,
        max_joint_vel_rad_s=args.max_joint_vel_rad_s,
        joint_min_rad=args.joint_min_rad,
        joint_max_rad=args.joint_max_rad,
        gripper_min_m=args.gripper_min_m,
        gripper_max_m=args.gripper_max_m,
        gripper_deadband_m=args.gripper_deadband_m,
    )
    robot = MockGalbotG1Adapter(safety_cfg=safety_cfg, client_letterbox_224=args.client_letterbox_224)
    stats = run_control_loop(robot, controller, prompt=args.prompt, max_steps=25, log_interval=5)
    assert stats["ticks"] == 25, f"Expected 25 ticks, got {stats['ticks']}"
    assert robot.closed, "Mock robot must be closed in finally"
    assert len(robot.sent_arms) == 25
    assert all(np.isfinite(a).all() for a in robot.sent_arms), "Non-finite arm commands sent"
    ttfa_arr = np.asarray(stats["ttfa_ms"], dtype=np.float64)
    total_arr = np.asarray(stats["total_infer_ms"], dtype=np.float64)
    print(
        f"=== LIVE WS 25-TICK SELF-TEST PASSED ===\n"
        f"  requests={stats['num_requests']} overruns={stats['num_overruns']}\n"
        f"  TTFA ms: mean={ttfa_arr.mean():.1f}, min={ttfa_arr.min():.1f}, max={ttfa_arr.max():.1f}\n"
        f"  Total infer ms: mean={total_arr.mean():.1f}, min={total_arr.min():.1f}, max={total_arr.max():.1f}"
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Galbot One G1 30 Hz async / streaming real-robot client for SLA + FASTER"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Policy WebSocket server host or ws:// URI")
    parser.add_argument("--port", type=int, default=8001, help="Policy WebSocket server port")
    parser.add_argument("--api-key", default=None, help="Optional WebSocket API key")
    parser.add_argument("--mode", choices=["streaming", "async"], default="streaming", help="Inference mode")
    parser.add_argument("--fps", type=float, default=30.0, help="Control loop frequency in Hz")
    parser.add_argument("--action-horizon", type=int, default=50, help="Model action horizon")
    parser.add_argument("--max-delay", type=int, default=10, help="Model maximum conditioning delay")
    parser.add_argument("--delay", type=int, default=3, help="Steady-state async prefix delay d")
    parser.add_argument("--exec-horizon", type=int, default=8, help="Number of new actions executed per chunk")
    parser.add_argument(
        "--early-stop-actions",
        type=int,
        default=8,
        help="Server early_stop_actions (must satisfy delay <= exec_horizon <= early_stop_actions in streaming mode)",
    )
    parser.add_argument("--infer-timeout-s", type=float, default=0.5, help="Inference watchdog timeout in seconds")
    parser.add_argument(
        "--prompt",
        default="Separate the parcels on the conveyor to create a gap",
        help="Language instruction prompt",
    )
    parser.add_argument("--max-steps", type=int, default=0, help="Max control ticks (0 = run until Ctrl+C)")
    parser.add_argument(
        "--client-letterbox-224",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Letterbox-resize RGB cameras to 224x224 on client CPU before msgpack send",
    )
    parser.add_argument("--gripper-min-m", type=float, default=0.0, help="Closed gripper width in meters")
    parser.add_argument("--gripper-max-m", type=float, default=0.10, help="Open gripper width in meters")
    parser.add_argument("--gripper-deadband-m", type=float, default=0.002, help="Gripper deadband in meters (default 2mm)")
    parser.add_argument("--gripper-velocity-mps", type=float, default=0.08, help="Gripper speed in m/s")
    parser.add_argument("--gripper-effort", type=float, default=30.0, help="Gripper effort limit in N*m")
    parser.add_argument(
        "--gripper-path",
        choices=["joint", "cmd"],
        default="joint",
        help="Gripper SDK path: 'joint' (set_joint_commands streaming, default) or 'cmd' (set_gripper_command)",
    )
    parser.add_argument(
        "--time-from-start-s",
        type=float,
        default=0.0,
        help="Expected arrival time passed to set_joint_commands (default 0.0 = fastest arrival for streaming)",
    )
    parser.add_argument(
        "--start-controller",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Call robot.start_controller('all') after init() before sending streaming commands (default True)",
    )
    parser.add_argument("--max-first-delta-rad", type=float, default=0.25, help="First-command jump guard threshold (rad)")
    parser.add_argument(
        "--auto-approach-start",
        action="store_true",
        help="Smoothly approach first target via blocking set_joint_positions if jump exceeds --max-first-delta-rad",
    )
    parser.add_argument("--approach-speed-rad-s", type=float, default=0.25, help="Auto-approach speed (rad/s)")
    parser.add_argument(
        "--max-joint-vel-rad-s",
        type=float,
        default=1.5,
        help="Per-tick velocity clamp in rad/s (default 1.5 = 0.05 rad/tick at 30 Hz)",
    )
    parser.add_argument(
        "--max-tracking-lead-rad",
        type=float,
        default=0.25,
        help="Max allowed lead of commanded arm pose ahead of measured joint state in rad (0 disables)",
    )
    parser.add_argument(
        "--max-tracking-stall-ticks",
        type=int,
        default=15,
        help="Abort if commanded lead exceeds --max-tracking-lead-rad while arm moves <0.005 rad for N ticks (0 disables)",
    )
    parser.add_argument("--joint-min-rad", type=float, default=-2.60, help="Soft lower arm joint limit (rad)")
    parser.add_argument("--joint-max-rad", type=float, default=2.60, help="Soft upper arm joint limit (rad)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Read real G1 sensors & run policy inference without actuating robot or calling start_controller",
    )
    parser.add_argument(
        "--record-trace",
        default=None,
        help="Optional output JSON path to record per-tick states, raw policy actions, and SDK commands",
    )
    parser.add_argument("--mock-robot", action="store_true", help="Use MockGalbotG1Adapter instead of real GalbotSDK")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit self-tests and exit")
    parser.add_argument(
        "--live-ws",
        action="store_true",
        help="With --self-test, also run a 25-tick 30 Hz closed-loop mock-robot rollout against --host/--port",
    )
    parser.add_argument("--log-interval", type=int, default=30, help="Telemetry logging interval in ticks")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )
    args = build_arg_parser().parse_args(argv)

    if args.self_test:
        _run_unit_self_tests()
        if args.live_ws:
            _run_live_ws_self_test(args)
        return 0

    from openpi_client import websocket_client_policy

    streaming = args.mode == "streaming"
    early_stop = args.early_stop_actions if streaming else None
    client = websocket_client_policy.WebsocketClientPolicy(
        host=args.host,
        port=args.port,
        api_key=args.api_key,
    )
    controller = FASTERAsyncActionController(
        client,
        fps=args.fps,
        action_horizon=args.action_horizon,
        max_delay=args.max_delay,
        delay=args.delay,
        exec_horizon=args.exec_horizon,
        early_stop_actions=early_stop,
        streaming=streaming,
        infer_timeout_s=args.infer_timeout_s,
    )
    safety_cfg = SafetyConfig(
        fps=args.fps,
        max_first_delta_rad=args.max_first_delta_rad,
        auto_approach_start=args.auto_approach_start,
        approach_speed_rad_s=args.approach_speed_rad_s,
        max_joint_vel_rad_s=args.max_joint_vel_rad_s,
        max_tracking_lead_rad=args.max_tracking_lead_rad,
        max_tracking_stall_ticks=args.max_tracking_stall_ticks,
        abort_on_tracking_stall=not args.dry_run,
        joint_min_rad=args.joint_min_rad,
        joint_max_rad=args.joint_max_rad,
        gripper_min_m=args.gripper_min_m,
        gripper_max_m=args.gripper_max_m,
        gripper_deadband_m=args.gripper_deadband_m,
    )
    if args.mock_robot:
        robot: BaseRobotAdapter = MockGalbotG1Adapter(
            safety_cfg=safety_cfg,
            client_letterbox_224=args.client_letterbox_224,
        )
    else:
        robot = GalbotG1Adapter(
            safety_cfg=safety_cfg,
            client_letterbox_224=args.client_letterbox_224,
            gripper_velocity_mps=args.gripper_velocity_mps,
            gripper_effort=args.gripper_effort,
            gripper_path=args.gripper_path,
            time_from_start_s=args.time_from_start_s,
            start_controller=args.start_controller,
            dry_run=args.dry_run,
        )

    stats = run_control_loop(
        robot,
        controller,
        prompt=args.prompt,
        max_steps=args.max_steps,
        log_interval=args.log_interval,
        record_trace=args.record_trace,
    )
    logger.info(
        "Control loop exited cleanly after %d ticks (%d requests, %d overruns).",
        stats["ticks"],
        stats["num_requests"],
        stats["num_overruns"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
