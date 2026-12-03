#!/usr/bin/env python3
"""Pre-extract frozen OmniVGGT/VGGT alignment features into a resumable memmap cache.

This script runs the exact same LeRobot dataset + image transforms as `scripts/train_align.py`
and stores per-frame alignment targets (`bfloat16` stored as raw `uint16` bits) and masks (`bool`)
into contiguous `np.memmap` files so `train_align.py` can load them with zero GPU compute overhead
and full XLA BFC memory pool allocation.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import pathlib
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

import numpy as np
from safetensors.torch import load_file
import torch
import torch.multiprocessing as mp
import tqdm

import openpi.models.model as _model
import openpi.training.align_utils as align_utils
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader


def _build_dataset(config: _config.TrainConfig):
    data_config = config.data.create(config.assets_dirs, config.model)
    if isinstance(data_config, _config.MixedDataConfig):
        raise ValueError("precompute_align_cache.py currently supports single-repo datasets only.")
    return _data_loader.create_transformed_single_torch_dataset(
        data_config,
        config.model.action_horizon,
        config.model,
        skip_norm_stats=True,
    )


def _compute_valid_token_indices(
    sample0_obs: _model.Observation,
    *,
    config: _config.TrainConfig,
    reference_tokens: int,
) -> list[int] | None:
    if not config.ignore_img_padding_area or config.iSF_zscore or config.vggt_adapt_layers_align:
        return None
    if not sample0_obs.image_padding_mask:
        return None

    img_keys = list(sample0_obs.images.keys())
    padding_list = [
        torch.as_tensor(sample0_obs.image_padding_mask[k], dtype=torch.float32)
        for k in img_keys
    ]
    padding = torch.stack(padding_list, dim=1)  # [1, N_cam, H, W]
    target_size = padding.shape[-1] // 14
    mask_downsampled = (
        torch.nn.functional.interpolate(
            padding,
            size=(target_size, target_size),
            mode="nearest",
        )
        .bool()
        .flatten(start_dim=1)[0]
    )
    if mask_downsampled.numel() != reference_tokens:
        return None
    valid_idx = torch.nonzero(mask_downsampled, as_tuple=False).squeeze(-1).tolist()
    if len(valid_idx) == reference_tokens or len(valid_idx) == 0:
        return None
    return [int(i) for i in valid_idx]


def _worker_main(
    rank: int,
    world_size: int,
    config_name: str,
    cache_dir_str: str,
    total_frames: int,
    target_frames: int,
    batch_size_per_gpu: int,
    num_workers: int,
    reference_tokens: int,
    valid_token_indices: list[int] | None,
    targets_shape: tuple[int, ...],
    masks_shape: tuple[int, ...],
) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s [rank {rank}/{world_size}] [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    config = _config.get_config(config_name)
    config = dataclasses.replace(config, align_feature_batch_size=batch_size_per_gpu)

    # Disjoint contiguous frame range per GPU rank for sequential video decoding.
    boundaries = np.linspace(0, target_frames, world_size + 1, dtype=np.int64)
    start_idx = int(boundaries[rank])
    end_idx = int(boundaries[rank + 1])
    if start_idx >= end_idx:
        return

    cache_dir = pathlib.Path(cache_dir_str)
    targets_mm = np.memmap(
        cache_dir / "targets_bf16.mmap",
        dtype=np.uint16,
        mode="r+",
        shape=targets_shape,
    )
    masks_mm = np.memmap(
        cache_dir / "masks.mmap",
        dtype=np.bool_,
        mode="r+",
        shape=masks_shape,
    )
    done_mm = np.memmap(
        cache_dir / "done_flags.mmap",
        dtype=np.uint8,
        mode="r+",
        shape=(total_frames,),
    )

    pending_indices = [i for i in range(start_idx, end_idx) if done_mm[i] == 0]
    if not pending_indices:
        logging.info("Range [%d, %d) already complete; nothing to do.", start_idx, end_idx)
        return

    logging.info(
        "Extracting %d/%d pending frames in [%d, %d) on cuda:%d (batch=%d, workers=%d)",
        len(pending_indices),
        end_idx - start_idx,
        start_idx,
        end_idx,
        rank,
        batch_size_per_gpu,
        num_workers,
    )

    target_model = align_utils.infer_target_model(config)
    filename = "OmniVGGT.safetensors" if target_model == "omnivggt" else "model.pt"
    ckpt_path = os.path.join(config.vggt_weight_path, filename)
    state_dict = load_file(ckpt_path) if target_model == "omnivggt" else torch.load(ckpt_path, map_location="cpu")
    shard = align_utils._TorchAlignFeatureShard(config, device_id=rank, state_dict=state_dict)  # noqa: SLF001
    del state_dict

    dataset = _build_dataset(config)
    subset = torch.utils.data.Subset(dataset, pending_indices)
    mp_context = mp.get_context("spawn") if num_workers > 0 else None
    loader = torch.utils.data.DataLoader(
        subset,
        batch_size=batch_size_per_gpu,
        shuffle=False,
        num_workers=num_workers,
        multiprocessing_context=mp_context,
        persistent_workers=num_workers > 0,
        collate_fn=_data_loader._collate_fn,  # noqa: SLF001
        worker_init_fn=_data_loader._worker_init_fn,  # noqa: SLF001
        drop_last=False,
    )

    valid_idx_tensor = (
        None if valid_token_indices is None else torch.tensor(valid_token_indices, dtype=torch.long, device=shard.device)
    )

    processed = 0
    t0 = time.perf_counter()
    pbar = tqdm.tqdm(
        total=len(pending_indices),
        desc=f"GPU {rank}",
        position=rank,
        leave=True,
        dynamic_ncols=True,
    )
    try:
        for batch_dict in loader:
            obs = _model.Observation.from_dict(batch_dict)
            if obs.index is None:
                raise RuntimeError("Dataset batch missing 'index' field required for offline cache alignment.")
            frame_indices = np.asarray(obs.index, dtype=np.int64).reshape(-1)

            features = shard(obs, reference_tokens=reference_tokens)
            shard.stream.synchronize()
            target_t = features.targets[rank]  # [B, ..., S, 2048] bfloat16
            mask_t = features.mask[rank]  # [B, S] bool

            if valid_idx_tensor is not None:
                target_t = torch.index_select(target_t, dim=-2, index=valid_idx_tensor)
                mask_t = torch.index_select(mask_t, dim=-1, index=valid_idx_tensor)

            target_u16 = target_t.contiguous().view(torch.uint16).cpu().numpy()
            mask_np = mask_t.contiguous().cpu().numpy()

            # Contiguous fast path when indices are sequential (almost always true).
            if frame_indices[-1] - frame_indices[0] + 1 == len(frame_indices) and np.all(np.diff(frame_indices) == 1):
                s0 = int(frame_indices[0])
                s1 = int(frame_indices[-1]) + 1
                targets_mm[s0:s1] = target_u16
                masks_mm[s0:s1] = mask_np
                done_mm[s0:s1] = 1
            else:
                targets_mm[frame_indices] = target_u16
                masks_mm[frame_indices] = mask_np
                done_mm[frame_indices] = 1

            processed += len(frame_indices)
            pbar.update(len(frame_indices))
            if processed % (batch_size_per_gpu * 16) == 0:
                targets_mm.flush()
                masks_mm.flush()
                done_mm.flush()
    finally:
        pbar.close()
        targets_mm.flush()
        masks_mm.flush()
        done_mm.flush()
        shard.close()

    elapsed = time.perf_counter() - t0
    logging.info(
        "Rank %d finished %d frames in %.1fs (%.1f frames/s)",
        rank,
        processed,
        elapsed,
        processed / max(elapsed, 1e-6),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute offline OmniVGGT/VGGT alignment feature cache.")
    parser.add_argument("--config-name", type=str, default="train_g1_parcel_gapping_faster")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--batch-size-per-gpu", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap for smoke testing.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    config = _config.get_config(args.config_name)
    cache_dir_str = args.output_dir or config.load_SF_offline
    if not cache_dir_str:
        raise ValueError("Specify --output-dir or set config.load_SF_offline.")
    cache_dir = pathlib.Path(cache_dir_str)
    cache_dir.mkdir(parents=True, exist_ok=True)

    meta_path = cache_dir / "meta.json"
    if not args.overwrite and args.max_frames is None and meta_path.is_file():
        with meta_path.open("r", encoding="utf-8") as f:
            existing_meta = json.load(f)
        if existing_meta.get("complete", False) and existing_meta.get("repo_id") == config.data.repo_id:
            logging.info("Offline align cache already complete at %s; skipping.", cache_dir)
            return

    world_size = torch.cuda.device_count()
    if world_size < 1:
        raise RuntimeError("No CUDA devices visible for precompute_align_cache.py.")

    dataset = _build_dataset(config)
    total_frames = len(dataset)
    target_frames = total_frames if args.max_frames is None else min(total_frames, int(args.max_frames))

    sample0_batch = _data_loader._collate_fn([dataset[0]])  # noqa: SLF001
    sample0_obs = _model.Observation.from_dict(sample0_batch)
    reference_tokens = sum((img.shape[1] // 14) * (img.shape[2] // 14) for img in sample0_obs.images.values())
    valid_token_indices = _compute_valid_token_indices(
        sample0_obs,
        config=config,
        reference_tokens=reference_tokens,
    )
    stored_tokens = reference_tokens if valid_token_indices is None else len(valid_token_indices)
    feature_dim = 2 * config.vggt_dim
    targets_shape = (
        (total_frames, stored_tokens, feature_dim)
        if not config.vggt_adapt_layers_align
        else (total_frames, 24, stored_tokens, feature_dim)
    )
    masks_shape = (total_frames, stored_tokens)

    targets_path = cache_dir / "targets_bf16.mmap"
    masks_path = cache_dir / "masks.mmap"
    done_path = cache_dir / "done_flags.mmap"

    need_init = args.overwrite or not (targets_path.is_file() and masks_path.is_file() and done_path.is_file())
    if need_init:
        size_gib = (np.prod(targets_shape) * 2 + np.prod(masks_shape)) / (1024**3)
        logging.info(
            "Allocating offline align cache at %s: targets_shape=%s (%.2f GiB), valid_tokens=%d/%d",
            cache_dir,
            targets_shape,
            size_gib,
            stored_tokens,
            reference_tokens,
        )
        np.memmap(targets_path, dtype=np.uint16, mode="w+", shape=targets_shape).flush()
        np.memmap(masks_path, dtype=np.bool_, mode="w+", shape=masks_shape).flush()
        done_mm = np.memmap(done_path, dtype=np.uint8, mode="w+", shape=(total_frames,))
        done_mm[:] = 0
        done_mm.flush()

    meta = {
        "complete": False,
        "config_name": args.config_name,
        "repo_id": config.data.repo_id,
        "target_model": align_utils.infer_target_model(config),
        "vggt_layers_align": config.vggt_layers_align,
        "vggt_adapt_layers_align": bool(config.vggt_adapt_layers_align),
        "pooling_func": config.pooling_func,
        "use_vggt_pe": bool(config.use_vggt_pe),
        "ignore_img_padding_area": bool(config.ignore_img_padding_area),
        "total_frames": total_frames,
        "target_frames": target_frames,
        "full_token_count": reference_tokens,
        "valid_token_indices": valid_token_indices,
        "targets_shape": list(targets_shape),
        "masks_shape": list(masks_shape),
        "dtype": "bfloat16",
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    del dataset, sample0_batch, sample0_obs
    t_start = time.perf_counter()
    worker_args = (
        world_size,
        args.config_name,
        str(cache_dir),
        total_frames,
        target_frames,
        args.batch_size_per_gpu,
        args.num_workers,
        reference_tokens,
        valid_token_indices,
        targets_shape,
        masks_shape,
    )
    if world_size == 1:
        _worker_main(0, *worker_args)
    else:
        mp.spawn(_worker_main, args=worker_args, nprocs=world_size, join=True)

    done_mm = np.memmap(done_path, dtype=np.uint8, mode="r", shape=(total_frames,))
    completed_count = int(done_mm[:target_frames].sum())
    is_full_complete = (args.max_frames is None) and (completed_count == total_frames)
    meta["completed_frames"] = completed_count
    meta["complete"] = bool(is_full_complete)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    elapsed = time.perf_counter() - t_start
    logging.info(
        "Done! completed=%d/%d (complete=%s) in %.1fs (%.1f frames/s) -> %s",
        completed_count,
        target_frames,
        is_full_complete,
        elapsed,
        completed_count / max(elapsed, 1e-6),
        cache_dir,
    )


if __name__ == "__main__":
    main()
