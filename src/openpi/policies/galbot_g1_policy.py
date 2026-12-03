import dataclasses
from typing import ClassVar

import einops
import numpy as np

from openpi import transforms


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.ndim == 3 and image.shape[0] == 3 and image.shape[-1] != 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class GalbotG1Inputs(transforms.DataTransformFn):
    """Inputs for Galbot One G1 dual-arm 16-DOF policy (left-first order).

    Expected inputs:
      - images: dict containing 'head_right', 'left_arm', 'right_arm'
      - state: [16] = [left_arm(7), left_gripper(1), right_arm(7), right_gripper(1)]
      - actions (training): [action_horizon, 16]
      - delay / action_prefix (optional, FASTER async/streaming inference)
    """

    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = ("head_right", "left_arm", "right_arm")
    prebaked_letterbox_size: tuple[int, int] = (224, 224)
    prebaked_pad_top_bottom: int = 28

    def _make_prebaked_pad_mask(self, img: np.ndarray) -> np.ndarray | None:
        if self.prebaked_pad_top_bottom > 0 and img.shape[:2] == self.prebaked_letterbox_size:
            h, w = img.shape[:2]
            pad_tb = self.prebaked_pad_top_bottom
            pad_mask = np.ones((h, w), dtype=bool)
            pad_mask[:pad_tb, :] = False
            pad_mask[h - pad_tb :, :] = False
            return pad_mask
        return None

    def __call__(self, data: dict) -> dict:
        in_images = data["images"]
        if set(in_images) - set(self.EXPECTED_CAMERAS):
            raise ValueError(f"Expected images subset of {self.EXPECTED_CAMERAS}, got {tuple(in_images)}")

        base_image = _parse_image(in_images["head_right"])
        images = {"base_0_rgb": base_image}
        image_masks = {"base_0_rgb": np.True_}
        image_padding_mask: dict[str, np.ndarray] = {}
        base_pad_mask = self._make_prebaked_pad_mask(base_image)
        if base_pad_mask is not None:
            image_padding_mask["base_0_rgb"] = base_pad_mask

        wrist_map = {
            "left_wrist_0_rgb": "left_arm",
            "right_wrist_0_rgb": "right_arm",
        }
        for dest, src in wrist_map.items():
            if src in in_images:
                wrist_image = _parse_image(in_images[src])
                images[dest] = wrist_image
                image_masks[dest] = np.True_
                wrist_pad_mask = self._make_prebaked_pad_mask(wrist_image)
                if wrist_pad_mask is not None:
                    image_padding_mask[dest] = wrist_pad_mask
            else:
                images[dest] = np.zeros_like(base_image)
                image_masks[dest] = np.False_
                if base_pad_mask is not None:
                    image_padding_mask[dest] = np.zeros(base_image.shape[:2], dtype=bool)

        inputs: dict = {
            "image": images,
            "image_mask": image_masks,
            "state": np.asarray(data["state"], dtype=np.float32),
        }
        if image_padding_mask:
            inputs["image_padding_mask"] = image_padding_mask

        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        if "delay" in data:
            inputs["delay"] = np.asarray(data["delay"], dtype=np.int32)

        if "action_prefix" in data:
            inputs["action_prefix"] = np.asarray(data["action_prefix"], dtype=np.float32)

        if "index" in data:
            inputs["index"] = np.asarray(data["index"], dtype=np.int32)

        return inputs


@dataclasses.dataclass(frozen=True)
class GalbotG1Outputs(transforms.DataTransformFn):
    """Outputs for Galbot One G1 16-DOF dual-arm policy."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :16])}
