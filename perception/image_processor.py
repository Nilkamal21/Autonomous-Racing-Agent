"""OpenCV image preprocessing: resizing, grayscale, blur, Canny edges, and ROI masking."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessConfig:
    """Parameters for lightweight CPU OpenCV image preprocessing."""

    target_width: int = 160
    target_height: int = 120
    blur_kernel: int = 5
    canny_low: int = 60
    canny_high: int = 160
    roi_top_ratio: float = 0.08
    roi_bottom_ratio: float = 0.94

    def __post_init__(self) -> None:
        if self.blur_kernel < 1 or self.blur_kernel % 2 == 0:
            raise ValueError("blur_kernel must be a positive odd integer.")
        if not (0.0 <= self.roi_top_ratio < self.roi_bottom_ratio <= 1.0):
            raise ValueError("ROI ratios must satisfy 0 <= top < bottom <= 1.")


@dataclass(frozen=True)
class ProcessedFrame:
    """Intermediate OpenCV representations produced from one RGB camera frame."""

    rgb: np.ndarray
    grayscale: np.ndarray
    blurred: np.ndarray
    edges: np.ndarray
    roi_edges: np.ndarray
    roi_mask: np.ndarray


class ImageProcessor:
    """Transforms simulated RGB camera frames into ROI-masked edge maps."""

    def __init__(self, config: PreprocessConfig | None = None) -> None:
        self.config: PreprocessConfig = config or PreprocessConfig()
        self._roi_mask: np.ndarray = self._build_roi_mask(
            self.config.target_width, self.config.target_height
        )

    def _build_roi_mask(self, width: int, height: int) -> np.ndarray:
        """Create a rectangular corridor ROI mask covering the road ahead of the car."""
        mask = np.zeros((height, width), dtype=np.uint8)
        top_y = int(round(self.config.roi_top_ratio * height))
        bot_y = int(round(self.config.roi_bottom_ratio * height))
        mask[top_y:bot_y, :] = 255
        return mask

    def process(self, rgb_image: np.ndarray) -> ProcessedFrame:
        """Run resize, grayscale, Gaussian blur, Canny edges, and ROI masking."""
        if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
            raise ValueError(f"Expected RGB image shape (H, W, 3), got {rgb_image.shape}.")

        cfg = self.config
        if rgb_image.shape[1] != cfg.target_width or rgb_image.shape[0] != cfg.target_height:
            resized = cv2.resize(
                rgb_image,
                (cfg.target_width, cfg.target_height),
                interpolation=cv2.INTER_AREA,
            )
        else:
            resized = rgb_image

        grayscale = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(grayscale, (cfg.blur_kernel, cfg.blur_kernel), 0)
        edges = cv2.Canny(blurred, cfg.canny_low, cfg.canny_high)
        roi_edges = cv2.bitwise_and(edges, self._roi_mask)

        return ProcessedFrame(
            rgb=resized,
            grayscale=grayscale,
            blurred=blurred,
            edges=edges,
            roi_edges=roi_edges,
            roi_mask=self._roi_mask,
        )
