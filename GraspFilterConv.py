import os
from dataclasses import dataclass
from typing import Dict
import numpy as np
from scipy.signal import fftconvolve
from scipy.ndimage import (
     binary_opening, binary_closing
)
import robotic as ry
import imageio.v2 as iio


@dataclass
class ConvCfg:
    cam_name: str = "camera_gl"
    ego_name: str = "ego"
    obj_name: str = "obj"
    margin_px: float = 2.0


def to_uint8(img: np.ndarray) -> np.ndarray:
    return img if img.dtype == np.uint8 else np.clip(img, 0, 255).astype(np.uint8)

def rgb_to_hsv_01(img_u8: np.ndarray):
    img = img_u8.astype(np.float32) / 255.0
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    cmax = img.max(axis=2); cmin = img.min(axis=2); d = cmax - cmin + 1e-8
    h = np.zeros_like(cmax)
    m = d > 1e-6
    r_eq = (cmax == r) & m; g_eq = (cmax == g) & m; b_eq = (cmax == b) & m
    h[r_eq] = ((g[r_eq] - b[r_eq]) / d[r_eq]) % 6.0
    h[g_eq] = ((b[g_eq] - r[g_eq]) / d[g_eq]) + 2.0
    h[b_eq] = ((r[b_eq] - g[b_eq]) / d[b_eq]) + 4.0
    h /= 6.0
    s = d / (cmax + 1e-8); v = cmax
    return h, s, v

def disk_kernel(radius_px: float) -> np.ndarray:
    r = float(max(0.5, radius_px)); R = int(np.ceil(r))
    yy, xx = np.ogrid[-R:R + 1, -R:R + 1]
    return ((xx * xx + yy * yy) <= r * r).astype(np.float32)

def estimate_ego_radius_px(agent_mask: np.ndarray) -> float:
    if not agent_mask.any():
        return 6.0
    ys, xs = np.nonzero(agent_mask)
    h = ys.max() - ys.min() + 1; w = xs.max() - xs.min() + 1
    return 0.25 * (h + w)

def clean(m: np.ndarray) -> np.ndarray:
    m = binary_opening(m, structure=np.ones((3, 3)))
    m = binary_closing(m, structure=np.ones((3, 3)))
    return m


def build_color_masks(rgb: np.ndarray) -> Dict[str, np.ndarray]:
    H, S, V = rgb_to_hsv_01(rgb)

    # Agent (yellow)
    agent = (V > 0.55) & (S > 0.25) & (H > 0.10) & (H < 0.20)

    # Goal (red)
    goal = (V > 0.35) & (S > 0.28) & ((H < 0.04) | (H > 0.96))

    # Object (blue)
    obj = (V > 0.35) & (S > 0.35) & (H > 0.55) & (H < 0.72)

    near_white_rgb = (rgb := rgb.astype(np.uint8))
    near_white_rgb = (near_white_rgb[..., 0] > 235) & (near_white_rgb[..., 1] > 235) & (near_white_rgb[..., 2] > 235)
    obst = ((V > 0.90) & (S < 0.06)) | near_white_rgb

    floor = (V > 0.45) & (S < 0.18) & (~obst)

    agent = clean(agent)
    goal  = clean(goal)
    obj   = clean(obj)
    obst  = clean(obst)
    floor = clean(floor)

    return dict(agent=agent, goal=goal, obj=obj, obst=obst, floor=floor)


# convolution

def conv_map(free: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    free = free.astype(np.float32)
    k = kernel.astype(np.float32)
    conv = fftconvolve(free, k[::-1, ::-1], mode="same") / k.sum()

    if conv.max() > 0:
        conv = conv / conv.max()
    return conv.astype(np.float32)


def run_conv_map(C: ry.Config, cfg: ConvCfg) -> Dict[str, np.ndarray]:
    ry.params_clear()
    ry.params_add({"Render/useShadow": False})

    cv = ry.CameraView(C)
    cam = C.getFrame(cfg.cam_name)
    cv.setCamera(cam)

    rgb, _ = cv.computeImageAndDepth(C)
    rgb = np.asarray(rgb)

    os.makedirs("debug_conv", exist_ok=True)
    iio.imwrite(os.path.join("debug_conv", "rgb.png"), to_uint8(rgb))

    masks = build_color_masks(rgb)
    agent_m = masks["agent"]
    goal_m  = masks["goal"]
    obj_m   = masks["obj"]
    obst_m  = masks["obst"]
    floor_m = masks["floor"]

    free = (floor_m | goal_m) & (~obj_m) & (~obst_m)

    iio.imwrite(os.path.join("debug_conv", "free_map.png"), (free.astype(np.uint8) * 255))

    ego_r = estimate_ego_radius_px(agent_m) + cfg.margin_px
    kern = disk_kernel(ego_r)

    conv = conv_map(free, kern)

    conv_u8 = (np.clip(conv, 0, 1) * 255).astype(np.uint8)
    iio.imwrite(os.path.join("debug_conv", "conv_map.png"), conv_u8)

    print(f"[INFO] ego_r_px≈{ego_r:.2f} | kernel area: {int(kern.sum())} | free_px={int(free.sum())}")

    return dict(
        rgb=rgb,
        free=free.astype(np.uint8),
        conv=conv,
        kernel=kern,
        ego_r_px=np.array([ego_r], np.float32),
    )


if __name__ == "__main__":
    C = ry.Config()
    C.addFile("config/multi-block.g")

    out = run_conv_map(C, ConvCfg(
        cam_name="camera_gl",
        ego_name="ego",
        obj_name="obj",
        margin_px=2.0,
    ))
