#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import glob
import os
import time
from pathlib import Path

# 1) import 区域新增
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut
import cv2
import numpy as np
import torch
from timm.models import create_model

# NOTE: keep this import for model registry side effects
import models  # noqa: F401


def parse_args():
    parser = argparse.ArgumentParser("Benchmark CAG video inference latency")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/data_r/szm/301_pretrain/VideoMAEv2/work_dir/vit_b_cag_pt_200e_mr2502_ft_10e_rope/checkpoint-latest.pth",
        help="Path to checkpoint .pth",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="/data_r/szm/301_pretrain/data/finetune/CAG诊断二尖瓣重度反流202502",
        help="Dataset root containing videos",
    )
    parser.add_argument("--video", type=str, default="", help="Optional single video path")
    parser.add_argument("--model", type=str, default="vit_base_patch16_224")
    parser.add_argument("--num_classes", type=int, default=2, help="Adjust to your finetune classes")
    parser.add_argument("--input_size", type=int, default=224)
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--sampling_rate", type=int, default=3)
    parser.add_argument("--tubelet_size", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    return parser.parse_args()


# 2) 替换 pick_one_video 为支持 DICOM
def pick_one_video(data_root: str) -> str:
    # 优先找 DICOM
    dicom_exts = ("*.dcm", "*.DCM", "DICOMDIR")
    candidates = []
    for ext in dicom_exts:
        candidates.extend(glob.glob(os.path.join(data_root, "**", ext), recursive=True))
    if candidates:
        candidates.sort()
        return candidates[0]

    # 回退到普通视频
    exts = ("*.mp4", "*.avi", "*.mov", "*.mkv", "*.MP4", "*.AVI", "*.MOV", "*.MKV")
    for ext in exts:
        candidates.extend(glob.glob(os.path.join(data_root, "**", ext), recursive=True))
    if not candidates:
        raise FileNotFoundError(f"No DICOM/video files found under: {data_root}")
    candidates.sort()
    return candidates[0]


# 3) 新增 DICOM 转 RGB 帧函数
def _to_uint8(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32)
    vmin, vmax = float(np.min(img)), float(np.max(img))
    if vmax <= vmin:
        return np.zeros_like(img, dtype=np.uint8)
    img = (img - vmin) / (vmax - vmin)
    img = (img * 255.0).clip(0, 255).astype(np.uint8)
    return img


def load_dicom_frames(dicom_path: str):
    ds = pydicom.dcmread(dicom_path, force=True)

    # VOI LUT 让医学影像显示更接近临床窗宽窗位
    arr = apply_voi_lut(ds.pixel_array, ds) if hasattr(ds, "pixel_array") else None
    if arr is None:
        raise RuntimeError(f"Failed to decode DICOM pixel data: {dicom_path}")

    # 形状适配:
    # 单帧灰度: H,W
    # 多帧灰度: T,H,W
    # 单帧彩色: H,W,3
    # 多帧彩色: T,H,W,3
    frames = []

    if arr.ndim == 2:
        img = _to_uint8(arr)
        img = np.stack([img, img, img], axis=-1)
        frames.append(img)

    elif arr.ndim == 3:
        if arr.shape[-1] == 3:
            # H,W,3
            img = _to_uint8(arr)
            frames.append(img)
        else:
            # T,H,W
            for i in range(arr.shape[0]):
                img = _to_uint8(arr[i])
                img = np.stack([img, img, img], axis=-1)
                frames.append(img)

    elif arr.ndim == 4:
        # T,H,W,3
        for i in range(arr.shape[0]):
            img = _to_uint8(arr[i])
            if img.shape[-1] != 3:
                img = np.stack([img[..., 0], img[..., 0], img[..., 0]], axis=-1)
            frames.append(img)

    else:
        raise RuntimeError(f"Unsupported DICOM pixel shape {arr.shape} for {dicom_path}")

    if len(frames) == 0:
        raise RuntimeError(f"No frames decoded from DICOM: {dicom_path}")
    return frames


# 4) 替换 load_video_frames 为自动分流
def load_video_frames(video_path: str):
    suffix = Path(video_path).suffix.lower()
    if suffix == ".dcm" or Path(video_path).name.upper() == "DICOMDIR":
        return load_dicom_frames(video_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    if len(frames) == 0:
        raise RuntimeError(f"No frames decoded from: {video_path}")
    return frames


def sample_indices(total_frames: int, num_frames: int, sampling_rate: int):
    clip_len = num_frames * sampling_rate
    if total_frames >= clip_len:
        start = (total_frames - clip_len) // 2
        idx = [start + i * sampling_rate for i in range(num_frames)]
    else:
        idx = np.linspace(0, max(total_frames - 1, 0), num=num_frames).astype(np.int64).tolist()
    return idx


def preprocess(frames, input_size: int, num_frames: int, sampling_rate: int):
    idx = sample_indices(len(frames), num_frames, sampling_rate)
    sel = [frames[i] for i in idx]

    out = []
    for img in sel:
        img = cv2.resize(img, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32) / 255.0
        out.append(img)

    arr = np.stack(out, axis=0)  # T,H,W,C
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std

    arr = np.transpose(arr, (3, 0, 1, 2))  # C,T,H,W
    tensor = torch.from_numpy(arr).unsqueeze(0)  # 1,C,T,H,W
    return tensor


def load_checkpoint_to_model(model, ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = None
    for k in ("model", "module", "state_dict"):
        if isinstance(ckpt, dict) and k in ckpt:
            state = ckpt[k]
            break
    if state is None:
        state = ckpt

    new_state = {}
    for k, v in state.items():
        nk = k
        if nk.startswith("_orig_mod."):
            nk = nk[len("_orig_mod."):]
        if nk.startswith("backbone."):
            nk = nk[len("backbone."):]
        if nk.startswith("encoder."):
            nk = nk[len("encoder."):]
        new_state[nk] = v

    msg = model.load_state_dict(new_state, strict=False)
    print("[load_state_dict] missing keys:", len(msg.missing_keys))
    print("[load_state_dict] unexpected keys:", len(msg.unexpected_keys))
    if msg.missing_keys:
        print("  e.g. missing:", msg.missing_keys[:5])
    if msg.unexpected_keys:
        print("  e.g. unexpected:", msg.unexpected_keys[:5])


@torch.no_grad()
def benchmark(model, x, device: torch.device, warmup: int, repeat: int):
    model.eval()
    x = x.to(device, non_blocking=True)

    use_cuda = device.type == "cuda"

    for _ in range(warmup):
        _ = model(x)
    if use_cuda:
        torch.cuda.synchronize()

    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        _ = model(x)
        if use_cuda:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)

    arr = np.array(times, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    video_path = args.video if args.video else pick_one_video(args.data_root)
    print(f"[info] video: {video_path}")
    print(f"[info] checkpoint: {args.checkpoint}")
    print(f"[info] device: {device}")

    model = create_model(
        args.model,
        pretrained=False,
        num_classes=args.num_classes,
        all_frames=args.num_frames,
        tubelet_size=args.tubelet_size,
        use_mean_pooling=True,
    ).to(device)

    load_checkpoint_to_model(model, args.checkpoint)

    t0 = time.perf_counter()
    frames = load_video_frames(video_path)
    x = preprocess(frames, args.input_size, args.num_frames, args.sampling_rate)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    stats = benchmark(model, x, device, args.warmup, args.repeat)

    total_preprocess_ms = (t1 - t0) * 1000.0
    print("\n=== Latency Report ===")
    print(f"decode+preprocess: {total_preprocess_ms:.2f} ms")
    print(f"forward mean:      {stats['mean_ms']:.2f} ms")
    print(f"forward std:       {stats['std_ms']:.2f} ms")
    print(f"forward min/max:   {stats['min_ms']:.2f} / {stats['max_ms']:.2f} ms")
    print(f"forward p50/p90:   {stats['p50_ms']:.2f} / {stats['p90_ms']:.2f} ms")
    print(f"forward p95:       {stats['p95_ms']:.2f} ms")
    print("======================\n")


if __name__ == "__main__":
    main()
