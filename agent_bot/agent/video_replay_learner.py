"""
Lightweight Pro Video Replay Feature Extractor (v5.0).
Extracts the clean base frame + pro opening & main-push deployment angles from any MP4 replay
using frame-difference motion localization, and saves a tiny ~4 KB JSON record inside `pro_replays/`
so ALL pro video training is preserved forever via `/export` & `/save` without keeping large MP4s!
"""
import os
import json
import math
import time
from typing import Dict, Any, Optional
import numpy as np
import cv2

from vision.screenshot_base_analyzer import analyze_screenshot_base, _build_isometric_homography


def extract_pro_replay_to_json(
    mp4_path: str,
    out_json_path: str,
    yolo_weights: Optional[str] = None,
) -> Dict[str, Any]:
    cap = cv2.VideoCapture(mp4_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {mp4_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 4.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / max(1.0, fps)

    def _read_at(sec: float):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(min(total_frames - 1, max(0, sec * fps))))
        ok, frame = cap.read()
        return frame if ok else None

    # 1) Grab clean scout frame (t=3s) for YOLO + Base Analysis
    f_scout = _read_at(min(3.0, duration * 0.05))
    if f_scout is None:
        cap.release()
        raise RuntimeError("Empty video stream")

    tmp_img = out_json_path + ".scout.jpg"
    cv2.imwrite(tmp_img, f_scout, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    base = analyze_screenshot_base(tmp_img, yolo_weights=yolo_weights)
    try:
        os.remove(tmp_img)
    except Exception:
        pass

    h, w = f_scout.shape[:2]
    _, H_p2g = _build_isometric_homography(w, h)

    def _motion_angle_between(t1: float, t2: float) -> float:
        a, b = _read_at(t1), _read_at(t2)
        if a is None or b is None:
            return 180.0
        diff = cv2.absdiff(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY))
        # Mask HUD & bottom troop bar
        diff[int(h * 0.82):, :] = 0
        diff[:int(h * 0.08), :] = 0
        _, mask = cv2.threshold(diff, 35, 255, cv2.THRESH_BINARY)
        ys, xs = np.where(mask > 0)
        if len(xs) < 25:
            return 180.0
        cx, cy = float(np.median(xs)), float(np.median(ys))
        gp = cv2.perspectiveTransform(np.array([[[cx, cy]]], dtype=np.float32), H_p2g)[0][0]
        ang = (math.degrees(math.atan2(gp[1] - 22.0, gp[0] - 22.0)) + 360.0) % 360.0
        return round(ang, 1)

    # Opening phase (~8s -> 22s) and Main Push phase (~34s -> 52s)
    qc_angle = _motion_angle_between(min(8.0, duration * 0.10), min(22.0, duration * 0.25))
    push_angle = _motion_angle_between(min(34.0, duration * 0.35), min(52.0, duration * 0.55))
    cap.release()

    record = {
        "source_video": os.path.basename(mp4_path),
        "duration_sec": round(duration, 1),
        "qc_angle_deg": qc_angle,
        "push_angle_deg": push_angle,
        "source_mode": base["source_mode"],
        "core_pos": base["core_pos"],
        "killzones": base["killzones"],
        "extracted_at": time.time(),
    }
    os.makedirs(os.path.dirname(out_json_path) or ".", exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    return record
