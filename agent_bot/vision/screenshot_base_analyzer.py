"""
Real Screenshot Tactical Base Analyzer for Clash of Clans TH19.
Replaces the old dummy hash("base.jpg") synthetic diamond generator!

Works in two modes:
  1) YOLO Mode (if YOLO_WEIGHTS best.pt exists): uses exact detected TH19 classes + coordinates.
  2) Direct Isometric Computer-Vision Mode (always available, zero external weights needed):
     Projects the actual uploaded screenshot onto the 44x44 isometric Clash of Clans playfield
     and extracts:
       - threat_map (44x44): High-DPS defense clusters (Inferno, Scattershot, Monolith, Firespitter, TH19, X-Bow, AD)
       - wall_map   (44x44): Dark isometric wall lines & compartment boundaries
       - density_map(44x44): Building vs open-grass occupancy (crucial for funneling!)
       - core_pos   (gx,gy): Estimated Town Hall / Heavy Core center of mass
       - air_threat (44x44): Air Defense / Sweeper / Firespitter pressure zones (for Healer safety)
       - spatial_10ch (10,44,44): Compatible with TitanBrain / TH19SuperBowlerNet PyTorch models!
"""
import os
import math
from typing import Dict, Any, Tuple, Optional
import numpy as np
import cv2

GRID_SIZE = 44


def _build_isometric_homography(w: int, h: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Standard Clash of Clans isometric diamond mapping (44x44 grid <-> image pixels).
    Returns (H_grid_to_px, H_px_to_grid).
    """
    src = np.array([[0, 0], [GRID_SIZE, 0], [GRID_SIZE, GRID_SIZE], [0, GRID_SIZE]], dtype=np.float32)
    # Clash of Clans zoomed-out screenshot diamond corners (top, right, bottom, left)
    dst = np.array([
        [w * 0.50, h * 0.08],
        [w * 0.94, h * 0.48],
        [w * 0.50, h * 0.86],
        [w * 0.06, h * 0.48],
    ], dtype=np.float32)
    H_g2p = cv2.getPerspectiveTransform(src, dst)
    H_p2g = cv2.getPerspectiveTransform(dst, src)
    return H_g2p, H_p2g


def grid_to_px(gx: float, gy: float, w: int, h: int) -> Tuple[int, int]:
    H_g2p, _ = _build_isometric_homography(w, h)
    pt = np.array([[[float(gx), float(gy)]]], dtype=np.float32)
    res = cv2.perspectiveTransform(pt, H_g2p)[0][0]
    return int(round(res[0])), int(round(res[1]))


def _detect_playfield_warp(img_bgr: np.ndarray) -> np.ndarray:
    """Warp the isometric base diamond from the screenshot into a top-down 440x440 canonical square."""
    h, w = img_bgr.shape[:2]
    # Mask bottom troop bar (bottom ~16% of screen) so UI icons never pollute the grid
    clean = img_bgr.copy()
    clean[int(h * 0.83):, :] = 0
    clean[:int(h * 0.06), :] = 0

    src_diamond = np.array([
        [w * 0.50, h * 0.08],
        [w * 0.94, h * 0.48],
        [w * 0.50, h * 0.84],
        [w * 0.06, h * 0.48],
    ], dtype=np.float32)
    dst_sq = np.array([[0, 0], [440, 0], [440, 440], [0, 440]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_diamond, dst_sq)
    return cv2.warpPerspective(clean, H, (440, 440), flags=cv2.INTER_LINEAR)


def _downsample_44(arr_440: np.ndarray) -> np.ndarray:
    return cv2.resize(arr_440.astype(np.float32), (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_AREA)


def analyze_screenshot_base(image_path: str, yolo_weights: Optional[str] = None) -> Dict[str, Any]:
    """
    Analyze a real Clash of Clans screenshot and return a rich 44x44 tactical map + 10-ch neural tensor.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read screenshot: {image_path}")

    topdown = _detect_playfield_warp(img)  # 440x440 BGR
    hsv = cv2.cvtColor(topdown, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(topdown, cv2.COLOR_BGR2GRAY)

    H_ch, S_ch, V_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # 1) Building Occupancy / Density Map:
    # Buildings have high local texture/edges and non-uniform color compared to background grass/scenery.
    edges = cv2.Canny(gray, 55, 145).astype(np.float32) / 255.0
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    lap_norm = np.clip(lap / 45.0, 0.0, 1.0)
    valid_mask = (V_ch > 18).astype(np.float32)

    density_440 = np.clip((0.55 * edges + 0.45 * lap_norm) * valid_mask, 0.0, 1.0)
    density_440 = cv2.GaussianBlur(density_440, (11, 11), 0)
    density_map = _downsample_44(density_440)
    if density_map.max() > 1e-5:
        density_map = np.clip(density_map / (np.percentile(density_map, 97) + 1e-5), 0.0, 1.0)

    # 2) Wall Structure Map:
    # TH19 walls are dark metallic/obsidian blocks forming crisp rectilinear lines in top-down space!
    dark_struct = ((V_ch >= 22) & (V_ch <= 115) & (S_ch <= 110)).astype(np.float32)
    gx_sobel = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy_sobel = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    axis_lines = np.clip((gx_sobel + gy_sobel) / 140.0, 0.0, 1.0)
    wall_440 = dark_struct * axis_lines
    wall_440 = cv2.GaussianBlur(wall_440, (5, 5), 0)
    wall_map = _downsample_44(wall_440)
    if wall_map.max() > 1e-5:
        wall_map = np.clip(wall_map / (np.percentile(wall_map, 96) + 1e-5), 0.0, 1.0)

    # 3) High-DPS Defense Threat Map:
    # TH19 key defenses emit distinct high-saturation glowing cores:
    # - Red/Orange glow: Infernos, Scattershots, Firespitters, Revenge Tower, X-Bows, Air Defenses
    # - Purple/Magenta glow: Monolith, Dark Elixir/Spell Towers, Wizard/Firecracker/Multi-Gear
    # - Bright Gold/Cyan glow: Town Hall 19, Eagle/Giga, Heroes, Tesla/Guardian
    red_orange = (((H_ch <= 22) | (H_ch >= 165)) & (S_ch >= 115) & (V_ch >= 95)).astype(np.float32)
    purple_mag = ((H_ch >= 125) & (H_ch <= 165) & (S_ch >= 95) & (V_ch >= 85)).astype(np.float32)
    gold_cyan = (((H_ch >= 22) & (H_ch <= 38)) | ((H_ch >= 82) & (H_ch <= 112)))
    gold_cyan = (gold_cyan & (S_ch >= 110) & (V_ch >= 120)).astype(np.float32)

    raw_threat_440 = (1.35 * red_orange + 1.25 * purple_mag + 0.75 * gold_cyan) * (0.4 + 0.6 * density_440)
    raw_threat_440 = cv2.GaussianBlur(raw_threat_440, (17, 17), 0)
    threat_map = _downsample_44(raw_threat_440)
    if threat_map.max() > 1e-5:
        threat_map = np.clip(threat_map / (np.percentile(threat_map, 98) + 1e-5), 0.0, 1.0)

    # 4) Air/Healer Threat Map (Air Defenses + Firespitters + Red/Cyan high-intensity towers)
    air_440 = cv2.GaussianBlur(red_orange * 1.1 + gold_cyan * 0.5, (15, 15), 0)
    air_threat = _downsample_44(air_440)
    if air_threat.max() > 1e-5:
        air_threat = np.clip(air_threat / (np.percentile(air_threat, 98) + 1e-5), 0.0, 1.0)

    # 5) Optional YOLO Override / Fusion if trained best.pt exists
    yolo_detections = []
    if yolo_weights and os.path.exists(yolo_weights):
        try:
            from ultralytics import YOLO
            model = YOLO(yolo_weights)
            res = model.predict(image_path, conf=0.35, verbose=False)[0]
            h, w = img.shape[:2]
            _, H_p2g = _build_isometric_homography(w, h)
            high_dps_names = {
                "town_hall_19": 1.0, "monolith": 1.0, "inferno_tower": 0.95,
                "scattershot": 0.90, "firespitter": 0.90, "revenge_tower": 0.85,
                "spiky_tower": 0.85, "firecracker_tower": 0.85, "x_bow": 0.75,
                "spell_tower": 0.80, "ricochet_cannon": 0.75, "multi_archer_tower": 0.75,
            }
            for box in res.boxes:
                cls_name = res.names[int(box.cls[0])].lower()
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                gp = cv2.perspectiveTransform(np.array([[[cx, cy]]], dtype=np.float32), H_p2g)[0][0]
                gx, gy = int(np.clip(gp[0], 0, GRID_SIZE - 1)), int(np.clip(gp[1], 0, GRID_SIZE - 1))
                yolo_detections.append({"class": cls_name, "gx": gx, "gy": gy, "conf": float(box.conf[0])})
                w_dps = high_dps_names.get(cls_name, 0.4)
                y0, y1_ = max(0, gy - 2), min(GRID_SIZE, gy + 3)
                x0, x1_ = max(0, gx - 2), min(GRID_SIZE, gx + 3)
                threat_map[y0:y1_, x0:x1_] = np.maximum(threat_map[y0:y1_, x0:x1_], w_dps)
                if "air_defense" in cls_name or "firespitter" in cls_name:
                    air_threat[y0:y1_, x0:x1_] = 1.0
        except Exception:
            pass

    # 6) Core Center of Mass (Town Hall / heaviest defense cluster)
    # Weight interior cells slightly higher to find the true base core (not outer decorations)
    yy, xx = np.mgrid[0:GRID_SIZE, 0:GRID_SIZE]
    dist_center = np.hypot(xx - 22.0, yy - 22.0)
    interior_w = np.clip(1.0 - (dist_center / 26.0) ** 2, 0.15, 1.0)
    core_score = (threat_map ** 1.6) * (0.4 + 0.6 * density_map) * interior_w
    if core_score.sum() > 1e-5:
        core_gx = float((xx * core_score).sum() / core_score.sum())
        core_gy = float((yy * core_score).sum() / core_score.sum())
    else:
        core_gx, core_gy = 22.0, 22.0

    # Locate top 3 lethal killzone hotspots (used to warn against Queen graveyards!)
    killzones = []
    t_copy = threat_map.copy()
    t_copy[dist_center > 20.5] = 0.0
    for _ in range(3):
        idx = int(np.argmax(t_copy))
        ky, kx = divmod(idx, GRID_SIZE)
        val = float(t_copy[ky, kx])
        if val < 0.45:
            break
        killzones.append({"gx": float(kx), "gy": float(ky), "intensity": round(val, 2)})
        # Suppress neighborhood (radius 6 tiles)
        mask_nb = ((xx - kx) ** 2 + (yy - ky) ** 2) <= 36
        t_copy[mask_nb] = 0.0

    # 7) Build 10-channel (10, 44, 44) neural tensor compatible with TitanBrain / TH19SuperBowlerNet
    spatial_10ch = np.zeros((10, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    spatial_10ch[0] = threat_map
    spatial_10ch[1] = density_map
    spatial_10ch[2] = wall_map
    spatial_10ch[3] = air_threat
    # Ch4: Core / High-Value zones
    core_mask = np.exp(-((xx - core_gx) ** 2 + (yy - core_gy) ** 2) / (2 * 4.5 ** 2))
    spatial_10ch[4] = np.clip(np.maximum(core_mask, (threat_map > 0.65).astype(np.float32)), 0.0, 1.0)

    return {
        "threat_map": threat_map,
        "wall_map": wall_map,
        "density_map": density_map,
        "air_threat": air_threat,
        "core_pos": (round(core_gx, 1), round(core_gy, 1)),
        "killzones": killzones,
        "spatial_10ch": spatial_10ch,
        "yolo_detections": yolo_detections,
        "source_mode": "yolo+cv" if yolo_detections else "isometric_cv",
    }
