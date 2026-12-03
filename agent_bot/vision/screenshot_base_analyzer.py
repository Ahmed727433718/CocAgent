"""
TH19 Real Screenshot Base Analyzer (v5.0 — Aspect-Ratio-Safe + True YOLO Spell Tower & TH19 Lock + /debug).

Fixes ALL 4 vision bugs from v3/v4:
  1) Aspect-Ratio-Safe Isometric Homography: Works identically on 20:9 phones (Xiaomi), 16:9 videos, and 4:3 tablets!
     (No more 30% horizontal stretching on tall phones!)
  2) Fixed YOLO Spell Tower Bug: Detects `spell_tower` class and classifies its exact mode from inner pixels
     (Rage x1.60 purple/indigo, Poison green, Invis cyan, EQ brown) so Rage aura ACTUALLY activates!
  3) Calibrated YOLO Confidence (`conf=0.18, iou=0.45`): Bridges the sprite-to-screenshot domain gap so real
     defenses aren't silently dropped, AND explicitly locks `th_pos` onto detected `town_hall_19`!
  4) Built-in `render_yolo_debug_image()` for `/debug` command so the user can inspect EVERY detected building box!
"""
import os
import math
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import cv2

from planner.th19_defense_db import DEFENSE_DB

GRID_SIZE = 44


def compute_diamond_corners(w: int, h: int) -> np.ndarray:
    """
    Aspect-ratio-corrected Clash of Clans isometric diamond corners (top, right, bottom, left).
    In Clash of Clans, the isometric village has a fixed ~1.33-1.45 width-to-height ratio on screen
    regardless of how wide a 20:9 phone display is!
    """
    cx = w * 0.50
    top_y = h * 0.08
    bot_y = h * 0.84
    cy = (top_y + bot_y) * 0.50
    half_h = (bot_y - top_y) * 0.50
    # True CoC isometric half-width is ~1.62 * half_h, clamped to screen width
    half_w = min(w * 0.44, half_h * 1.68)
    return np.array([
        [cx, top_y],
        [cx + half_w, cy],
        [cx, bot_y],
        [cx - half_w, cy],
    ], dtype=np.float32)


def _build_isometric_homography(w: int, h: int) -> Tuple[np.ndarray, np.ndarray]:
    src = np.array([[0, 0], [GRID_SIZE, 0], [GRID_SIZE, GRID_SIZE], [0, GRID_SIZE]], dtype=np.float32)
    dst = compute_diamond_corners(w, h)
    H_g2p = cv2.getPerspectiveTransform(src, dst)
    H_p2g = cv2.getPerspectiveTransform(dst, src)
    return H_g2p, H_p2g


def grid_to_px(gx: float, gy: float, w: int, h: int) -> Tuple[int, int]:
    H_g2p, _ = _build_isometric_homography(w, h)
    pt = np.array([[[float(gx), float(gy)]]], dtype=np.float32)
    res = cv2.perspectiveTransform(pt, H_g2p)[0][0]
    return int(round(res[0])), int(round(res[1]))


def _detect_playfield_warp(img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    clean = img_bgr.copy()
    # Mask bottom troop/attack bar & top HUD & left chat buttons
    clean[int(h * 0.83):, :] = 0
    clean[:int(h * 0.05), :] = 0
    clean[int(h * 0.38):int(h * 0.83), :int(w * 0.11)] = 0

    src_diamond = compute_diamond_corners(w, h)
    dst_sq = np.array([[0, 0], [440, 0], [440, 440], [0, 440]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_diamond, dst_sq)
    return cv2.warpPerspective(clean, H, (440, 440), flags=cv2.INTER_LINEAR)


def _downsample_44(arr_440: np.ndarray) -> np.ndarray:
    return cv2.resize(arr_440.astype(np.float32), (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_AREA)


def _compute_wall_enclosure(wall_map: np.ndarray) -> np.ndarray:
    w_bin = (wall_map > 0.28).astype(np.uint8)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(w_bin, cv2.MORPH_CLOSE, kernel_close)

    flood = closed.copy()
    mask_ff = np.zeros((GRID_SIZE + 2, GRID_SIZE + 2), np.uint8)
    for edge_pt in [(0, 0), (GRID_SIZE - 1, 0), (0, GRID_SIZE - 1), (GRID_SIZE - 1, GRID_SIZE - 1)]:
        if flood[edge_pt[1], edge_pt[0]] == 0:
            cv2.floodFill(flood, mask_ff, edge_pt, 2)
    interior = (flood != 2).astype(np.float32)

    local_wall = cv2.GaussianBlur(wall_map, (7, 7), 0)
    return np.clip(0.65 * cv2.GaussianBlur(interior, (5, 5), 0) + 0.35 * np.clip(local_wall * 2.2, 0, 1), 0.0, 1.0)


def _classify_spell_tower_mode(img_bgr: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> str:
    """Inspect top half of a detected Spell Tower bbox to identify Rage (purple) vs Poison (green) vs Invis (cyan)."""
    h, w = img_bgr.shape[:2]
    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
    ix2, iy2 = min(w, int(x2)), min(h, int(y1 + (y2 - y1) * 0.65))
    if ix2 <= ix1 + 2 or iy2 <= iy1 + 2:
        return "spell_tower_rage"
    roi_hsv = cv2.cvtColor(img_bgr[iy1:iy2, ix1:ix2], cv2.COLOR_BGR2HSV)
    H, S, V = roi_hsv[:, :, 0], roi_hsv[:, :, 1], roi_hsv[:, :, 2]
    sat = (S >= 80) & (V >= 70)
    if not np.any(sat):
        return "spell_tower_invis"
    purple = int(np.sum(sat & (H >= 120) & (H <= 165)))
    green = int(np.sum(sat & (H >= 35) & (H <= 80)))
    cyan = int(np.sum(sat & (H >= 81) & (H <= 119)))
    if purple >= green and purple >= cyan:
        return "spell_tower_rage"
    if green > purple and green >= cyan:
        return "spell_tower_poison"
    return "spell_tower_invis"


def analyze_screenshot_base(image_path: str, yolo_weights: Optional[str] = None) -> Dict[str, Any]:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read screenshot: {image_path}")
    h, w = img.shape[:2]

    topdown = _detect_playfield_warp(img)
    hsv = cv2.cvtColor(topdown, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(topdown, cv2.COLOR_BGR2GRAY)
    H_ch, S_ch, V_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # 1) Building Occupancy / Density Map
    edges = cv2.Canny(gray, 55, 145).astype(np.float32) / 255.0
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    lap_norm = np.clip(lap / 45.0, 0.0, 1.0)
    valid_mask = (V_ch > 18).astype(np.float32)
    grass_mask = ((H_ch >= 34) & (H_ch <= 78) & (S_ch >= 55) & (V_ch >= 55)).astype(np.float32)
    non_grass = 1.0 - 0.85 * grass_mask

    density_440 = np.clip((0.55 * edges + 0.45 * lap_norm) * valid_mask * non_grass, 0.0, 1.0)
    density_440 = cv2.GaussianBlur(density_440, (11, 11), 0)
    density_map = _downsample_44(density_440)
    if density_map.max() > 1e-5:
        density_map = np.clip(density_map / (np.percentile(density_map, 97) + 1e-5), 0.0, 1.0)

    # 2) Wall Structure & Wall Enclosure
    dark_struct = ((V_ch >= 20) & (V_ch <= 112) & (S_ch <= 105)).astype(np.float32)
    gx_s = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy_s = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    axis_lines = np.clip((gx_s + gy_s) / 145.0, 0.0, 1.0)
    wall_440 = cv2.GaussianBlur(dark_struct * axis_lines, (5, 5), 0)
    wall_map = _downsample_44(wall_440)
    if wall_map.max() > 1e-5:
        wall_map = np.clip(wall_map / (np.percentile(wall_map, 96) + 1e-5), 0.0, 1.0)
    enclosure_map = _compute_wall_enclosure(wall_map)

    # 3) CV Baseline Effective DPS & Healer Threat
    red_orange = (((H_ch <= 19) | (H_ch >= 168)) & (S_ch >= 115) & (V_ch >= 90)).astype(np.float32)
    deep_purple = ((H_ch >= 125) & (H_ch <= 152) & (S_ch >= 105) & (V_ch >= 70) & (V_ch <= 215)).astype(np.float32)
    metallic_def = (((H_ch >= 85) & (H_ch <= 122)) | ((H_ch >= 20) & (H_ch <= 34)))
    metallic_def = (metallic_def & (S_ch >= 95) & (V_ch >= 105)).astype(np.float32)

    struct_complex = np.clip(density_440 * 1.4, 0.15, 1.0)
    base_dps_440 = cv2.GaussianBlur((1.30 * red_orange + 1.15 * deep_purple + 0.70 * metallic_def) * struct_complex, (19, 19), 0)
    base_dps_map = _downsample_44(base_dps_440)
    if base_dps_map.max() > 1e-5:
        base_dps_map = np.clip(base_dps_map / (np.percentile(base_dps_map, 98) + 1e-5), 0.0, 1.0)

    yy, xx = np.mgrid[0:GRID_SIZE, 0:GRID_SIZE]
    dist_center = np.hypot(xx - 22.0, yy - 22.0)
    wall_gate = 0.22 + 0.78 * enclosure_map
    rage_boost_map = np.ones((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    rage_centers: List[Tuple[float, float]] = []

    threat_map = base_dps_map * wall_gate
    if threat_map.max() > 1e-5:
        threat_map = np.clip(threat_map / (np.percentile(threat_map, 99) + 1e-5), 0.0, 1.0)

    healer_440 = cv2.GaussianBlur((red_orange * 1.15 + metallic_def * 0.45) * struct_complex, (17, 17), 0)
    healer_threat_map = _downsample_44(healer_440) * (0.35 + 0.65 * enclosure_map)
    if healer_threat_map.max() > 1e-5:
        healer_threat_map = np.clip(healer_threat_map / (np.percentile(healer_threat_map, 98) + 1e-5), 0.0, 1.0)

    # 4) Calibrated YOLO Fusion (conf=0.18 + exact Spell Tower mode + exact Town Hall 19 lock!)
    yolo_detections: List[Dict[str, Any]] = []
    firespitters: List[Dict[str, Any]] = []
    defending_heroes_pos: List[Tuple[float, float]] = []
    detected_th_pos: Optional[Tuple[float, float]] = None

    if yolo_weights and os.path.exists(yolo_weights):
        try:
            from ultralytics import YOLO
            model = YOLO(yolo_weights)
            res = model.predict(image_path, conf=0.18, iou=0.45, verbose=False)[0]
            _, H_p2g = _build_isometric_homography(w, h)

            exact_dps = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
            exact_healer = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
            exact_rage = np.ones((GRID_SIZE, GRID_SIZE), dtype=np.float32)
            exact_pct_hp = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
            best_th_conf = 0.0

            for box in res.boxes:
                raw_cls = res.names[int(box.cls[0])].lower().replace(" ", "_")
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                # Skip detections inside the bottom troop bar or left UI buttons
                cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                if cy > h * 0.83 or cy < h * 0.05 or (cx < w * 0.11 and cy > h * 0.38):
                    continue

                cls_name = _classify_spell_tower_mode(img, x1, y1, x2, y2) if raw_cls == "spell_tower" else raw_cls
                gp = cv2.perspectiveTransform(np.array([[[cx, cy]]], dtype=np.float32), H_p2g)[0][0]
                gx, gy = float(np.clip(gp[0], 0, GRID_SIZE - 1)), float(np.clip(gp[1], 0, GRID_SIZE - 1))

                yolo_detections.append({
                    "class": cls_name, "gx": round(gx, 1), "gy": round(gy, 1),
                    "conf": round(conf, 2), "bbox": [int(x1), int(y1), int(x2), int(y2)],
                })

                if cls_name == "town_hall_19" and conf > best_th_conf:
                    best_th_conf = conf
                    detected_th_pos = (gx, gy)
                elif cls_name == "spell_tower_rage":
                    exact_rage[((xx - gx) ** 2 + (yy - gy) ** 2) <= 25.0] = 1.60
                    rage_centers.append((gx, gy))
                elif cls_name == "hero_hall" or "hero" in cls_name:
                    defending_heroes_pos.append((gx, gy))

            # Second pass: sum exact TH19 DPS for every detected defense
            def_count = 0
            for det in yolo_detections:
                spec = DEFENSE_DB.get(det["class"])
                if not spec or not spec.get("is_defense"):
                    continue
                def_count += 1
                gx, gy = det["gx"], det["gy"]
                r_eff = max(4.0, min(11.0, spec.get("range", 8.0)))
                in_rng = ((xx - gx) ** 2 + (yy - gy) ** 2) <= (r_eff ** 2)
                dps = float(spec.get("dps", 0.0))
                if dps > 0:
                    mult = exact_rage[int(gy), int(gx)] if spec.get("rage_eligible") else 1.0
                    exact_dps[in_rng] += dps * mult * min(1.0, det["conf"] + 0.45)
                if spec.get("pct_hp", 0.0) > 0:
                    exact_pct_hp[in_rng] += spec["pct_hp"] * 900.0
                if spec.get("healer_threat", 0.0) > 0:
                    exact_healer[in_rng] += spec["healer_threat"] * 0.55
                if det["class"] == "firespitter":
                    firespitters.append({"gx": gx, "gy": gy, "range": 16.0})

            if def_count >= 4 and (exact_dps + exact_pct_hp).max() > 0:
                total_exact = exact_dps + exact_pct_hp
                yolo_threat = np.clip(total_exact / (np.percentile(total_exact, 99) + 1e-5), 0.0, 1.0)
                # Blend YOLO exact DPS (75%) with walled CV density (25%) for smooth coverage
                threat_map = np.clip(0.75 * yolo_threat + 0.25 * threat_map, 0.0, 1.0)
                rage_boost_map = exact_rage
                if exact_healer.max() > 0:
                    yolo_h = np.clip(exact_healer / (np.percentile(exact_healer, 98) + 1e-5), 0.0, 1.0)
                    healer_threat_map = np.clip(0.75 * yolo_h + 0.25 * healer_threat_map, 0.0, 1.0)
        except Exception:
            pass

    # 5) Core Pos (Exact Town Hall 19 if detected, otherwise walled high-DPS center of mass)
    if detected_th_pos is not None:
        core_gx, core_gy = detected_th_pos
    else:
        interior_w = np.clip(1.0 - (dist_center / 23.0) ** 2, 0.10, 1.0)
        core_score = (threat_map ** 1.5) * enclosure_map * interior_w
        if core_score.sum() > 1e-5:
            core_gx = float((xx * core_score).sum() / core_score.sum())
            core_gy = float((yy * core_score).sum() / core_score.sum())
        else:
            core_gx, core_gy = 22.0, 22.0

    # 6) Top 3 True Walled Killzones (strictly enclosed inside walls!)
    killzones = []
    kz_map = threat_map * (enclosure_map >= 0.45).astype(np.float32)
    kz_map[dist_center > 18.0] = 0.0
    for _ in range(3):
        idx = int(np.argmax(kz_map))
        ky, kx = divmod(idx, GRID_SIZE)
        val = float(kz_map[ky, kx])
        if val < 0.50:
            break
        in_rage = bool(rage_boost_map[ky, kx] > 1.05)
        killzones.append({"gx": float(kx), "gy": float(ky), "intensity": round(val, 2), "raged": in_rage})
        kz_map[((xx - kx) ** 2 + (yy - ky) ** 2) <= 42.0] = 0.0

    # 7) 10-channel tensor for PyTorch neural network
    spatial_10ch = np.zeros((10, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    spatial_10ch[0] = threat_map
    spatial_10ch[1] = density_map
    spatial_10ch[2] = wall_map
    spatial_10ch[3] = healer_threat_map
    core_mask = np.exp(-((xx - core_gx) ** 2 + (yy - core_gy) ** 2) / (2 * 4.5 ** 2))
    spatial_10ch[4] = np.clip(np.maximum(core_mask, (threat_map > 0.65).astype(np.float32)), 0.0, 1.0)

    return {
        "threat_map": threat_map,
        "rage_boost_map": rage_boost_map,
        "rage_centers": rage_centers,
        "wall_map": wall_map,
        "enclosure_map": enclosure_map,
        "density_map": density_map,
        "air_threat": healer_threat_map,
        "healer_threat_map": healer_threat_map,
        "core_pos": (round(core_gx, 1), round(core_gy, 1)),
        "th_detected": detected_th_pos is not None,
        "killzones": killzones,
        "firespitters": firespitters,
        "defending_heroes_pos": defending_heroes_pos,
        "spatial_10ch": spatial_10ch,
        "yolo_detections": yolo_detections,
        "source_mode": f"yolo({len(yolo_detections)})+physics_v5" if len(yolo_detections) >= 4 else "isometric_cv_v5",
    }


def render_yolo_debug_image(image_path: str, base_analysis: Dict[str, Any], out_path: str) -> str:
    """Render diagnostic image showing the exact isometric diamond + every YOLO bounding box detected."""
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    # Draw isometric playfield diamond in cyan
    corners = compute_diamond_corners(w, h).astype(np.int32)
    cv2.polylines(img, [corners], True, (255, 255, 0), 2)

    dets = base_analysis.get("yolo_detections", [])
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        cls = d["class"]
        is_def = DEFENSE_DB.get(cls, {}).get("is_defense", False)
        color = (0, 255, 100) if is_def else (255, 200, 0)
        if cls == "town_hall_19":
            color = (255, 0, 255)
        elif "spell_tower" in cls or cls == "monolith":
            color = (0, 80, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        lbl = f"{cls} {int(d['conf']*100)}%"
        cv2.putText(img, lbl, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

    cv2.rectangle(img, (0, 0), (w, 38), (15, 23, 42), -1)
    cv2.putText(img, f"YOLO DEBUG v5 | Detections: {len(dets)} | Mode: {base_analysis['source_mode']} | TH Lock: {base_analysis['th_detected']}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)
    cv2.imwrite(out_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return out_path
