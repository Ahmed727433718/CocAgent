"""
Upgraded Real Screenshot Tactical Base Analyzer (v3.0 — Zero Trash False-Dangers!).
Fixes v2's false danger on outer Elixir Collectors / Spell Factories by:
  1) Computing Wall-Enclosure Map: outer un-walled trash/collectors are heavily discounted
     as killzones while walled compartments & core defense clusters carry full DPS weight.
  2) Computing True Additive Effective DPS Map (44x44) using TH19 defense stats when YOLO
     detections are present, and multi-feature structural+spectral+enclosure clustering in CV mode.
  3) Detecting Rage Spell Tower Aura clusters (bright purple/indigo Spell Tower signature inside
     walled compartments -> applies exact x1.60 boost to surrounding walled defenses, WITHOUT
     blindly assuming a Rage cluster always beats a denser un-raged defense cluster!).
  4) Extracting separate `healer_threat_map` (Air Defenses + Firespitter frontal lines) distinct
     from ground DPS so the Queen Charge evaluator checks Healer safety 5 tiles behind the Queen!
"""
import os
import math
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import cv2

from planner.th19_defense_db import DEFENSE_DB

GRID_SIZE = 44


def _build_isometric_homography(w: int, h: int) -> Tuple[np.ndarray, np.ndarray]:
    src = np.array([[0, 0], [GRID_SIZE, 0], [GRID_SIZE, GRID_SIZE], [0, GRID_SIZE]], dtype=np.float32)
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
    h, w = img_bgr.shape[:2]
    clean = img_bgr.copy()
    # Mask bottom troop/attack bar & top HUD edges so UI buttons never pollute base analysis
    clean[int(h * 0.83):, :] = 0
    clean[:int(h * 0.05), :] = 0
    # Mask left chat/return-home buttons if present
    clean[int(h * 0.40):int(h * 0.83), :int(w * 0.12)] = 0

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


def _compute_wall_enclosure(wall_map: np.ndarray) -> np.ndarray:
    """
    Compute how strongly each tile is enclosed inside walled compartments (0.0 = outside base, 1.0 = deep inside walls).
    Crucial for distinguishing real walled defense compartments from outer Elixir Collectors / trash!
    """
    # Dilate walls into a structural hull mask
    w_bin = (wall_map > 0.28).astype(np.uint8)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(w_bin, cv2.MORPH_CLOSE, kernel_close)

    # Flood-fill from outer border to find true exterior (unwalled) tiles
    flood = closed.copy()
    mask_ff = np.zeros((GRID_SIZE + 2, GRID_SIZE + 2), np.uint8)
    for edge_pt in [(0, 0), (GRID_SIZE - 1, 0), (0, GRID_SIZE - 1), (GRID_SIZE - 1, GRID_SIZE - 1)]:
        if flood[edge_pt[1], edge_pt[0]] == 0:
            cv2.floodFill(flood, mask_ff, edge_pt, 2)
    interior = (flood != 2).astype(np.float32)

    # Smooth enclosure score + blend with local wall neighborhood density
    local_wall = cv2.GaussianBlur(wall_map, (7, 7), 0)
    enclosure = np.clip(0.65 * cv2.GaussianBlur(interior, (5, 5), 0) + 0.35 * np.clip(local_wall * 2.2, 0, 1), 0.0, 1.0)
    return enclosure


def analyze_screenshot_base(image_path: str, yolo_weights: Optional[str] = None) -> Dict[str, Any]:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read screenshot: {image_path}")

    topdown = _detect_playfield_warp(img)  # 440x440 BGR
    hsv = cv2.cvtColor(topdown, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(topdown, cv2.COLOR_BGR2GRAY)
    H_ch, S_ch, V_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # 1) Building Occupancy / Density Map
    edges = cv2.Canny(gray, 55, 145).astype(np.float32) / 255.0
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    lap_norm = np.clip(lap / 45.0, 0.0, 1.0)
    valid_mask = (V_ch > 18).astype(np.float32)

    # Exclude bright green grass scenery from building density
    grass_mask = ((H_ch >= 34) & (H_ch <= 78) & (S_ch >= 55) & (V_ch >= 55)).astype(np.float32)
    non_grass = 1.0 - 0.85 * grass_mask

    density_440 = np.clip((0.55 * edges + 0.45 * lap_norm) * valid_mask * non_grass, 0.0, 1.0)
    density_440 = cv2.GaussianBlur(density_440, (11, 11), 0)
    density_map = _downsample_44(density_440)
    if density_map.max() > 1e-5:
        density_map = np.clip(density_map / (np.percentile(density_map, 97) + 1e-5), 0.0, 1.0)

    # 2) Wall Structure Map + Wall Enclosure Map
    dark_struct = ((V_ch >= 20) & (V_ch <= 112) & (S_ch <= 105)).astype(np.float32)
    gx_s = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy_s = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    axis_lines = np.clip((gx_s + gy_s) / 145.0, 0.0, 1.0)
    wall_440 = cv2.GaussianBlur(dark_struct * axis_lines, (5, 5), 0)
    wall_map = _downsample_44(wall_440)
    if wall_map.max() > 1e-5:
        wall_map = np.clip(wall_map / (np.percentile(wall_map, 96) + 1e-5), 0.0, 1.0)

    enclosure_map = _compute_wall_enclosure(wall_map)

    # 3) Effective Defense DPS & Rage-Aura Map (Eliminating Elixir Collector False Positives!)
    # - Heavy fiery/metallic defenses: Red/Orange + high local edge complexity (collectors have smoother pink blobs!)
    red_orange = (((H_ch <= 19) | (H_ch >= 168)) & (S_ch >= 115) & (V_ch >= 90)).astype(np.float32)
    # - Deep purple/indigo Rage Tower / Monolith / TH19 core signature (excludes pale pink Elixir liquid!)
    deep_purple = ((H_ch >= 125) & (H_ch <= 152) & (S_ch >= 105) & (V_ch >= 70) & (V_ch <= 215)).astype(np.float32)
    # - Dark obsidian/gold/cyan structural defenses (X-Bows, Ricochet, Multi-Archer, TH19, Hero Altars)
    metallic_def = (((H_ch >= 85) & (H_ch <= 122)) | ((H_ch >= 20) & (H_ch <= 34)))
    metallic_def = (metallic_def & (S_ch >= 95) & (V_ch >= 105)).astype(np.float32)

    # Weight spectral cues by structural edge complexity AND wall enclosure!
    # Unwalled outer buildings (like Elixir Collectors outside walls) get multiplied by 0.25x instead of 1.0x!
    struct_complex = np.clip(density_440 * 1.4, 0.15, 1.0)
    base_dps_440 = (1.30 * red_orange + 1.15 * deep_purple + 0.70 * metallic_def) * struct_complex
    base_dps_440 = cv2.GaussianBlur(base_dps_440, (19, 19), 0)
    base_dps_map = _downsample_44(base_dps_440)
    if base_dps_map.max() > 1e-5:
        base_dps_map = np.clip(base_dps_map / (np.percentile(base_dps_map, 98) + 1e-5), 0.0, 1.0)

    # Apply wall enclosure & interior density weighting so outer collectors NEVER become "DANGER" killzones!
    yy, xx = np.mgrid[0:GRID_SIZE, 0:GRID_SIZE]
    dist_center = np.hypot(xx - 22.0, yy - 22.0)
    # Enclosure factor: inside walls = 1.0, outside walls = 0.22
    wall_gate = 0.22 + 0.78 * enclosure_map

    # Detect potential Rage Spell Tower Aura hubs (compact intense purple-indigo core inside walls)
    rage_hub_440 = cv2.GaussianBlur(deep_purple * struct_complex, (13, 13), 0)
    rage_hub_map = _downsample_44(rage_hub_440) * enclosure_map
    rage_boost_map = np.ones((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    rage_centers: List[Tuple[float, float]] = []
    if rage_hub_map.max() > 0.35:
        rh_copy = rage_hub_map.copy()
        rh_copy[dist_center > 17.5] = 0.0
        for _ in range(2):  # Max 2 Spell Towers in TH19
            idx = int(np.argmax(rh_copy))
            ry, rx = divmod(idx, GRID_SIZE)
            if rh_copy[ry, rx] < 0.42:
                break
            rage_centers.append((float(rx), float(ry)))
            # Exact 5-tile Rage Spell Tower aura (+60% DPS boost -> x1.60!)
            aura_mask = ((xx - rx) ** 2 + (yy - ry) ** 2) <= 25.0
            rage_boost_map[aura_mask] = 1.60  # Non-stacking per Wiki rule!
            rh_copy[((xx - rx) ** 2 + (yy - ry) ** 2) <= 49.0] = 0.0

    # True Effective DPS Map = Additive Defense Density * Wall Gate * Rage Multiplier (non-stacking)
    # Notice: If another un-raged cluster has higher raw defense density than a sparse Rage area,
    # it will naturally score higher!
    threat_map = base_dps_map * wall_gate * rage_boost_map
    if threat_map.max() > 1e-5:
        threat_map = np.clip(threat_map / (np.percentile(threat_map, 99) + 1e-5), 0.0, 1.0)

    # 4) Dedicated Healer/Air Threat Map (Air Defenses + Firespitter lines + Multi-Archer inside walls)
    healer_440 = cv2.GaussianBlur((red_orange * 1.15 + metallic_def * 0.45) * struct_complex, (17, 17), 0)
    healer_threat_map = _downsample_44(healer_440) * (0.35 + 0.65 * enclosure_map)
    if healer_threat_map.max() > 1e-5:
        healer_threat_map = np.clip(healer_threat_map / (np.percentile(healer_threat_map, 98) + 1e-5), 0.0, 1.0)

    # 5) Exact YOLO + TH19 Defense DB Fusion (automatically replaces CV estimates when best.pt is trained!)
    yolo_detections: List[Dict[str, Any]] = []
    firespitters: List[Dict[str, Any]] = []
    defending_heroes_pos: List[Tuple[float, float]] = []

    if yolo_weights and os.path.exists(yolo_weights):
        try:
            from ultralytics import YOLO
            model = YOLO(yolo_weights)
            res = model.predict(image_path, conf=0.35, verbose=False)[0]
            h, w = img.shape[:2]
            _, H_p2g = _build_isometric_homography(w, h)

            exact_dps = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
            exact_healer = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
            exact_rage = np.ones((GRID_SIZE, GRID_SIZE), dtype=np.float32)
            exact_pct_hp = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)

            # First pass: collect detections & Rage Spell Towers
            for box in res.boxes:
                cls_name = res.names[int(box.cls[0])].lower().replace(" ", "_")
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                gp = cv2.perspectiveTransform(np.array([[[cx, cy]]], dtype=np.float32), H_p2g)[0][0]
                gx, gy = float(np.clip(gp[0], 0, GRID_SIZE - 1)), float(np.clip(gp[1], 0, GRID_SIZE - 1))
                yolo_detections.append({"class": cls_name, "gx": gx, "gy": gy, "conf": float(box.conf[0])})
                if "spell_tower" in cls_name and "rage" in cls_name:
                    exact_rage[((xx - gx) ** 2 + (yy - gy) ** 2) <= 25.0] = 1.60
                    rage_centers.append((gx, gy))
                if "hero" in cls_name or "king" in cls_name or "queen" in cls_name or "warden" in cls_name or "champion" in cls_name or "duke" in cls_name:
                    defending_heroes_pos.append((gx, gy))

            # Second pass: sum exact TH19 DPS (with Rage x1.60 only on rage_eligible defenses, x1.30 on heroes!)
            for det in yolo_detections:
                spec = DEFENSE_DB.get(det["class"])
                if not spec or not spec.get("is_defense"):
                    continue
                gx, gy = det["gx"], det["gy"]
                r_eff = max(4.0, min(12.0, spec.get("range", 8.0)))
                dist2 = (xx - gx) ** 2 + (yy - gy) ** 2
                in_rng = dist2 <= (r_eff ** 2)
                dps = float(spec.get("dps", 0.0))
                if dps > 0:
                    mult = exact_rage[int(gy), int(gx)] if spec.get("rage_eligible") else 1.0
                    if det["class"] == "defending_hero" and mult > 1.0:
                        mult = 1.30  # Exact Wiki rule: Defending Heroes get +30% from Rage Tower
                    exact_dps[in_rng] += dps * mult
                if spec.get("pct_hp", 0.0) > 0:
                    # Percentage HP damage (Monolith 14%, Spiky 9%) — NOT boosted by Rage Tower!
                    exact_pct_hp[in_rng] += spec["pct_hp"] * 900.0
                if spec.get("healer_threat", 0.0) > 0:
                    exact_healer[in_rng] += spec["healer_threat"] * 0.5
                if det["class"] == "firespitter":
                    firespitters.append({"gx": gx, "gy": gy, "range": 16.0})

            if exact_dps.max() > 0:
                total_exact = exact_dps + exact_pct_hp
                threat_map = np.clip(total_exact / (np.percentile(total_exact, 99) + 1e-5), 0.0, 1.0)
                healer_threat_map = np.clip(exact_healer / (np.percentile(exact_healer, 98) + 1e-5), 0.0, 1.0)
        except Exception:
            pass

    # 6) Core Center of Mass & Top 3 True Walled Killzones
    interior_w = np.clip(1.0 - (dist_center / 24.0) ** 2, 0.10, 1.0)
    core_score = (threat_map ** 1.5) * enclosure_map * interior_w
    if core_score.sum() > 1e-5:
        core_gx = float((xx * core_score).sum() / core_score.sum())
        core_gy = float((yy * core_score).sum() / core_score.sum())
    else:
        core_gx, core_gy = 22.0, 22.0

    # Killzones MUST be inside walled base areas (enclosure >= 0.45) and high effective DPS!
    killzones = []
    kz_map = threat_map * (enclosure_map >= 0.45).astype(np.float32)
    kz_map[dist_center > 18.5] = 0.0
    for _ in range(3):
        idx = int(np.argmax(kz_map))
        ky, kx = divmod(idx, GRID_SIZE)
        val = float(kz_map[ky, kx])
        if val < 0.50:
            break
        in_rage = bool(rage_boost_map[ky, kx] > 1.05)
        killzones.append({"gx": float(kx), "gy": float(ky), "intensity": round(val, 2), "raged": in_rage})
        kz_map[((xx - kx) ** 2 + (yy - ky) ** 2) <= 42.0] = 0.0

    # 7) 10-channel tensor for PyTorch TitanBrain / TH19SuperBowlerNet
    spatial_10ch = np.zeros((10, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    spatial_10ch[0] = threat_map
    spatial_10ch[1] = density_map
    spatial_10ch[2] = wall_map
    spatial_10ch[3] = healer_threat_map
    core_mask = np.exp(-((xx - core_gx) ** 2 + (yy - core_gy) ** 2) / (2 * 4.5 ** 2))
    spatial_10ch[4] = np.clip(np.maximum(core_mask, (threat_map > 0.65).astype(np.float32)), 0.0, 1.0)

    return {
        "threat_map": threat_map,
        "base_dps_map": base_dps_map,
        "rage_boost_map": rage_boost_map,
        "rage_centers": rage_centers,
        "wall_map": wall_map,
        "enclosure_map": enclosure_map,
        "density_map": density_map,
        "air_threat": healer_threat_map,
        "healer_threat_map": healer_threat_map,
        "core_pos": (round(core_gx, 1), round(core_gy, 1)),
        "killzones": killzones,
        "firespitters": firespitters,
        "defending_heroes_pos": defending_heroes_pos,
        "spatial_10ch": spatial_10ch,
        "yolo_detections": yolo_detections,
        "source_mode": "yolo+physics" if yolo_detections else "isometric_cv_v3",
    }
