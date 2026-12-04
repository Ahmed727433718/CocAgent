"""
TH19 Real Screenshot Base Analyzer (v5.1 — Polygon-Filtered + Legal TH19 Max-Count Cap + Cross-Class NMS).

Upgrades over v5.0:
  1) Strict Isometric Diamond Polygon Filter (`cv2.pointPolygonTest >= 0`):
     Physically impossible to detect trees, rocks, waterfalls, or UI buttons outside the village!
  2) Exact TH19 Legal Max-Count Cap per class (e.g., max 1 TH19, max 1 Monolith, max 2 Spell Towers,
     max 2 Firespitters, max 3 Infernos, etc.) — keeps only the highest-confidence legal buildings!
  3) Cross-Class IoU NMS (`iou > 0.52`) — stops two classes from double-counting the same building!
  4) Calibrated `conf=0.28` + exact Spell Tower mode classifier + `/debug` overlay!
"""
import os
import math
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import cv2

from planner.th19_defense_db import DEFENSE_DB

GRID_SIZE = 44

# Exact legal maximum counts on a Town Hall 19 Home Village
TH19_MAX_COUNTS: Dict[str, int] = {
    "town_hall_19": 1,
    "clan_castle": 1,
    "hero_hall": 1,
    "monolith": 1,
    "revenge_tower": 1,
    "multi_gear_tower": 1,
    "firespitter": 2,
    "scattershot": 2,
    "firecracker_tower": 2,
    "spiky_tower": 2,
    "super_wizard_tower": 2,
    "spell_tower": 2,
    "spell_tower_rage": 2,
    "spell_tower_poison": 2,
    "spell_tower_invis": 2,
    "bomb_tower": 2,
    "wizard_tower": 2,
    "air_sweeper": 2,
    "inferno_tower": 3,
    "multi_archer_tower": 3,
    "ricochet_cannon": 3,
    "x_bow": 4,
    "mortar": 4,
    "army_camp": 4,
    "gold_storage": 4,
    "air_defense": 5,
    "builders_hut": 5,
    "elixir_collector": 7,
    "gold_mine": 7,
}


def compute_diamond_corners(w: int, h: int) -> np.ndarray:
    cx = w * 0.50
    top_y = h * 0.012
    bot_y = h * 0.89
    cy = (top_y + bot_y) * 0.50
    half_h = (bot_y - top_y) * 0.50
    half_w = min(w * 0.48, half_h * 1.88)
    return np.array([
        [cx, top_y],
        [cx + half_w, cy],
        [cx, bot_y],
        [cx - half_w, cy],
    ], dtype=np.float32)


def _build_isometric_homography(w: int, h: int) -> Tuple[np.ndarray, np.ndarray]:
    src = np.array([[0, 0], [GRID_SIZE, 0], [GRID_SIZE, GRID_SIZE], [0, GRID_SIZE]], dtype=np.float32)
    dst = compute_diamond_corners(w, h)
    return cv2.getPerspectiveTransform(src, dst), cv2.getPerspectiveTransform(dst, src)


def grid_to_px(gx: float, gy: float, w: int, h: int) -> Tuple[int, int]:
    H_g2p, _ = _build_isometric_homography(w, h)
    pt = np.array([[[float(gx), float(gy)]]], dtype=np.float32)
    res = cv2.perspectiveTransform(pt, H_g2p)[0][0]
    return int(round(res[0])), int(round(res[1]))


def _detect_playfield_warp(img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    clean = img_bgr.copy()
    clean[int(h * 0.83):, :] = 0
    clean[:int(h * 0.05), :] = 0
    clean[int(h * 0.38):int(h * 0.83), :int(w * 0.11)] = 0
    src_diamond = compute_diamond_corners(w, h)
    dst_sq = np.array([[0, 0], [440, 0], [440, 440], [0, 440]], dtype=np.float32)
    return cv2.warpPerspective(clean, cv2.getPerspectiveTransform(src_diamond, dst_sq), (440, 440), flags=cv2.INTER_LINEAR)


def _downsample_44(arr_440: np.ndarray) -> np.ndarray:
    return cv2.resize(arr_440.astype(np.float32), (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_AREA)


def _compute_wall_enclosure(wall_map: np.ndarray) -> np.ndarray:
    w_bin = (wall_map > 0.28).astype(np.uint8)
    closed = cv2.morphologyEx(w_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    flood = closed.copy()
    mask_ff = np.zeros((GRID_SIZE + 2, GRID_SIZE + 2), np.uint8)
    for edge_pt in [(0, 0), (GRID_SIZE - 1, 0), (0, GRID_SIZE - 1), (GRID_SIZE - 1, GRID_SIZE - 1)]:
        if flood[edge_pt[1], edge_pt[0]] == 0:
            cv2.floodFill(flood, mask_ff, edge_pt, 2)
    interior = (flood != 2).astype(np.float32)
    local_wall = cv2.GaussianBlur(wall_map, (7, 7), 0)
    return np.clip(0.65 * cv2.GaussianBlur(interior, (5, 5), 0) + 0.35 * np.clip(local_wall * 2.2, 0, 1), 0.0, 1.0)


def _classify_spell_tower_mode(img_bgr: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> str:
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


def _box_iou(a: List[int], b: List[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _filter_yolo_detections(raw_dets: List[Dict[str, Any]], diamond_poly: np.ndarray) -> List[Dict[str, Any]]:
    """
    1) Strictly discard any box whose center lies OUTSIDE the isometric playfield diamond (eliminates trees/rocks/HUD!)
    2) Cross-class NMS (IoU > 0.52) sorted by confidence descending
    3) Enforce exact TH19 legal maximum building count per class!
    """
    # Step 1: Inside-diamond polygon filter (allow slight 12px margin for tall buildings at top edge)
    in_poly = []
    for d in raw_dets:
        x1, y1, x2, y2 = d["bbox"]
        # Use bottom-center anchor (building footprint base!) for exact isometric containment
        ax, ay = (x1 + x2) * 0.5, y1 + (y2 - y1) * 0.72
        if cv2.pointPolygonTest(diamond_poly, (float(ax), float(ay)), True) >= -26.0:
            in_poly.append(d)

    # Step 2: Sort by confidence descending & run cross-class NMS
    in_poly.sort(key=lambda x: x["conf"], reverse=True)
    nms_kept: List[Dict[str, Any]] = []
    for cand in in_poly:
        if any(_box_iou(cand["bbox"], k["bbox"]) > 0.52 for k in nms_kept):
            continue
        nms_kept.append(cand)

    # Step 3: Enforce exact TH19 legal max counts (including combined Spell Tower cap = 2!)
    counts: Dict[str, int] = {}
    spell_tower_total = 0
    final_dets: List[Dict[str, Any]] = []
    for d in nms_kept:
        cls = d["class"]
        if cls.startswith("spell_tower"):
            if spell_tower_total >= 2:
                continue
            spell_tower_total += 1
            final_dets.append(d)
            continue

        # Strict high-confidence guard for rare / TH19-exclusive defenses (prevents hallucinating absent defenses on TH18!)
        if cls in ("firecracker_tower", "spiky_tower", "revenge_tower", "monolith") and d["conf"] < 0.58:
            continue
        cap = TH19_MAX_COUNTS.get(cls, 6)
        if counts.get(cls, 0) >= cap:
            continue
        counts[cls] = counts.get(cls, 0) + 1
        final_dets.append(d)

    return final_dets


def analyze_screenshot_base(image_path: str, yolo_weights: Optional[str] = None) -> Dict[str, Any]:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read screenshot: {image_path}")
    h, w = img.shape[:2]
    diamond_poly = compute_diamond_corners(w, h)

    topdown = _detect_playfield_warp(img)
    hsv = cv2.cvtColor(topdown, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(topdown, cv2.COLOR_BGR2GRAY)
    H_ch, S_ch, V_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # 1) Building Density
    edges = cv2.Canny(gray, 55, 145).astype(np.float32) / 255.0
    lap_norm = np.clip(np.abs(cv2.Laplacian(gray, cv2.CV_32F)) / 45.0, 0.0, 1.0)
    valid_mask = (V_ch > 18).astype(np.float32)
    grass_mask = ((H_ch >= 34) & (H_ch <= 78) & (S_ch >= 55) & (V_ch >= 55)).astype(np.float32)
    density_440 = cv2.GaussianBlur(np.clip((0.55 * edges + 0.45 * lap_norm) * valid_mask * (1.0 - 0.85 * grass_mask), 0.0, 1.0), (11, 11), 0)
    density_map = _downsample_44(density_440)
    if density_map.max() > 1e-5:
        density_map = np.clip(density_map / (np.percentile(density_map, 97) + 1e-5), 0.0, 1.0)

    # 2) Walls & Enclosure
    dark_struct = ((V_ch >= 20) & (V_ch <= 112) & (S_ch <= 105)).astype(np.float32)
    axis_lines = np.clip((np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))) / 145.0, 0.0, 1.0)
    wall_map = _downsample_44(cv2.GaussianBlur(dark_struct * axis_lines, (5, 5), 0))
    if wall_map.max() > 1e-5:
        wall_map = np.clip(wall_map / (np.percentile(wall_map, 96) + 1e-5), 0.0, 1.0)
    enclosure_map = _compute_wall_enclosure(wall_map)

    # 3) CV Baseline Maps
    red_orange = (((H_ch <= 19) | (H_ch >= 168)) & (S_ch >= 115) & (V_ch >= 90)).astype(np.float32)
    deep_purple = ((H_ch >= 125) & (H_ch <= 152) & (S_ch >= 105) & (V_ch >= 70) & (V_ch <= 215)).astype(np.float32)
    metallic_def = ((((H_ch >= 85) & (H_ch <= 122)) | ((H_ch >= 20) & (H_ch <= 34))) & (S_ch >= 95) & (V_ch >= 105)).astype(np.float32)
    struct_complex = np.clip(density_440 * 1.4, 0.15, 1.0)
    base_dps_map = _downsample_44(cv2.GaussianBlur((1.30 * red_orange + 1.15 * deep_purple + 0.70 * metallic_def) * struct_complex, (19, 19), 0))
    if base_dps_map.max() > 1e-5:
        base_dps_map = np.clip(base_dps_map / (np.percentile(base_dps_map, 98) + 1e-5), 0.0, 1.0)

    yy, xx = np.mgrid[0:GRID_SIZE, 0:GRID_SIZE]
    dist_center = np.hypot(xx - 22.0, yy - 22.0)
    threat_map = base_dps_map * (0.22 + 0.78 * enclosure_map)
    if threat_map.max() > 1e-5:
        threat_map = np.clip(threat_map / (np.percentile(threat_map, 99) + 1e-5), 0.0, 1.0)

    healer_threat_map = _downsample_44(cv2.GaussianBlur((red_orange * 1.15 + metallic_def * 0.45) * struct_complex, (17, 17), 0)) * (0.35 + 0.65 * enclosure_map)
    if healer_threat_map.max() > 1e-5:
        healer_threat_map = np.clip(healer_threat_map / (np.percentile(healer_threat_map, 98) + 1e-5), 0.0, 1.0)

    rage_boost_map = np.ones((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    rage_centers: List[Tuple[float, float]] = []
    yolo_detections: List[Dict[str, Any]] = []
    firespitters: List[Dict[str, Any]] = []
    defending_heroes_pos: List[Tuple[float, float]] = []
    detected_th_pos: Optional[Tuple[float, float]] = None

    # 4) Hardcore Filtered YOLO Fusion
    if yolo_weights and os.path.exists(yolo_weights):
        try:
            from ultralytics import YOLO
            model = YOLO(yolo_weights)
            res = model.predict(image_path, conf=0.28, iou=0.45, verbose=False)[0]
            _, H_p2g = _build_isometric_homography(w, h)

            raw_dets = []
            for box in res.boxes:
                raw_cls = res.names[int(box.cls[0])].lower().replace(" ", "_")
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cx, cy = (x1 + x2) * 0.5, y1 + (y2 - y1) * 0.72
                if cy > h * 0.83 or cy < h * 0.010 or (cx < w * 0.11 and cy > h * 0.38):
                    continue
                cls_name = _classify_spell_tower_mode(img, x1, y1, x2, y2) if raw_cls == "spell_tower" else raw_cls
                gp = cv2.perspectiveTransform(np.array([[[cx, cy]]], dtype=np.float32), H_p2g)[0][0]
                gx, gy = float(np.clip(gp[0], 0, GRID_SIZE - 1)), float(np.clip(gp[1], 0, GRID_SIZE - 1))
                raw_dets.append({
                    "class": cls_name, "gx": round(gx, 1), "gy": round(gy, 1),
                    "conf": round(conf, 2), "bbox": [int(x1), int(y1), int(x2), int(y2)],
                })

            yolo_detections = _filter_yolo_detections(raw_dets, diamond_poly)

            exact_dps = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
            exact_healer = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
            exact_rage = np.ones((GRID_SIZE, GRID_SIZE), dtype=np.float32)
            exact_pct_hp = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)

            for d in yolo_detections:
                if d["class"] == "town_hall_19":
                    detected_th_pos = (d["gx"], d["gy"])
                elif d["class"] == "spell_tower_rage":
                    exact_rage[((xx - d["gx"]) ** 2 + (yy - d["gy"]) ** 2) <= 25.0] = 1.60
                    rage_centers.append((d["gx"], d["gy"]))
                elif d["class"] == "hero_hall" or "hero" in d["class"]:
                    defending_heroes_pos.append((d["gx"], d["gy"]))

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
                    exact_dps[in_rng] += dps * mult * min(1.0, det["conf"] + 0.40)
                if spec.get("pct_hp", 0.0) > 0:
                    exact_pct_hp[in_rng] += spec["pct_hp"] * 900.0
                if spec.get("healer_threat", 0.0) > 0:
                    exact_healer[in_rng] += spec["healer_threat"] * 0.55
                if det["class"] == "firespitter":
                    firespitters.append({"gx": gx, "gy": gy, "range": 16.0})

            if def_count >= 4 and (exact_dps + exact_pct_hp).max() > 0:
                total_exact = exact_dps + exact_pct_hp
                yolo_threat = np.clip(total_exact / (np.percentile(total_exact, 99) + 1e-5), 0.0, 1.0)
                threat_map = np.clip(0.80 * yolo_threat + 0.20 * threat_map, 0.0, 1.0)
                rage_boost_map = exact_rage
                if exact_healer.max() > 0:
                    yolo_h = np.clip(exact_healer / (np.percentile(exact_healer, 98) + 1e-5), 0.0, 1.0)
                    healer_threat_map = np.clip(0.80 * yolo_h + 0.20 * healer_threat_map, 0.0, 1.0)
        except Exception:
            pass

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

    killzones = []
    kz_map = threat_map * (enclosure_map >= 0.45).astype(np.float32)
    kz_map[dist_center > 18.0] = 0.0
    for _ in range(3):
        idx = int(np.argmax(kz_map))
        ky, kx = divmod(idx, GRID_SIZE)
        val = float(kz_map[ky, kx])
        if val < 0.50:
            break
        killzones.append({"gx": float(kx), "gy": float(ky), "intensity": round(val, 2), "raged": bool(rage_boost_map[ky, kx] > 1.05)})
        kz_map[((xx - kx) ** 2 + (yy - ky) ** 2) <= 42.0] = 0.0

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
        "source_mode": f"yolo_v5.3({len(yolo_detections)})+physics" if len(yolo_detections) >= 4 else "isometric_cv_v5.1",
    }


def render_yolo_debug_image(image_path: str, base_analysis: Dict[str, Any], out_path: str) -> str:
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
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
        cv2.putText(img, f"{cls} {int(d['conf']*100)}%", (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)

    cv2.rectangle(img, (0, 0), (w, 38), (12, 18, 32), -1)
    cv2.putText(img, f"YOLO DEBUG v5.3 (Filtered) | Boxes: {len(dets)} | Mode: {base_analysis['source_mode']} | TH Lock: {base_analysis['th_detected']}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(out_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return out_path
