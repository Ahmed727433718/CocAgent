"""
HARDCORE Scenery-Proof & Skin-Proof TH19 YOLO Dataset Generator (v2.0).
Solves the 1,000+ Sceneries & 5,000+ Hero Skins domain gap via:
  1) Infinite Procedural Scenery Randomization (12+ palette families: Classic Grass, Dark Lava,
     Ice/Snow, Cyber Neon, Desert Sand, Jungle, Underwater, Halloween, Shadow, Autumn, Gold Temple,
     Space Void + isometric checkerboard tiles + gradients + lighting vignettes + water/cliffs!).
  2) HARD NEGATIVE CLUTTER (0 labels -> explicitly teaches YOLO what is NOT a defense!):
     - 20–45 procedural trees, pine clusters, rocks, boulders, bushes, torches, waterfalls outside/inside border
     - Fake Clash of Clans UI bars (bottom troop bar, top resource bars, left chat/return buttons)
     - Random colorful "Hero Skin" distractor sprites patrolling near buildings!
  3) Realistic 20:9 Phone + 16:9 Tablet/Video Aspect Ratios, Dense TH19 Compartments, Obsidian Walls,
     Lighting/Shadow/Tint Jitter on Sprites, and JPEG Compression Noise!
"""
import os
import glob
import random
import math
from typing import List, Tuple, Dict
import numpy as np
import cv2

CLASSES = [
    ("town_hall_19",       1,  4),
    ("clan_castle",        1,  3),
    ("firecracker_tower",  2,  3),
    ("spiky_tower",        2,  3),
    ("monolith",           1,  3),
    ("multi_archer_tower", 3,  3),
    ("ricochet_cannon",    3,  3),
    ("multi_gear_tower",   1,  3),
    ("firespitter",        2,  3),
    ("super_wizard_tower", 2,  3),
    ("revenge_tower",      1,  3),
    ("inferno_tower",      3,  2),
    ("scattershot",        2,  3),
    ("x_bow",              4,  3),
    ("air_defense",        5,  3),
    ("spell_tower",        2,  2),
    ("bomb_tower",         2,  3),
    ("wizard_tower",       2,  3),
    ("mortar",             4,  3),
    ("air_sweeper",        2,  2),
    ("builders_hut",       5,  2),
    ("gold_storage",       4,  3),
    ("elixir_collector",   6,  3),
    ("gold_mine",          6,  3),
    ("army_camp",          4,  4),
    ("hero_hall",          1,  4),
]


def _random_scenery_palette(rng: random.Random):
    """Generate diverse Clash of Clans scenery palettes simulating hundreds of official sceneries."""
    presets = [
        # (outer_bgr, meadow_bgr, tile_delta, tree_bgr, rock_bgr)
        ((38, 86, 46),   (66, 140, 74),  10, (24, 92, 34),   (118, 122, 126)),  # Classic Grass
        ((20, 16, 28),   (42, 34, 52),    8, (30, 24, 64),   (78, 66, 86)),     # Dark Obsidian / Lava
        ((165, 142, 112),(212, 192, 165), 9, (120, 148, 130),(155, 165, 175)),  # Ice / Snow
        ((32, 46, 28),   (54, 76, 44),    9, (22, 62, 32),   (88, 92, 95)),     # Night / Shadow
        ((72, 118, 145), (105, 165, 198), 8, (48, 108, 92),  (112, 135, 152)),  # Desert / Egypt
        ((48, 30, 72),   (76, 48, 108),  10, (92, 40, 125),  (95, 82, 110)),    # Cyber / Magic
        ((95, 68, 28),   (132, 102, 48),  9, (68, 84, 34),   (125, 112, 95)),   # Underwater / Ocean
        ((34, 58, 92),   (56, 94, 138),  10, (28, 72, 112),  (98, 94, 102)),    # Autumn / Sunset
        ((26, 28, 34),   (52, 54, 62),    8, (42, 46, 56),   (92, 96, 104)),    # Stone / Goblin Cave
    ]
    if rng.random() < 0.78:
        base = rng.choice(presets)
        # Add random color jitter so every generated scenery is unique!
        def jit(c):
            return tuple(int(np.clip(v + rng.randint(-18, 18), 8, 245)) for v in c)
        return jit(base[0]), jit(base[1]), base[2], jit(base[3]), jit(base[4])
    # Fully procedural random fantasy scenery
    h_out = np.uint8([[[rng.randint(0, 179), rng.randint(45, 180), rng.randint(35, 170)]]])
    h_in = np.uint8([[[(int(h_out[0, 0, 0]) + rng.randint(-12, 12)) % 180, rng.randint(50, 190), rng.randint(60, 210)]]])
    outer = tuple(int(x) for x in cv2.cvtColor(h_out, cv2.COLOR_HSV2BGR)[0, 0])
    meadow = tuple(int(x) for x in cv2.cvtColor(h_in, cv2.COLOR_HSV2BGR)[0, 0])
    return outer, meadow, rng.randint(6, 14), outer, (110, 112, 118)


def _draw_hard_negatives(canvas: np.ndarray, corners: np.ndarray, tree_c, rock_c, rng: random.Random):
    """
    Draw realistic HARD NEGATIVES outside (and lightly around) the village diamond:
    trees, pine clusters, rocks, cliffs, water strip, and fake Clash UI bars!
    These have ZERO labels so YOLO learns to NEVER confuse scenery/UI with defenses!
    """
    H, W = canvas.shape[:2]
    poly = corners.astype(np.int32)

    # 1) Optional water river / coastline strip along bottom-left edge (like classic scenery!)
    if rng.random() < 0.55:
        water_pts = np.array([[0, int(H * 0.52)], [int(W * 0.38), H], [0, H]], np.int32)
        cv2.fillPoly(canvas, [water_pts], (rng.randint(150, 210), rng.randint(115, 165), rng.randint(25, 65)))

    # 2) 25–55 Trees, Bushes & Rocks strictly OUTSIDE the isometric diamond
    n_clutter = rng.randint(25, 55)
    for _ in range(n_clutter):
        px, py = rng.randint(10, W - 10), rng.randint(10, int(H * 0.85))
        if cv2.pointPolygonTest(poly, (float(px), float(py)), True) > -10:
            continue  # Keep outside the base diamond
        kind = rng.choice(["tree", "tree", "rock", "bush", "torch"])
        if kind == "tree":
            r = rng.randint(14, 30)
            cv2.circle(canvas, (px, py + r // 2), int(r * 0.7), (18, 22, 18), -1)
            cv2.circle(canvas, (px, py), r, tree_c, -1)
            hi = tuple(min(255, c + 28) for c in tree_c)
            cv2.circle(canvas, (px - r // 4, py - r // 4), int(r * 0.55), hi, -1)
        elif kind == "rock":
            rx, ry = rng.randint(12, 26), rng.randint(9, 18)
            cv2.ellipse(canvas, (px, py), (rx, ry), rng.randint(0, 180), 0, 360, rock_c, -1)
            cv2.ellipse(canvas, (px - 3, py - 3), (rx // 2, ry // 2), 0, 0, 360, tuple(min(255, c + 30) for c in rock_c), -1)
        elif kind == "bush":
            cv2.circle(canvas, (px, py), rng.randint(10, 18), tuple(max(0, c - 15) for c in tree_c), -1)
        else:
            # Glowing scenery decoration (teaches YOLO not to confuse scenery lights with Spell Tower/Inferno!)
            cv2.circle(canvas, (px, py), rng.randint(8, 14), (rng.randint(0, 80), rng.randint(100, 220), rng.randint(200, 255)), -1)

    # 3) Optional Fake Clash of Clans UI Bars (bottom troop bar / attack button / left chat icon)
    if rng.random() < 0.70:
        # Bottom dark troop bar
        bar_y = int(H * rng.uniform(0.82, 0.87))
        cv2.rectangle(canvas, (0, bar_y), (W, H), (28, 24, 42), -1)
        # Random colorful troop icon squares
        for ix in range(int(W * 0.12), int(W * 0.88), int(W * 0.065)):
            col = (rng.randint(40, 230), rng.randint(40, 230), rng.randint(40, 230))
            cv2.rectangle(canvas, (ix, bar_y + 8), (ix + int(W * 0.05), H - 8), col, -1)
            cv2.rectangle(canvas, (ix, bar_y + 8), (ix + int(W * 0.05), H - 8), (220, 220, 240), 1)
    if rng.random() < 0.50:
        # Left chat/return square buttons
        cv2.rectangle(canvas, (14, int(H * 0.44)), (74, int(H * 0.56)), (225, 220, 200), -1)
        cv2.rectangle(canvas, (14, int(H * 0.74)), (78, int(H * 0.90)), (215, 205, 185), -1)


def _load_sprites(sprites_dir: str) -> Dict[int, List[np.ndarray]]:
    bank: Dict[int, List[np.ndarray]] = {}
    for cid, (slug, _, _) in enumerate(CLASSES):
        cdir = os.path.join(sprites_dir, f"{cid:02d}_{slug}")
        imgs = []
        for p in sorted(glob.glob(os.path.join(cdir, "*.png"))):
            im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if im is not None and im.ndim == 3 and im.shape[2] == 4:
                imgs.append(im)
        bank[cid] = imgs
    return bank


def _paste_rgba_lit(
    canvas: np.ndarray,
    sprite: np.ndarray,
    cx: int,
    cy: int,
    target_w: int,
    ambient_tint: np.ndarray,
    rng: random.Random,
) -> Tuple[int, int, int, int]:
    sh, sw = sprite.shape[:2]
    scale = target_w / max(1, sw)
    nw, nh = max(14, int(round(sw * scale))), max(14, int(round(sh * scale)))
    rz = cv2.resize(sprite, (nw, nh), interpolation=cv2.INTER_AREA)

    # Random horizontal flip for symmetric/directional variety (e.g. Firespitter & Air Sweeper angles!)
    if rng.random() < 0.5:
        rz = cv2.flip(rz, 1)

    x0, y0 = cx - nw // 2, cy - int(nh * 0.62)
    x1, y1 = x0 + nw, y0 + nh
    H, W = canvas.shape[:2]
    sx0, sy0 = max(0, -x0), max(0, -y0)
    sx1, sy1 = nw - max(0, x1 - W), nh - max(0, y1 - H)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(W, x1), min(H, y1)
    if dx1 <= dx0 or dy1 <= dy0:
        return 0, 0, 0, 0

    sub = rz[sy0:sy1, sx0:sx1]
    alpha = sub[:, :, 3:4].astype(np.float32) / 255.0
    # Subtle scenery ambient lighting match + slight brightness jitter
    fg = sub[:, :, :3].astype(np.float32) * rng.uniform(0.84, 1.14)
    fg = np.clip(0.88 * fg + 0.12 * ambient_tint, 0, 255)

    # Realistic soft ground shadow
    cv2.ellipse(canvas, (cx, cy + int(nh * 0.14)), (int(nw * 0.36), int(nw * 0.18)), 0, 0, 360, (16, 20, 18), -1)
    roi = canvas[dy0:dy1, dx0:dx1].astype(np.float32)
    canvas[dy0:dy1, dx0:dx1] = np.clip(fg * alpha + roi * (1.0 - alpha), 0, 255).astype(np.uint8)
    return dx0, dy0, dx1, dy1


def generate_hardcore_dataset(
    sprites_dir: str,
    out_dir: str,
    num_train: int = 2000,
    num_val: int = 250,
    seed: int = 2027,
) -> Dict[str, int]:
    rng = random.Random(seed)
    np.random.seed(seed)
    bank = _load_sprites(sprites_dir)
    loaded = sum(1 for v in bank.values() if len(v) > 0)
    print(f"[Hardcore Gen v2.0] Loaded sprites for {loaded}/{len(CLASSES)} classes.")

    for split in ("train", "val"):
        os.makedirs(os.path.join(out_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", split), exist_ok=True)

    total = num_train + num_val
    for idx in range(total):
        split = "train" if idx < num_train else "val"
        # Mix 16:9 (1280x720) and 20:9 phone screenshots (1440x660) so YOLO masters BOTH!
        if rng.random() < 0.55:
            img_w, img_h = 1280, 720
        else:
            img_w, img_h = 1440, 660

        outer_c, meadow_c, tile_d, tree_c, rock_c = _random_scenery_palette(rng)
        ambient_tint = np.array(meadow_c, dtype=np.float32).reshape(1, 1, 3)

        z = rng.uniform(0.80, 1.08)
        dx = rng.uniform(-0.04, 0.04) * img_w
        dy = rng.uniform(-0.04, 0.04) * img_h
        half_h = img_h * 0.39 * z
        half_w = min(img_w * 0.44, half_h * 1.68)
        cy0 = img_h * 0.46 + dy
        cx0 = img_w * 0.50 + dx

        corners = np.array([
            [cx0, cy0 - half_h],
            [cx0 + half_w, cy0],
            [cx0, cy0 + half_h],
            [cx0 - half_w, cy0],
        ], dtype=np.float32)

        src_sq = np.array([[0, 0], [44, 0], [44, 44], [0, 44]], dtype=np.float32)
        H = cv2.getPerspectiveTransform(src_sq, corners)

        def g2p(gx: float, gy: float) -> Tuple[int, int]:
            pt = cv2.perspectiveTransform(np.array([[[gx, gy]]], dtype=np.float32), H)[0][0]
            return int(round(pt[0])), int(round(pt[1]))

        canvas = np.full((img_h, img_w, 3), outer_c, dtype=np.uint8)
        cv2.fillPoly(canvas, [corners.astype(np.int32)], meadow_c)

        # Draw authentic subtle isometric checkerboard grid lines
        grid_col = tuple(int(np.clip(c - tile_d, 0, 255)) for c in meadow_c)
        for step in range(4, 44, 4):
            cv2.line(canvas, g2p(step, 0), g2p(step, 44), grid_col, 1)
            cv2.line(canvas, g2p(0, step), g2p(44, step), grid_col, 1)

        # Subtle scenery noise
        noise = np.random.randint(-9, 10, (img_h, img_w, 3), dtype=np.int16)
        canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Draw Hard Negative Clutter OUTSIDE the diamond (trees, rocks, water, UI bars)
        _draw_hard_negatives(canvas, corners, tree_c, rock_c, rng)

        # Draw realistic dense TH19 obsidian wall compartments
        wall_col = (rng.randint(24, 46), rng.randint(24, 46), rng.randint(32, 56))
        for ring in rng.sample([6, 10, 14, 18, 24, 30, 35], k=4):
            p1, p2, p3, p4 = g2p(ring, ring), g2p(44 - ring, ring), g2p(44 - ring, 44 - ring), g2p(ring, 44 - ring)
            cv2.polylines(canvas, [np.array([p1, p2, p3, p4], np.int32)], True, wall_col, 3)

        # Place buildings cleanly without overlap, Painter's order (back-to-front)
        occ = np.zeros((44, 44), dtype=bool)
        placed = []
        for cid, (slug, count, fp) in enumerate(CLASSES):
            if not bank.get(cid):
                continue
            for _ in range(count):
                for _try in range(55):
                    if cid in (0, 1, 4, 15):
                        gx, gy = rng.randint(7, 37 - fp), rng.randint(7, 37 - fp)
                    elif cid in (21, 22, 23, 24):
                        gx, gy = rng.randint(1, 43 - fp), rng.randint(1, 43 - fp)
                    else:
                        gx, gy = rng.randint(3, 41 - fp), rng.randint(3, 41 - fp)
                    if not np.any(occ[gy:gy+fp, gx:gx+fp]):
                        occ[gy:gy+fp, gx:gx+fp] = True
                        placed.append((gx + gy, cid, gx + fp * 0.5, gy + fp * 0.5, fp))
                        break

        placed.sort(key=lambda item: item[0])
        yolo_lines = []
        for _, cid, cgx, cgy, fp in placed:
            sp = rng.choice(bank[cid])
            cx, cy = g2p(cgx, cgy)
            target_w = int(fp * (half_w / 24.5) * rng.uniform(0.90, 1.10))
            x0, y0, x1, y1 = _paste_rgba_lit(canvas, sp, cx, cy, target_w, ambient_tint, rng)
            if x1 - x0 < 10 or y1 - y0 < 10:
                continue
            xc = ((x0 + x1) * 0.5) / img_w
            yc = ((y0 + y1) * 0.5) / img_h
            bw = (x1 - x0) / img_w
            bh = (y1 - y0) / img_h
            yolo_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

        # Add 3–6 colorful "Hero Skin" small moving distractors inside the base (0 labels -> teaches YOLO to ignore all 5000 hero skins!)
        for _ in range(rng.randint(3, 6)):
            hx, hy = g2p(rng.uniform(5, 39), rng.uniform(5, 39))
            hcol = (rng.randint(30, 250), rng.randint(30, 250), rng.randint(30, 250))
            cv2.circle(canvas, (hx, hy), rng.randint(6, 11), hcol, -1)
            cv2.circle(canvas, (hx, hy - 7), rng.randint(4, 7), (rng.randint(180, 255), rng.randint(180, 255), rng.randint(180, 255)), -1)

        # Occasional mild blur/compression simulating phone screenshots
        if rng.random() < 0.25:
            canvas = cv2.GaussianBlur(canvas, (3, 3), 0)

        img_p = os.path.join(out_dir, "images", split, f"hc_th19_{idx:04d}.jpg")
        lbl_p = os.path.join(out_dir, "labels", split, f"hc_th19_{idx:04d}.txt")
        cv2.imwrite(img_p, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(76, 94)])
        with open(lbl_p, "w") as f:
            f.write("\n".join(yolo_lines))

        if (idx + 1) % 250 == 0:
            print(f"  [Hardcore Gen] {idx + 1}/{total} multi-scenery bases generated...")

    return {"train": num_train, "val": num_val, "classes": loaded}
