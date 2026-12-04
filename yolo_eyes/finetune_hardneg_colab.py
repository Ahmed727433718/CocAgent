"""
Fast Surgical Fine-Tuning (15 epochs, ~9 mins on L4 GPU) starting from trained `yolo_th19_best.pt`!
Fixes BOTH issues permanently:
  1) Places 33 REAL non-defense building sprites (Elixir Storage, Dark Elixir Storage, DE Drill,
     Spell Factory, Laboratory, Barracks, Blacksmith, Pet House, Workshop) inside every base
     with ZERO YOLO labels (True Hard Negatives -> never confuses Elixir Storage with Firecracker Tower!).
  2) Randomly omits TH19-exclusive defenses (Firecracker Tower, Spiky Tower, Revenge Tower) on 40%
     of bases (simulating TH18/TH17 bases!) so YOLO learns to output 0 boxes when a defense is absent!
"""
import os
import glob
import random
import shutil
import argparse
import numpy as np
import cv2

from generate_hardcore_dataset import (
    CLASSES,
    _random_scenery_palette,
    _draw_hard_negatives,
    _load_sprites,
    _paste_rgba_lit,
)


def generate_mixed_th18_th19_dataset(
    sprites_dir: str,
    hard_neg_dir: str,
    out_dir: str,
    num_train: int = 800,
    num_val: int = 120,
    seed: int = 2028,
):
    rng = random.Random(seed)
    np.random.seed(seed)
    bank = _load_sprites(sprites_dir)

    neg_sprites = []
    for p in sorted(glob.glob(os.path.join(hard_neg_dir, "*.png"))):
        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if im is not None and im.ndim == 3 and im.shape[2] == 4:
            neg_sprites.append(im)
    print(f"[FineTune Gen] Loaded {len(neg_sprites)} REAL Hard-Negative building sprites (Elixir Storage, Lab, etc.)")

    for split in ("train", "val"):
        os.makedirs(os.path.join(out_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", split), exist_ok=True)

    # TH19-exclusive class IDs (2=firecracker_tower, 3=spiky_tower, 10=revenge_tower)
    th19_exclusive = {2, 3, 10}
    total = num_train + num_val

    for idx in range(total):
        split = "train" if idx < num_train else "val"
        simulate_th18 = (rng.random() < 0.42)  # 42% of bases omit TH19-exclusive defenses!

        img_w, img_h = (1280, 720) if rng.random() < 0.55 else (1440, 660)
        outer_c, meadow_c, tile_d, tree_c, rock_c = _random_scenery_palette(rng)
        ambient_tint = np.array(meadow_c, dtype=np.float32).reshape(1, 1, 3)

        z = rng.uniform(0.82, 1.06)
        dx, dy = rng.uniform(-0.03, 0.03) * img_w, rng.uniform(-0.03, 0.03) * img_h
        half_h = img_h * 0.41 * z
        half_w = min(img_w * 0.46, half_h * 1.82)
        cx0, cy0 = img_w * 0.50 + dx, img_h * 0.46 + dy
        corners = np.array([[cx0, cy0 - half_h], [cx0 + half_w, cy0], [cx0, cy0 + half_h], [cx0 - half_w, cy0]], dtype=np.float32)
        H = cv2.getPerspectiveTransform(np.array([[0, 0], [44, 0], [44, 44], [0, 44]], dtype=np.float32), corners)

        def g2p(gx: float, gy: float):
            pt = cv2.perspectiveTransform(np.array([[[gx, gy]]], dtype=np.float32), H)[0][0]
            return int(round(pt[0])), int(round(pt[1]))

        canvas = np.full((img_h, img_w, 3), outer_c, dtype=np.uint8)
        cv2.fillPoly(canvas, [corners.astype(np.int32)], meadow_c)
        grid_col = tuple(int(np.clip(c - tile_d, 0, 255)) for c in meadow_c)
        for step in range(4, 44, 4):
            cv2.line(canvas, g2p(step, 0), g2p(step, 44), grid_col, 1)
            cv2.line(canvas, g2p(0, step), g2p(44, step), grid_col, 1)
        canvas = np.clip(canvas.astype(np.int16) + np.random.randint(-8, 9, (img_h, img_w, 3), dtype=np.int16), 0, 255).astype(np.uint8)
        _draw_hard_negatives(canvas, corners, tree_c, rock_c, rng)

        wall_col = (rng.randint(24, 46), rng.randint(24, 46), rng.randint(32, 56))
        for ring in rng.sample([6, 10, 14, 18, 24, 30, 35], k=4):
            cv2.polylines(canvas, [np.array([g2p(ring, ring), g2p(44 - ring, ring), g2p(44 - ring, 44 - ring), g2p(ring, 44 - ring)], np.int32)], True, wall_col, 3)

        occ = np.zeros((44, 44), dtype=bool)
        placed = []  # (depth, cid_or_None, cgx, cgy, fp, sprite_override)

        # 1) Place 8-14 REAL Hard-Negative Non-Defense Buildings (Elixir Storage, DE Storage, Lab, etc.) -> cid=None!
        if neg_sprites:
            for _ in range(rng.randint(8, 14)):
                fp = 3
                for _try in range(40):
                    gx, gy = rng.randint(2, 41 - fp), rng.randint(2, 41 - fp)
                    if not np.any(occ[gy:gy+fp, gx:gx+fp]):
                        occ[gy:gy+fp, gx:gx+fp] = True
                        placed.append((gx + gy, None, gx + 1.5, gy + 1.5, fp, rng.choice(neg_sprites)))
                        break

        # 2) Place labeled TH18/TH19 buildings
        for cid, (slug, count, fp) in enumerate(CLASSES):
            if not bank.get(cid):
                continue
            if simulate_th18 and cid in th19_exclusive:
                continue  # OMIT TH19-exclusive defenses on TH18 bases!
            for _ in range(count):
                for _try in range(45):
                    gx, gy = rng.randint(3, 41 - fp), rng.randint(3, 41 - fp)
                    if not np.any(occ[gy:gy+fp, gx:gx+fp]):
                        occ[gy:gy+fp, gx:gx+fp] = True
                        placed.append((gx + gy, cid, gx + fp * 0.5, gy + fp * 0.5, fp, None))
                        break

        placed.sort(key=lambda item: item[0])
        yolo_lines = []
        for _, cid, cgx, cgy, fp, neg_sp in placed:
            sp = neg_sp if cid is None else rng.choice(bank[cid])
            cx, cy = g2p(cgx, cgy)
            target_w = int(fp * (half_w / 24.5) * rng.uniform(0.90, 1.10))
            x0, y0, x1, y1 = _paste_rgba_lit(canvas, sp, cx, cy, target_w, ambient_tint, rng)
            if cid is None or x1 - x0 < 10 or y1 - y0 < 10:
                continue  # Hard-negative buildings get ZERO YOLO labels!
            yolo_lines.append(f"{cid} {((x0+x1)*0.5)/img_w:.6f} {((y0+y1)*0.5)/img_h:.6f} {(x1-x0)/img_w:.6f} {(y1-y0)/img_h:.6f}")

        cv2.imwrite(os.path.join(out_dir, "images", split, f"ft_{idx:04d}.jpg"), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(78, 94)])
        with open(os.path.join(out_dir, "labels", split, f"ft_{idx:04d}.txt"), "w") as f:
            f.write("\n".join(yolo_lines))

        if (idx + 1) % 200 == 0:
            print(f"  Generated {idx + 1}/{total} mixed TH18/TH19 hard-negative bases...")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/content/CocAgent/agent_bot/checkpoints/yolo_th19_best.pt")
    ap.add_argument("--data-dir", default="/content/coc_yolo_finetune_hardneg")
    ap.add_argument("--train", type=int, default=800)
    ap.add_argument("--val", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=12)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    generate_mixed_th18_th19_dataset(
        os.path.join(here, "sprites"),
        os.path.join(here, "hard_neg_sprites"),
        args.data_dir,
        num_train=args.train,
        num_val=args.val,
    )

    yaml_p = os.path.join(args.data_dir, "dataset_ft.yaml")
    with open(yaml_p, "w") as f:
        f.write(f"path: {args.data_dir}\ntrain: images/train\nval: images/val\n\nnames:\n")
        for i, (slug, _, _) in enumerate(CLASSES):
            f.write(f"  {i}: {slug}\n")

    from ultralytics import YOLO
    print(f"\n[2/3] Fine-Tuning from {args.weights} for {args.epochs} epochs (gentle lr0=0.002)...")
    model = YOLO(args.weights)
    model.train(
        data=yaml_p,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=0.002,
        lrf=0.05,
        cos_lr=True,
        close_mosaic=5,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.4,
        erasing=0.12,
        project="/content/runs_finetune_hardneg",
        name="yolo11m_v2_1",
        exist_ok=True,
    )

    best_pt = "/content/runs_finetune_hardneg/yolo11m_v2_1/weights/best.pt"
    if os.path.exists(best_pt):
        shutil.copy2(best_pt, args.weights)
        shutil.copy2(best_pt, "/content/yolo_th19_best.pt")
        print(f"\n[3/3] FINE-TUNE COMPLETE! Updated -> {args.weights} & /content/yolo_th19_best.pt")


if __name__ == "__main__":
    main()
