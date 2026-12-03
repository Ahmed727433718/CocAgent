"""
HARDCORE TH19 YOLO Eyes v2.0 Trainer for Colab Pro L4 / A100 GPU.
Generates 2,000 Scenery-Proof + Hard-Negative bases (trees, rocks, UI bars, hero skins, 16:9 + 20:9),
trains YOLOv11m at imgsz=1024 for 65 epochs with Cosine LR + Random Erasing + Color/Scale Augmentation,
and auto-installs `yolo_th19_best.pt` into SHAM AGENT + `/content/yolo_th19_best.pt` for permanent backup!
"""
import os
import shutil
import argparse
from generate_hardcore_dataset import generate_hardcore_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/content/coc_yolo_hardcore_v2")
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--val", type=int, default=250)
    ap.add_argument("--model", default="yolo11m.pt")
    ap.add_argument("--epochs", type=int, default=65)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--install-to", default="/content/CocAgent/agent_bot/checkpoints/yolo_th19_best.pt")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    sprites_dir = os.path.join(here, "sprites")

    # Write dynamic yaml pointing to data-dir
    yaml_path = os.path.join(args.data_dir, "dataset_hardcore_v2.yaml")
    os.makedirs(args.data_dir, exist_ok=True)
    with open(yaml_path, "w") as f:
        f.write(f"path: {args.data_dir}\ntrain: images/train\nval: images/val\n\nnames:\n")
        names = [
            "town_hall_19", "clan_castle", "firecracker_tower", "spiky_tower", "monolith",
            "multi_archer_tower", "ricochet_cannon", "multi_gear_tower", "firespitter",
            "super_wizard_tower", "revenge_tower", "inferno_tower", "scattershot", "x_bow",
            "air_defense", "spell_tower", "bomb_tower", "wizard_tower", "mortar", "air_sweeper",
            "builders_hut", "gold_storage", "elixir_collector", "gold_mine", "army_camp", "hero_hall",
        ]
        for i, n in enumerate(names):
            f.write(f"  {i}: {n}\n")

    if args.train > 0:
        print(f"[1/3] Generating {args.train} train + {args.val} val HARDCORE multi-scenery + hard-negative bases...")
        info = generate_hardcore_dataset(sprites_dir, args.data_dir, num_train=args.train, num_val=args.val)
        print("  Dataset ready:", info)

    print(f"[2/3] Training {args.model} (imgsz={args.imgsz}, epochs={args.epochs}, batch={args.batch}) on GPU...")
    from ultralytics import YOLO
    model = YOLO(args.model)
    model.train(
        data=yaml_path,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        cos_lr=True,
        patience=15,
        close_mosaic=10,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.6,
        mixup=0.10,
        erasing=0.15,   # Simulates hero skins/troops partially occluding defenses!
        hsv_h=0.025,
        hsv_s=0.55,
        hsv_v=0.45,
        scale=0.35,
        translate=0.12,
        project="/content/runs_hardcore_v2",
        name="yolo11m_th19_hardcore",
        exist_ok=True,
    )

    best_pt = "/content/runs_hardcore_v2/yolo11m_th19_hardcore/weights/best.pt"
    if os.path.exists(best_pt):
        os.makedirs(os.path.dirname(args.install_to), exist_ok=True)
        shutil.copy2(best_pt, args.install_to)
        shutil.copy2(best_pt, "/content/yolo_th19_best.pt")
        print(f"\n[3/3] HARDCORE EYES v2.0 READY!")
        print(f"  Installed -> {args.install_to}")
        print(f"  Backup    -> /content/yolo_th19_best.pt (Download & push to GitHub!)")
    else:
        print("WARNING: best.pt not found at", best_pt)


if __name__ == "__main__":
    main()
