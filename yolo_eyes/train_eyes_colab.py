"""
1-Command Colab Pro GPU Trainer for TH19 Bot Real Eyes (YOLOv11m — 26 Real-Sprite Classes).
Usage on Colab Pro GPU:
  pip install -q ultralytics opencv-python-headless
  python3 train_eyes_colab.py --train 500 --epochs 40 --imgsz 960
Automatically copies best.pt to /content/CocAgent/agent_bot/checkpoints/yolo_th19_best.pt!
"""
import os
import shutil
import argparse
from generate_real_sprite_dataset import generate_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/content/coc_yolo_eyes_dataset")
    ap.add_argument("--train", type=int, default=500)
    ap.add_argument("--val", type=int, default=80)
    ap.add_argument("--model", default="yolo11m.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--install-to", default="/content/CocAgent/agent_bot/checkpoints/yolo_th19_best.pt")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    sprites_dir = os.path.join(here, "sprites")
    yaml_path = os.path.join(here, "dataset_th19.yaml")

    print(f"[1/3] Generating {args.train} train + {args.val} val photorealistic TH19 real-sprite bases...")
    info = generate_dataset(sprites_dir, args.data_dir, num_train=args.train, num_val=args.val)
    print("  Dataset ready:", info)

    print(f"[2/3] Training {args.model} (imgsz={args.imgsz}, epochs={args.epochs}) on GPU...")
    from ultralytics import YOLO
    model = YOLO(args.model)
    model.train(
        data=yaml_path,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.4,
        hsv_h=0.015,
        hsv_s=0.35,
        hsv_v=0.30,
        project="/content/runs_th19_eyes",
        name="yolo11m_th19",
        exist_ok=True,
    )

    best_pt = "/content/runs_th19_eyes/yolo11m_th19/weights/best.pt"
    if os.path.exists(best_pt):
        os.makedirs(os.path.dirname(args.install_to), exist_ok=True)
        shutil.copy2(best_pt, args.install_to)
        print(f"\n[3/3] SUCCESS! Installed TH19 Eyes -> {args.install_to}")
        print("Restart SHAM AGENT now to switch automatically to 'yolo+physics' mode!")
    else:
        print("WARNING: best.pt not found at", best_pt)


if __name__ == "__main__":
    main()
