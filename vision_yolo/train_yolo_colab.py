"""
Colab Pro GPU (L4 / T4 / A100) Training & Real-Screenshot Auto-Labeling Script for YOLOv11.
Run in Colab Pro Terminal:
  pip install -q ultralytics opencv-python
  python3 train_yolo_colab.py --generate-synth 400 --epochs 50
"""
import argparse, os
from vision.synthetic_dataset_gen import generate_synthetic_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/content/coc_yolo_dataset")
    ap.add_argument("--generate-synth", type=int, default=300, help="Number of synthetic TH19 training images")
    ap.add_argument("--model", default="yolo11m.pt", help="yolo11s.pt (fast) or yolo11m.pt (high accuracy)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=1280, help="High-res 1280 for small 2x2 defenses")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    if args.generate_synth > 0:
        print(f"[1/2] Generating {args.generate_synth} synthetic TH19 isometric bases...")
        info = generate_synthetic_dataset(args.data_dir, num_train=args.generate_synth, num_val=max(30, args.generate_synth // 6))
        print("  Done:", info)

    from ultralytics import YOLO
    print(f"[2/2] Training {args.model} at imgsz={args.imgsz} on GPU...")
    model = YOLO(args.model)
    model.train(
        data="dataset_th19.yaml",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        fliplr=0.5,
        flipud=0.0,     # Clash isometric villages are NEVER upside-down!
        mosaic=0.5,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.3,
        project="/content/runs_th19",
        name="th19_yolo11_v1",
    )
    print("Training complete! Best weights: /content/runs_th19/th19_yolo11_v1/weights/best.pt")


if __name__ == "__main__":
    main()
