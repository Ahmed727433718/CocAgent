"""
End-to-End Inference Bridge: Real TH19 Screenshot -> YOLOv11 Detections -> Exact 44x44 JSON for coc_th19_sim_v3!
Usage:
  python3 screenshot_to_grid.py --weights best.pt --image my_th19_base.jpg --out detected_base.json
"""
import argparse, json
import cv2
from vision.classes_th19 import CLASSES_TH19
from vision.isometric_homography import IsometricGridMapper


def predict_screenshot_to_layout(weights_path: str, image_path: str, out_json: str, conf: float = 0.30):
    from ultralytics import YOLO
    img = cv2.imread(image_path)
    assert img is not None, f"Could not read image: {image_path}"
    h, w = img.shape[:2]

    model = YOLO(weights_path)
    res = model.predict(source=image_path, imgsz=1280, conf=conf, verbose=False)[0]
    dets = []
    for box in res.boxes:
        cid = int(box.cls[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        dets.append({
            "class_id": cid,
            "class_name": CLASSES_TH19[cid],
            "conf": float(box.conf[0]),
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        })

    mapper = IsometricGridMapper(w, h)
    layout = mapper.detections_to_sim_layout(dets, name="YOLO_Detected_TH19")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(layout, f, indent=2)
    print(f"Detected {len(dets)} objects -> Placed {layout['buildings_count']} buildings + {layout['traps_count']} traps into {out_json}")
    return layout


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="detected_base.json")
    ap.add_argument("--conf", type=float, default=0.30)
    args = ap.parse_args()
    predict_screenshot_to_layout(args.weights, args.image, args.out, args.conf)
