"""Automated end-to-end self-test for the TH19 YOLO Vision Pipeline (runs offline without GPU)."""
import os, json
from vision.synthetic_dataset_gen import generate_synthetic_dataset
from vision.isometric_homography import IsometricGridMapper
from vision.classes_th19 import CLASSES_TH19

tmp_ds = "/tmp/test_yolo_ds"
info = generate_synthetic_dataset(tmp_ds, num_train=4, num_val=2)
assert info["train"] == 4 and info["val"] == 2 and info["classes"] == 25

# Verify YOLO label bounds & round-trip homography -> zero-overlap 44x44 layout!
lbl_path = os.path.join(tmp_ds, "labels", "train", "th19_syn_00000.txt")
lines = [ln.strip() for ln in open(lbl_path) if ln.strip()]
assert len(lines) >= 60, f"Expected >=60 buildings labeled, got {len(lines)}"

mock_dets = []
for ln in lines:
    cid, xc, yc, bw, bh = map(float, ln.split())
    assert 0 <= cid < 25 and 0 <= xc <= 1 and 0 <= yc <= 1 and 0 < bw <= 1 and 0 < bh <= 1
    x1, y1 = (xc - bw / 2) * 1280, (yc - bh / 2) * 720
    x2, y2 = (xc + bw / 2) * 1280, (yc + bh / 2) * 720
    mock_dets.append({"class_name": CLASSES_TH19[int(cid)], "conf": 0.95, "x1": x1, "y1": y1, "x2": x2, "y2": y2})

mapper = IsometricGridMapper(1280, 720)
layout = mapper.detections_to_sim_layout(mock_dets)
assert layout["playfield_size"] == 44 and layout["buildings_count"] >= 55

# Verify zero overlapping tiles in resulting 44x44 grid!
occ = set()
for b in layout["buildings"] + layout["traps"]:
    for r in range(b["h"]):
        for c in range(b["w"]):
            cell = (b["x"] + c, b["y"] + r)
            assert cell not in occ, f"Overlap at {cell}"
            occ.add(cell)

print(f"ALL VISION PIPELINE CHECKS PASSED! Classes=25 | Labeled boxes={len(lines)} | Reconstructed 44x44 buildings={layout['buildings_count']} + traps={layout['traps_count']} (0 overlaps)")
