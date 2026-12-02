"""
Exact Isometric Diamond <-> 44x44 Tile Grid Homography Converter.
Maps screenshot pixel coordinates (px, py) to exact 44x44 Clash of Clans grid (gx, gy).
"""
import numpy as np
import cv2
from typing import Tuple, List, Dict, Any
from vision.classes_th19 import get_footprint


class IsometricGridMapper:
    """
    Requires the 4 corners of the 44x44 grass diamond in screenshot pixels:
      top    = grid (0, 0)
      right  = grid (44, 0)
      bottom = grid (44, 44)
      left   = grid (0, 44)
    """
    def __init__(self, img_w: int, img_h: int, corners_px: List[Tuple[float, float]] = None):
        if corners_px is None:
            # Default centered 16:9 CoC screenshot diamond corners (auto-calibrated or user-overridable)
            corners_px = [
                (img_w * 0.50, img_h * 0.08),  # top    -> (0, 0)
                (img_w * 0.92, img_h * 0.50),  # right  -> (44, 0)
                (img_w * 0.50, img_h * 0.92),  # bottom -> (44, 44)
                (img_w * 0.08, img_h * 0.50),  # left   -> (0, 44)
            ]
        src_px = np.array(corners_px, dtype=np.float32)
        dst_grid = np.array([[0, 0], [44, 0], [44, 44], [0, 44]], dtype=np.float32)
        self.H_px_to_grid = cv2.getPerspectiveTransform(src_px, dst_grid)
        self.H_grid_to_px = cv2.getPerspectiveTransform(dst_grid, src_px)

    def px_to_grid(self, px: float, py: float) -> Tuple[float, float]:
        pt = np.array([[[px, py]]], dtype=np.float32)
        res = cv2.perspectiveTransform(pt, self.H_px_to_grid)[0][0]
        return float(res[0]), float(res[1])

    def grid_to_px(self, gx: float, gy: float) -> Tuple[float, float]:
        pt = np.array([[[gx, gy]]], dtype=np.float32)
        res = cv2.perspectiveTransform(pt, self.H_grid_to_px)[0][0]
        return float(res[0]), float(res[1])

    def detections_to_sim_layout(self, detections: List[Dict[str, Any]], name: str = "Detected_TH19_Base") -> Dict[str, Any]:
        """
        Convert YOLO detections [{class_name, conf, x1, y1, x2, y2}] into a strict
        zero-overlap 44x44 VillageLayout JSON compatible with coc_th19_sim_v3!
        """
        # Sort by confidence descending so high-confidence detections claim exact tiles first
        dets = sorted(detections, key=lambda d: -d.get("conf", 1.0))
        occ = [[False] * 44 for _ in range(44)]
        buildings = []
        traps = []

        for d in dets:
            cname = d["class_name"]
            w, h = get_footprint(cname)
            # Use bottom-center of bounding box (base of 3D tower!) for accurate isometric projection
            cx_px = (d["x1"] + d["x2"]) * 0.5
            cy_px = d["y1"] * 0.35 + d["y2"] * 0.65
            gx_f, gy_f = self.px_to_grid(cx_px, cy_px)
            gx0 = max(0, min(44 - w, int(round(gx_f - w / 2.0))))
            gy0 = max(0, min(44 - h, int(round(gy_f - h / 2.0))))

            # Find nearest non-overlapping tile within radius 2
            placed = None
            for rad in range(3):
                for dy in range(-rad, rad + 1):
                    for dx in range(-rad, rad + 1):
                        nx, ny = gx0 + dx, gy0 + dy
                        if 0 <= nx <= 44 - w and 0 <= ny <= 44 - h:
                            if all(not occ[ny + r][nx + c] for r in range(h) for c in range(w)):
                                placed = (nx, ny)
                                break
                    if placed:
                        break
                if placed:
                    break

            if not placed:
                continue
            px_g, py_g = placed
            for r in range(h):
                for c in range(w):
                    occ[py_g + r][px_g + c] = True

            if cname == "Giga Bomb":
                traps.append({"type": cname, "x": px_g, "y": py_g, "w": w, "h": h, "conf": round(d.get("conf", 1.0), 3)})
            else:
                buildings.append({"type": cname, "x": px_g, "y": py_g, "w": w, "h": h, "cx": px_g + w / 2.0, "cy": py_g + h / 2.0, "conf": round(d.get("conf", 1.0), 3)})

        return {
            "name": name,
            "playfield_size": 44,
            "buildings_count": len(buildings),
            "traps_count": len(traps),
            "buildings": buildings,
            "traps": traps,
        }
