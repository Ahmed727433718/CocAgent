"""
Standalone Visual Eye-Audit Tool for TH19 YOLO Eyes (`audit_eyes_pdf.py`).
Takes ANY PDF (or ZIP) of real Clash of Clans base screenshots (any scenery/zoom/aspect ratio),
runs `yolo_th19_best.pt` + v5.1 legal filters, draws crisp unique-color-per-class bounding boxes
on every page, appends a clean Color Legend panel to every page, AND outputs:
  1) A single high-res annotated PDF (`eyes_audit_report.pdf`) ready to inspect on phone/PC!
  2) A printed Arabic + English Color-to-Building Legend & per-base detection summary table!

Usage on Colab Pro:
  python3 audit_eyes_pdf.py /content/test_bases.pdf --weights /content/CocAgent/agent_bot/checkpoints/yolo_th19_best.pt --out /content/eyes_audit_report.pdf
"""
import os
import sys
import argparse
import tempfile
from collections import Counter
from typing import Dict, Tuple, List, Any
import numpy as np
import cv2
from PIL import Image

# Ensure agent_bot is importable
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
AGENT_BOT_DIR = os.path.join(REPO_ROOT, "agent_bot")
for p in (AGENT_BOT_DIR, REPO_ROOT):
    if p not in sys.path and os.path.exists(p):
        sys.path.insert(0, p)

# Fixed, High-Contrast, Visually Distinct BGR Color + Arabic Name for EVERY TH19 Class
CLASS_STYLES: Dict[str, Tuple[Tuple[int, int, int], str, str]] = {
    # class_slug: (BGR_color, Hex_color, Arabic_label)
    "town_hall_19":       ((255,   0, 255), "#FF00FF", "التاون هول 19 (وردي فاقع)"),
    "monolith":           ((210,  40, 140), "#8C28D2", "المونوليث (بنفسجي داكن)"),
    "spell_tower_rage":   (( 60,  20, 255), "#FF143C", "برج سحر — غضب (قرمزي)"),
    "spell_tower_poison": (( 40, 220,  40), "#28DC28", "برج سحر — سم (أخضر فاقع)"),
    "spell_tower_invis":  ((255, 240,  80), "#50F0FF", "برج سحر — إخفاء (سماوي فاتح)"),
    "spell_tower":        ((180,  50, 255), "#FF32B4", "برج سحر (وردي-بنفسجي)"),
    "firespitter":        ((  0, 128, 255), "#FF8000", "الفايرسبيتر (برتقالي فاقع)"),
    "inferno_tower":      ((  0,   0, 235), "#EB0000", "برج الإنفرنو (أحمر ناري)"),
    "scattershot":        (( 40,  90, 200), "#C85A28", "السكاترشوت (برتقالي-بني)"),
    "firecracker_tower":  (( 90,  40, 255), "#FF285A", "برج المفرقعات (أحمر وردي)"),
    "spiky_tower":        ((255,  80, 180), "#B450FF", "برج الأشواك (أرجواني فاتح)"),
    "revenge_tower":      ((  0,  60, 160), "#A03C00", "برج الانتقام (بني محمر)"),
    "multi_archer_tower": ((255, 200,   0), "#00C8FF", "برج راميات السهام المتعدد (سماوي)"),
    "ricochet_cannon":    ((200, 140,  40), "#288CC8", "مدفع الارتداد (أزرق فولاذي)"),
    "multi_gear_tower":   ((180, 220,  30), "#1EDCB4", "برج التروس المتعدد (تركواز)"),
    "super_wizard_tower": ((255, 110,  20), "#146EFF", "برج الساحر الخارق (أزرق كهربائي)"),
    "x_bow":              ((220,  60, 110), "#6E3CDC", "القوس X-Bow (نيلي)"),
    "air_defense":        ((  0, 245, 255), "#FFF500", "الدفاع الجوي (أصفر فاقع)"),
    "bomb_tower":         (( 40, 160, 210), "#D2A028", "برج القنابل (ذهبي داكن)"),
    "wizard_tower":       ((255, 150, 120), "#7896FF", "برج الساحر (أزرق فاتح)"),
    "mortar":             ((150, 150, 150), "#969696", "الهاون (رمادي فاتح)"),
    "air_sweeper":        ((190, 255, 180), "#B4FFBE", "المكنسة الجوية (أخضر نعناعي)"),
    "clan_castle":        ((255, 255, 255), "#FFFFFF", "قلعة القبيلة (أبيض)"),
    "hero_hall":          (( 80, 220, 255), "#FFDC50", "قاعة الأبطال (ذهبي فاتح)"),
    "builders_hut":       (( 80, 180, 110), "#6EB450", "كوخ البناء (أخضر عشبي)"),
    "army_camp":          ((130, 190, 240), "#F0BE82", "معسكر الجيش (بيج)"),
    "gold_storage":       ((  0, 205, 230), "#E6CD00", "مخزن الذهب (أصفر ذهبي)"),
    "elixir_collector":   ((210, 120, 230), "#E678D2", "مستخرج الإكسير (وردي ناعم)"),
    "gold_mine":          (( 90, 165, 190), "#BEA55A", "منجم الذهب (رملي)"),
}


def _extract_pages(pdf_path: str) -> List[np.ndarray]:
    imgs = []
    try:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(pdf_path)
        for i in range(len(pdf)):
            bmp = pdf[i].render(scale=2.0)
            rgb = np.array(bmp.to_pil())
            imgs.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return imgs
    except Exception:
        pass
    import fitz
    doc = fitz.open(pdf_path)
    for i in range(len(doc)):
        pix = doc[i].get_pixmap(dpi=160)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        imgs.append(cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR))
    return imgs


def _render_audited_page(img_bgr: np.ndarray, dets: List[Dict[str, Any]], diamond_poly: np.ndarray, page_num: int, total_pages: int) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    vis = img_bgr.copy()

    # Draw subtle dashed-like cyan playfield boundary
    cv2.polylines(vis, [diamond_poly.astype(np.int32)], True, (255, 255, 0), 2)

    # Sort classes present on this page for clean legend
    cls_counts = Counter(d["class"] for d in dets)
    present_classes = sorted(cls_counts.keys())
    cls_to_num = {c: i + 1 for i, c in enumerate(present_classes)}

    # Draw ultra-clear color-coded boxes (thick 3px border + tiny badge with class number + conf%)
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        cls = d["class"]
        bgr, _, _ = CLASS_STYLES.get(cls, ((200, 200, 200), "#C8C8C8", cls))
        # Outer dark outline + bright inner box for maximum contrast on ANY scenery (snow/lava/grass)!
        cv2.rectangle(vis, (x1 - 1, y1 - 1), (x2 + 1, y2 + 1), (0, 0, 0), 4)
        cv2.rectangle(vis, (x1, y1), (x2, y2), bgr, 2)

        tag = f"#{cls_to_num[cls]} {int(d['conf']*100)}%"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty = max(th + 4, y1 - 3)
        cv2.rectangle(vis, (x1, ty - th - 3), (x1 + tw + 4, ty + 2), (10, 14, 22), -1)
        cv2.putText(vis, tag, (x1 + 2, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, bgr, 1, cv2.LINE_AA)

    # Append crisp Right-Side Color Legend Panel (width = 330px)
    panel_w = 340
    panel = np.full((h, panel_w, 3), (18, 22, 32), dtype=np.uint8)
    cv2.putText(panel, f"EYE AUDIT | PAGE {page_num}/{total_pages}", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, f"Total Detected: {len(dets)} buildings", (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 210, 255), 1, cv2.LINE_AA)
    cv2.line(panel, (12, 66), (panel_w - 12, 66), (70, 80, 100), 1)

    y_cur = 88
    step_y = max(20, min(28, (h - 100) // max(1, len(present_classes))))
    for cls in present_classes:
        if y_cur > h - 12:
            break
        bgr, _, _ = CLASS_STYLES.get(cls, ((200, 200, 200), "#C8C8C8", cls))
        num = cls_to_num[cls]
        cnt = cls_counts[cls]
        # Color swatch square
        cv2.rectangle(panel, (14, y_cur - 13), (34, y_cur + 3), bgr, -1)
        cv2.rectangle(panel, (14, y_cur - 13), (34, y_cur + 3), (255, 255, 255), 1)
        lbl = f"#{num:02d} {cls} (x{cnt})"
        cv2.putText(panel, lbl, (42, y_cur), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 245, 250), 1, cv2.LINE_AA)
        y_cur += step_y

    return np.hstack([vis, panel])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf_path", help="Input PDF containing TH19 base screenshots")
    ap.add_argument("--weights", default="/content/CocAgent/agent_bot/checkpoints/yolo_th19_best.pt")
    ap.add_argument("--out", default="/content/eyes_audit_report.pdf")
    args = ap.parse_args()

    from vision.screenshot_base_analyzer import analyze_screenshot_base, compute_diamond_corners

    pages = _extract_pages(args.pdf_path)
    assert len(pages) > 0, "No pages extracted from PDF!"
    print(f"Auditing {len(pages)} base(s) using weights: {args.weights}")

    out_pil_pages = []
    global_counts = Counter()

    with tempfile.TemporaryDirectory() as td:
        for i, bgr in enumerate(pages, start=1):
            tmp_p = os.path.join(td, f"p{i}.jpg")
            cv2.imwrite(tmp_p, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            analysis = analyze_screenshot_base(tmp_p, yolo_weights=args.weights)
            dets = analysis.get("yolo_detections", [])
            for d in dets:
                global_counts[d["class"]] += 1
            h, w = bgr.shape[:2]
            diamond = compute_diamond_corners(w, h)
            audited_bgr = _render_audited_page(bgr, dets, diamond, i, len(pages))
            out_pil_pages.append(Image.fromarray(cv2.cvtColor(audited_bgr, cv2.COLOR_BGR2RGB)))
            print(f"  Page {i}/{len(pages)}: {len(dets)} buildings | TH Lock={analysis['th_detected']} | Mode={analysis['source_mode']}")

    out_pil_pages[0].save(args.out, "PDF", resolution=180.0, save_all=True, append_images=out_pil_pages[1:], quality=92)
    print(f"\n✅ SAVED ANNOTATED AUDIT PDF -> {args.out} ({os.path.getsize(args.out)/(1024*1024):.2f} MB)")

    print("\n=== دليل ألوان المربعات (Color -> Defense Legend) ===")
    for cls in sorted(global_counts.keys()):
        _, hx, ar = CLASS_STYLES.get(cls, ((200, 200, 200), "#C8C8C8", cls))
        print(f"  [{hx}] {cls:20s} -> {ar} (إجمالي الرصد: {global_counts[cls]})")


if __name__ == "__main__":
    main()
