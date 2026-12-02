"""
Visual Tactical Attack Blueprint Renderer + Arabic Step-by-Step Plan Generator.
Draws clear arrows, funnel arcs, Recall ring, Overgrowth/Rage/Totem zones directly on the user's screenshot!
"""
import math
from typing import Dict, Any, Tuple
import numpy as np
import cv2


def _grid_to_px_default(gx: float, gy: float, w: int, h: int) -> Tuple[int, int]:
    src = np.array([[0, 0], [44, 0], [44, 44], [0, 44]], dtype=np.float32)
    dst = np.array([[w * 0.50, h * 0.08], [w * 0.92, h * 0.50], [w * 0.50, h * 0.92], [w * 0.08, h * 0.50]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    pt = np.array([[[gx, gy]]], dtype=np.float32)
    res = cv2.perspectiveTransform(pt, H)[0][0]
    return int(res[0]), int(res[1])


def render_attack_blueprint(
    image_path: str,
    plan: Dict[str, Any],
    sim_result: Dict[str, Any],
    out_path: str,
) -> str:
    img = cv2.imread(image_path)
    assert img is not None, f"Cannot load image: {image_path}"
    h, w = img.shape[:2]
    overlay = img.copy()

    qc_r = math.radians(plan["qc_angle_deg"])
    p_r = math.radians(plan["push_angle_deg"])
    opp_r = p_r + plan.get("funnel_offset_rad", 0.55)

    # 1. Overgrowth Backside Zone (Translucent Green)
    og_pt = _grid_to_px_default(22 - math.cos(p_r) * 9.0, 22 - math.sin(p_r) * 9.0, w, h)
    cv2.circle(overlay, og_pt, int(w * 0.075), (34, 197, 94), -1)

    # 2. Rage Core Zones (Translucent Purple)
    rg1 = _grid_to_px_default(22 + math.cos(p_r) * 10.0, 22 + math.sin(p_r) * 10.0, w, h)
    rg2 = _grid_to_px_default(22, 22, w, h)
    cv2.circle(overlay, rg1, int(w * 0.055), (217, 70, 239), -1)
    cv2.circle(overlay, rg2, int(w * 0.055), (217, 70, 239), -1)

    cv2.addWeighted(overlay, 0.30, img, 0.70, 0, img)

    # 3. Phase 1: Queen Charge Slice Arrow (Cyan)
    q_start = _grid_to_px_default(22 + math.cos(qc_r) * 22.0, 22 + math.sin(qc_r) * 22.0, w, h)
    q_end = _grid_to_px_default(22 + math.cos(qc_r) * 11.0, 22 + math.sin(qc_r) * 11.0, w, h)
    cv2.arrowedLine(img, q_start, q_end, (255, 230, 0), 4, tipLength=0.22)
    cv2.circle(img, q_end, 14, (255, 255, 0), 2)
    cv2.putText(img, f"1. QC + Recall @{plan['recall_t']}s", (max(10, q_start[0] - 80), max(28, q_start[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 0), 2)

    # 4. Phase 2: Opposite Funnel (Dragon Duke + King — Orange)
    o_start = _grid_to_px_default(22 + math.cos(opp_r) * 22.0, 22 + math.sin(opp_r) * 22.0, w, h)
    o_end = _grid_to_px_default(22 + math.cos(opp_r) * 13.0, 22 + math.sin(opp_r) * 13.0, w, h)
    cv2.arrowedLine(img, o_start, o_end, (0, 140, 255), 4, tipLength=0.22)
    cv2.putText(img, "2. Duke+King Funnel", (max(10, o_start[0] - 70), max(28, o_start[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 180, 255), 2)

    # 5. Phase 3: Main Super Bowler Smash + Warden Heroic Torch (Bold Magenta)
    p_start = _grid_to_px_default(22 + math.cos(p_r) * 22.5, 22 + math.sin(p_r) * 22.5, w, h)
    p_end = _grid_to_px_default(22 - math.cos(p_r) * 5.0, 22 - math.sin(p_r) * 5.0, w, h)
    cv2.arrowedLine(img, p_start, p_end, (255, 50, 220), 6, tipLength=0.18)
    cv2.putText(img, f"3. Super Bowlers + Torch @{plan['tome_t']}s", (max(10, p_start[0] - 110), min(h - 16, p_start[1] + 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 120, 255), 2)

    # 6. Top HUD Summary Bar
    cv2.rectangle(img, (0, 0), (w, 42), (15, 23, 42), -1)
    hud_txt = f"TH19 AI PLAN | {sim_result.get('difficulty','No Modifiers')} | Est: {sim_result.get('destruction_pct',0)}% ({sim_result.get('stars',0)}*) | Siege: {sim_result.get('siege_selected','Sky Wagon')}"
    cv2.putText(img, hud_txt, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (248, 250, 252), 2)

    cv2.imwrite(out_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_path


def format_arabic_plan_caption(plan: Dict[str, Any], sim_result: Dict[str, Any]) -> str:
    return (
        f"🎯 *خطة هجوم تاون هول 19 (Super Bowler + QC + Recall)*\n"
        f"• الصعوبة: *{sim_result.get('difficulty', 'No Modifiers')}*\n"
        f"• النتيجة المتوقعة بالمحاكي: *{sim_result.get('destruction_pct', 0)}% ({sim_result.get('stars', 0)}★)*\n"
        f"• آلة الحصار المقترحة: *{sim_result.get('siege_selected', 'Sky Wagon')}*\n\n"
        f"1️⃣ *الافتتاحية (0s – {plan['recall_t']}s):* أنزل `Ice Golem + Archer Queen (Angry Jelly + Monolith Arrow) + 5 Healers` من زاوية `{plan['qc_angle_deg']}°` لقص شريحة نظيفة.\n"
        f"2️⃣ *التنظيف المقابل (~22s):* أنزل `Dragon Duke (Flame Blower + Rocket Backpack)` و`Barbarian King (Spiky Ball + Snake Bracelet)` لإغلاق الجناح المقابل.\n"
        f"3️⃣ *الـ Recall والدفع الرئيسي ({plan['recall_t']}s):* اسحب الملكة والمعالجات بـ `Recall` وأعد إنزالها مع `5 Super Bowlers + Grand Warden + Ruin Witches + {sim_result.get('siege_selected', 'Sky Wagon')}` من زاوية `{plan['push_angle_deg']}°`.\n"
        f"4️⃣ *العمق ({plan['tome_t']}s):* فعّل `Eternal Tome + Heroic Torch` تحت `Rage`، وضع `Overgrowth` على الدائرة الخضراء الخلفية و`Totem` أمام الحارس المدافع."
    )
