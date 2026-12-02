"""
Upgraded Visual Tactical Attack Blueprint Renderer + Army-Adaptive Arabic Plan Generator (v2.0).
Draws:
  - Red warning rings on lethal Killzones (where Queen Charge must NOT enter)
  - Cyan arrow for Safe Opening (QC + Recall / RC Charge / Queen Walk)
  - Orange arrow for Opposite Funnel (adapted to user's actual heroes & siege)
  - Bold Magenta corridor for Main Push (3-Star L-Shape Pathing)
  - Gold star for Heroic Torch Safe Activation Point (only when equipped!)
  - Green circle for Overgrowth Anti-Split Zone (only when equipped!)
  - Purple circles for Core Rage / Totem zones
"""
import math
from typing import Dict, Any
import numpy as np
import cv2

from vision.screenshot_base_analyzer import grid_to_px


def render_attack_blueprint(
    image_path: str,
    tactical_plan: Dict[str, Any],
    out_path: str,
) -> str:
    img = cv2.imread(image_path)
    assert img is not None, f"Cannot load image: {image_path}"
    h, w = img.shape[:2]
    overlay = img.copy()

    qc_r = math.radians(tactical_plan["qc_angle_deg"])
    p_r = math.radians(tactical_plan["push_angle_deg"])
    opp_r = math.radians(tactical_plan["opp_angle_deg"])
    caps = tactical_plan["capabilities"]
    wt = tactical_plan["walls_torch"]
    surv = tactical_plan["survivability"]
    sim_est = tactical_plan["sim_estimate"]

    # 1) Mark lethal Killzones (Red Translucent Warning Zones -> "Avoid QC Here")
    for kz in tactical_plan.get("killzones", []):
        kpt = grid_to_px(kz["gx"], kz["gy"], w, h)
        cv2.circle(overlay, kpt, int(w * 0.055), (0, 0, 235), -1)
        cv2.circle(img, kpt, int(w * 0.055), (0, 0, 255), 2)
        cv2.putText(img, "DANGER", (kpt[0] - 28, kpt[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)

    # 2) Overgrowth Anti-Split Zone (Green, if user has Overgrowth)
    if caps.get("has_overgrowth"):
        og_gx, og_gy = wt["og_pos"]
        og_pt = grid_to_px(og_gx, og_gy, w, h)
        cv2.circle(overlay, og_pt, int(w * 0.068), (34, 197, 94), -1)
        cv2.circle(img, og_pt, int(w * 0.068), (74, 222, 128), 2)
        cv2.putText(img, "OVERGROWTH", (og_pt[0] - 46, og_pt[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 2)

    # 3) Core Rage Zone (Purple)
    rg1 = grid_to_px(22 + math.cos(p_r) * 9.0, 22 + math.sin(p_r) * 9.0, w, h)
    rg2 = grid_to_px(tactical_plan["core_pos"][0], tactical_plan["core_pos"][1], w, h)
    cv2.circle(overlay, rg1, int(w * 0.050), (217, 70, 239), -1)
    cv2.circle(overlay, rg2, int(w * 0.052), (217, 70, 239), -1)

    cv2.addWeighted(overlay, 0.32, img, 0.68, 0, img)

    # 4) Phase 1: Safe Opening Arrow (Cyan)
    q_start = grid_to_px(22 + math.cos(qc_r) * 21.5, 22 + math.sin(qc_r) * 21.5, w, h)
    q_end = grid_to_px(22 + math.cos(qc_r) * 11.5, 22 + math.sin(qc_r) * 11.5, w, h)
    cv2.arrowedLine(img, q_start, q_end, (255, 235, 0), 4, tipLength=0.22)
    cv2.circle(img, q_end, 13, (255, 255, 0), 2)
    open_lbl = (
        f"1. RC Charge ({int(surv['survival_prob']*100)}%)"
        if caps["opening_style"] == "RC_CHARGE"
        else f"1. QC Safe ({int(surv['survival_prob']*100)}%)" + (f" Recall@{int(tactical_plan['recall_t'])}s" if caps["has_recall"] else "")
    )
    cv2.putText(img, open_lbl, (max(10, min(w - 230, q_start[0] - 70)), max(58, q_start[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 0), 2)

    # 5) Phase 2: Opposite Funnel Arrow (Orange)
    o_start = grid_to_px(22 + math.cos(opp_r) * 21.5, 22 + math.sin(opp_r) * 21.5, w, h)
    o_end = grid_to_px(22 + math.cos(opp_r) * 12.5, 22 + math.sin(opp_r) * 12.5, w, h)
    cv2.arrowedLine(img, o_start, o_end, (0, 155, 255), 4, tipLength=0.22)
    funnel_heroes = []
    if caps.get("has_duke"):
        funnel_heroes.append("Duke")
    if caps.get("has_king"):
        funnel_heroes.append("King")
    funnel_lbl = f"2. {'+'.join(funnel_heroes) or 'Side'} Funnel"
    cv2.putText(img, funnel_lbl, (max(10, min(w - 200, o_start[0] - 60)), max(58, o_start[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 195, 255), 2)

    # 6) Phase 3: Main 3-Star Push Corridor (Bold Magenta)
    p_start = grid_to_px(22 + math.cos(p_r) * 22.0, 22 + math.sin(p_r) * 22.0, w, h)
    p_end = grid_to_px(22 - math.cos(p_r) * 8.0, 22 - math.sin(p_r) * 8.0, w, h)
    cv2.arrowedLine(img, p_start, p_end, (255, 50, 220), 6, tipLength=0.16)
    cv2.putText(img, f"3. MAIN PUSH ({caps['siege']})", (max(10, min(w - 240, p_start[0] - 90)), min(h - 18, p_start[1] + 22)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 130, 255), 2)

    # 7) Heroic Torch Safe Activation Marker (Gold, only when equipped!)
    if caps.get("has_heroic_torch"):
        tx, ty = wt["torch_pop_pos"]
        tpt = grid_to_px(tx, ty, w, h)
        cv2.circle(img, tpt, 16, (0, 215, 255), 3)
        cv2.circle(img, tpt, 6, (0, 215, 255), -1)
        cv2.putText(img, f"TORCH @{int(tactical_plan['tome_t'])}s", (max(10, tpt[0] - 50), max(58, tpt[1] - 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 230, 255), 2)

    # 8) Top HUD Summary Bar
    cv2.rectangle(img, (0, 0), (w, 42), (15, 23, 42), -1)
    hud_txt = (
        f"TH19 3* TACTICAL PLAN | {sim_est['difficulty']} | QC Safe: {int(surv['survival_prob']*100)}% | "
        f"SplitRisk: {int(wt['torch_split_risk']*100)}% | Est: {sim_est['destruction_pct']}% ({sim_est['stars']}*)"
    )
    cv2.putText(img, hud_txt, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (248, 250, 252), 2)

    cv2.imwrite(out_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_path


def format_arabic_plan_caption(tactical_plan: Dict[str, Any], army_profile: Dict[str, Any]) -> str:
    caps = tactical_plan["capabilities"]
    surv = tactical_plan["survivability"]
    wt = tactical_plan["walls_torch"]
    sim_est = tactical_plan["sim_estimate"]
    heroes = caps["active_heroes"]

    # Opening step tailored to user's actual army
    if caps["opening_style"] == "RC_CHARGE":
        rc_cfg = heroes.get("Royal Champion", {})
        rc_eq = " + ".join(rc_cfg.get("equipment", ["Electro Boots"]))
        step1 = (
            f"1️⃣ *الافتتاحية — RC Charge ({tactical_plan['qc_clock_ar']} — {tactical_plan['qc_angle_deg']}°):*\n"
            f"   أنزل `Royal Champion ({rc_eq} | {rc_cfg.get('pet','Spirit Fox')})` مع تعويذات الإخفاء (`{caps['invis_count']}× Invis`) لقص جناح آمن دون الدخول في الدوائر الحمراء."
        )
    else:
        aq_cfg = heroes.get("Archer Queen", {})
        aq_eq = " + ".join(aq_cfg.get("equipment", []))
        aq_pet = aq_cfg.get("pet", "Angry Jelly")
        recall_txt = f" ثم اسحبها بـ `Recall` عند الثانية `{int(tactical_plan['recall_t'])}s`" if caps["has_recall"] else " واتركها تلتف لتنضم للدفع الرئيسي"
        step1 = (
            f"1️⃣ *الافتتاحية — شحنة الملكة ({tactical_plan['qc_clock_ar']} — {tactical_plan['qc_angle_deg']}°):*\n"
            f"   أنزل `Ice Golem + Archer Queen ({aq_eq} | {aq_pet}) + {caps['healers']} Healers`{recall_txt}.\n"
            f"   🛡️ *أمان الملكة:* `{int(surv['survival_prob']*100)}%` — *{surv['verdict_ar']}* (تم استبعاد مناطق الخطر الحمراء)."
        )

    # Opposite funnel step
    opp_units = []
    if caps.get("has_duke"):
        dd_eq = " + ".join(heroes["Dragon Duke"].get("equipment", []))
        opp_units.append(f"`Dragon Duke ({dd_eq})`")
    if caps.get("has_king"):
        bk_eq = " + ".join(heroes["Barbarian King"].get("equipment", []))
        opp_units.append(f"`Barbarian King ({bk_eq})`")
    opp_str = " و ".join(opp_units) if opp_units else "وحدات التنظيف الجانبي"

    step2 = (
        f"2️⃣ *إغلاق الجناح المقابل ({tactical_plan['opp_clock_ar']} — {tactical_plan['opp_angle_deg']}°):*\n"
        f"   أنزل {opp_str} لتنظيف المباني الخارجية ومنع خروج الجيش عن المسار."
    )

    # Main push step
    gw_cfg = heroes.get("Grand Warden", {})
    gw_eq = " + ".join(gw_cfg.get("equipment", []))
    core_troops = ", ".join(f"{v}× {k}" for k, v in list(army_profile.get("troops", {}).items())[:4])
    step3 = (
        f"3️⃣ *الدفع الرئيسي للـ 3 نجوم ({tactical_plan['push_clock_ar']} — {tactical_plan['push_angle_deg']}°):*\n"
        f"   مسار `L-Shape` يمسح القرية بالكامل (بدون اندفاع انتحاري للتاون هول فقط): أنزل `{core_troops}` مع `Grand Warden ({gw_eq})` وآلة الحصار `{caps['siege']}`."
    )

    # Wall & Heroic Torch / Spells step
    if caps.get("has_heroic_torch"):
        og_note = "ضع `Overgrowth` على الدائرة الخضراء أولاً لقفل السحب الجانبي، ثم " if caps.get("has_overgrowth") else ""
        torch_block = (
            f"4️⃣ *السور وقدرة Heroic Torch (توقيت `{int(tactical_plan['tome_t'])}s` — النجمة الذهبية):*\n"
            f"   ⚠️ *خطر تفرق الجيش:* `{int(wt['torch_split_risk']*100)}%` — {wt['torch_risk_ar']}.\n"
            f"   {og_note}لا تُفعّل `Heroic Torch` على الأطراف أبداً؛ فعّلها فقط عند دخول الجيش للممر الضيق حتى لا يتجاوز السور ويتفرق لجهتين!"
        )
    else:
        wb_note = f"استخدم `Super Wall Breaker ({caps['swb_count']}×)`" if caps["swb_count"] > 0 else "افتح السور بـ `Jump / Siege`"
        torch_block = (
            f"4️⃣ *اختراق السور والقلب (`{int(tactical_plan['tome_t'])}s`):*\n"
            f"   {wb_note} وفعّل قدرة الآمر (`{gw_eq}`) داخل قلب القرية تحت `Rage`"
            + (" مع `Overgrowth` على الدائرة الخضراء." if caps.get("has_overgrowth") else ".")
        )

    totem_note = " • استخدم `Totem` لامتصاص ضرر الدفاعات الثقيلة/الحارس في القلب." if caps.get("has_totem") else ""

    return (
        f"🎯 *خطة 3 نجوم ذكية — {army_profile.get('name', 'Custom TH19')}*\n"
        f"• الصعوبة: *{sim_est['difficulty']}* | التوقع: *{sim_est['destruction_pct']}% ({sim_est['stars']}★)*\n"
        f"• التحليل: `{tactical_plan['source_mode']}` | الدمج العصبي: `{'مفعّل' if tactical_plan['neural_prior_used'] else 'تكتيكي صافي'}`\n\n"
        f"{step1}\n\n"
        f"{step2}\n\n"
        f"{step3}\n\n"
        f"{torch_block}\n"
        f"{totem_note}"
    ).strip()
