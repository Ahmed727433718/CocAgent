"""
Upgraded Visual Tactical Attack Blueprint Renderer + Army-Adaptive Arabic Plan Generator (v3.0).
Displays:
  - True walled Killzones (tagged RAGE+DANGER if inside Rage Spell Tower aura!)
  - Safe Opening Arrow with Queen & Healer safety %
  - Opposite Funnel Arrow with Funnel Clearing Probability % (King + Duke simulation)
  - Main 3-Star L-Shape Push Corridor
  - Dynamic Optimal Heroic Torch Star (chosen by Need x Containment, not fixed early/late!)
  - Overgrowth Anti-Split Zone (only when equipped)
"""
import math
from typing import Dict, Any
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
    opp = tactical_plan["opp_funnel"]
    sim_est = tactical_plan["sim_estimate"]

    # 1) True Walled Killzones (Red / Dark Crimson if Raged)
    for kz in tactical_plan.get("killzones", []):
        kpt = grid_to_px(kz["gx"], kz["gy"], w, h)
        col = (0, 0, 245) if kz.get("raged") else (0, 40, 220)
        lbl = "RAGE KILLZONE" if kz.get("raged") else "HIGH DPS"
        cv2.circle(overlay, kpt, int(w * 0.055), col, -1)
        cv2.circle(img, kpt, int(w * 0.055), (0, 0, 255), 2)
        cv2.putText(img, lbl, (kpt[0] - 42, kpt[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2)

    # 2) Overgrowth Anti-Split Zone (only if equipped!)
    if caps.get("has_overgrowth"):
        og_gx, og_gy = wt["og_pos"]
        og_pt = grid_to_px(og_gx, og_gy, w, h)
        cv2.circle(overlay, og_pt, int(w * 0.064), (34, 197, 94), -1)
        cv2.circle(img, og_pt, int(w * 0.064), (74, 222, 128), 2)
        cv2.putText(img, "OVERGROWTH", (og_pt[0] - 44, og_pt[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 2)

    # 3) Core Rage Zone (Purple)
    rg1 = grid_to_px(22 + math.cos(p_r) * 9.0, 22 + math.sin(p_r) * 9.0, w, h)
    rg2 = grid_to_px(tactical_plan["core_pos"][0], tactical_plan["core_pos"][1], w, h)
    cv2.circle(overlay, rg1, int(w * 0.048), (217, 70, 239), -1)
    cv2.circle(overlay, rg2, int(w * 0.050), (217, 70, 239), -1)

    cv2.addWeighted(overlay, 0.30, img, 0.70, 0, img)

    # 4) Phase 1: Safe Opening Arrow (Cyan)
    q_start = grid_to_px(22 + math.cos(qc_r) * 21.5, 22 + math.sin(qc_r) * 21.5, w, h)
    q_end = grid_to_px(22 + math.cos(qc_r) * 11.5, 22 + math.sin(qc_r) * 11.5, w, h)
    cv2.arrowedLine(img, q_start, q_end, (255, 235, 0), 4, tipLength=0.22)
    cv2.circle(img, q_end, 12, (255, 255, 0), 2)
    open_lbl = (
        f"1. RC Charge ({int(surv['survival_prob']*100)}%)"
        if caps["opening_style"] == "RC_CHARGE"
        else f"1. QC ({int(surv['survival_prob']*100)}%/H:{int(surv['healer_safety']*100)}%)" + (f" @{int(tactical_plan['recall_t'])}s" if caps["has_recall"] else "")
    )
    cv2.putText(img, open_lbl, (max(10, min(w - 250, q_start[0] - 75)), max(58, q_start[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 0), 2)

    # 5) Phase 2: Opposite Funnel Arrow (Orange) + Clearing Probability %
    o_start = grid_to_px(22 + math.cos(opp_r) * 21.5, 22 + math.sin(opp_r) * 21.5, w, h)
    o_end = grid_to_px(22 + math.cos(opp_r) * 12.5, 22 + math.sin(opp_r) * 12.5, w, h)
    cv2.arrowedLine(img, o_start, o_end, (0, 155, 255), 4, tipLength=0.22)
    funnel_lbl = f"2. Funnel Clear:{int(opp['clear_prob']*100)}%"
    cv2.putText(img, funnel_lbl, (max(10, min(w - 220, o_start[0] - 60)), max(58, o_start[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 195, 255), 2)

    # 6) Phase 3: Main 3-Star Push Corridor (Bold Magenta)
    p_start = grid_to_px(22 + math.cos(p_r) * 22.0, 22 + math.sin(p_r) * 22.0, w, h)
    p_end = grid_to_px(22 - math.cos(p_r) * 8.0, 22 - math.sin(p_r) * 8.0, w, h)
    cv2.arrowedLine(img, p_start, p_end, (255, 50, 220), 6, tipLength=0.16)
    cv2.putText(img, f"3. MAIN PUSH ({caps['siege']})", (max(10, min(w - 240, p_start[0] - 90)), min(h - 18, p_start[1] + 22)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 130, 255), 2)

    # 7) Dynamic Heroic Torch Optimal Point (Gold)
    if caps.get("has_heroic_torch"):
        tx, ty = wt["torch_pop_pos"]
        tpt = grid_to_px(tx, ty, w, h)
        cv2.circle(img, tpt, 16, (0, 215, 255), 3)
        cv2.circle(img, tpt, 6, (0, 215, 255), -1)
        cv2.putText(img, f"TORCH @{int(tactical_plan['tome_t'])}s", (max(10, tpt[0] - 50), max(58, tpt[1] - 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 230, 255), 2)

    # 8) Top HUD Bar
    cv2.rectangle(img, (0, 0), (w, 42), (15, 23, 42), -1)
    hud_txt = (
        f"TH19 v3 PRO | {sim_est['difficulty']} | QC:{int(surv['survival_prob']*100)}% | "
        f"Funnel:{int(opp['clear_prob']*100)}% | Split:{int(wt['torch_split_risk']*100)}% | Est:{sim_est['destruction_pct']}%({sim_est['stars']}*)"
    )
    cv2.putText(img, hud_txt, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (248, 250, 252), 2)

    cv2.imwrite(out_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_path


def format_arabic_plan_caption(tactical_plan: Dict[str, Any], army_profile: Dict[str, Any]) -> str:
    caps = tactical_plan["capabilities"]
    surv = tactical_plan["survivability"]
    opp = tactical_plan["opp_funnel"]
    wt = tactical_plan["walls_torch"]
    sim_est = tactical_plan["sim_estimate"]
    heroes = caps["active_heroes"]

    if caps["opening_style"] == "RC_CHARGE":
        rc_cfg = heroes.get("Royal Champion", {})
        rc_eq = " + ".join(rc_cfg.get("equipment", ["Electro Boots"]))
        step1 = (
            f"1️⃣ *الافتتاحية — RC Charge ({tactical_plan['qc_clock_ar']} — {tactical_plan['qc_angle_deg']}°):*\n"
            f"   أنزل `Royal Champion ({rc_eq} | {rc_cfg.get('pet','Spirit Fox')})` مع `{caps['invis_count']}× Invis` لقص الجناح الأول بأمان (`{int(surv['survival_prob']*100)}%`)."
        )
    else:
        aq_cfg = heroes.get("Archer Queen", {})
        aq_eq = " + ".join(aq_cfg.get("equipment", []))
        aq_pet = aq_cfg.get("pet", "Angry Jelly")
        recall_txt = f" ثم اسحبها بـ `Recall` عند `{int(tactical_plan['recall_t'])}s`" if caps["has_recall"] else " واتركها تلتف للدفع"
        step1 = (
            f"1️⃣ *الافتتاحية — شحنة الملكة ({tactical_plan['qc_clock_ar']} — {tactical_plan['qc_angle_deg']}°):*\n"
            f"   `Ice Golem + Queen ({aq_eq} | {aq_pet}) + {caps['healers']} Healers`{recall_txt}.\n"
            f"   🛡️ *أمان الملكة:* `{int(surv['survival_prob']*100)}%` | *أمان المعالجات (ضد الفايرسبيتر والجوي):* `{int(surv['healer_safety']*100)}%` — *{surv['verdict_ar']}*."
        )

    opp_units = []
    if caps.get("has_duke"):
        dd_cfg = heroes["Dragon Duke"]
        opp_units.append(f"`Dragon Duke ({' + '.join(dd_cfg.get('equipment',[]))} | {dd_cfg.get('pet','')})`")
    if caps.get("has_king"):
        bk_cfg = heroes["Barbarian King"]
        opp_units.append(f"`King ({' + '.join(bk_cfg.get('equipment',[]))} | {bk_cfg.get('pet','')})`")
    opp_str = " و ".join(opp_units) if opp_units else "وحدات التنظيف الجانبي"
    duke_tip = "\n   🐉 *تنبيه الدوق:* لا تنزل بالونات أو تنين صغير بجانبه حتى لا تتعطل قدرته الفردية (`Royal Rampage +100%` ضرر)." if caps.get("has_duke") else ""

    step2 = (
        f"2️⃣ *إغلاق الجناح المقابل ({tactical_plan['opp_clock_ar']} — {tactical_plan['opp_angle_deg']}°):*\n"
        f"   أنزل {opp_str}.\n"
        f"   📊 *احتمال نجاح إغلاق الجناح:* `{int(opp['clear_prob']*100)}%` (وقت صمود متوقع `~{opp['time_alive_est']}s`) — *{opp['verdict_ar']}*.{duke_tip}"
    )

    gw_cfg = heroes.get("Grand Warden", {})
    gw_eq = " + ".join(gw_cfg.get("equipment", []))
    core_troops = ", ".join(f"{v}× {k}" for k, v in list(army_profile.get("troops", {}).items())[:4])
    step3 = (
        f"3️⃣ *الدفع الرئيسي للـ 3 نجوم ({tactical_plan['push_clock_ar']} — {tactical_plan['push_angle_deg']}°):*\n"
        f"   مسار `L-Shape` كامل: `{core_troops}` + `Grand Warden ({gw_eq})` + `{caps['siege']}`."
    )

    if caps.get("has_heroic_torch"):
        og_note = "ضع `Overgrowth` على الدائرة الخضراء أولاً لقفل السحب الجانبي. " if caps.get("has_overgrowth") else ""
        step4 = (
            f"4️⃣ *الشعلة البطولية `Heroic Torch` (توقيت `{int(tactical_plan['tome_t'])}s` — النجمة الذهبية):*\n"
            f"   🔥 *التوقيت الأمثل:* {wt['torch_phase_ar']}.\n"
            f"   ⚠️ *خطر التفرق عند هذه النقطة:* `{int(wt['torch_split_risk']*100)}%` — {wt['torch_risk_ar']}.\n"
            f"   {og_note}الهدف: تفعيلها بالضبط عند الحاجة لاختراق السور مع بقاء الجيش كتلة واحدة."
        )
    else:
        step4 = (
            f"4️⃣ *اختراق السور والقلب (`{int(tactical_plan['tome_t'])}s`):*\n"
            f"   افتح السور بـ `Super Wall Breaker / Siege` وفعّل قدرة الآمر (`{gw_eq}`) تحت `Rage`."
        )

    totem_note = "\n• استخدم `Totem` أمام الدفاعات الثقيلة/الحارس لحماية السوبر بولر." if caps.get("has_totem") else ""

    return (
        f"🎯 *خطة 3 نجوم احترافية (v3) — {army_profile.get('name', 'Custom TH19')}*\n"
        f"• الصعوبة: *{sim_est['difficulty']}* | التوقع: *{sim_est['destruction_pct']}% ({sim_est['stars']}★)*\n"
        f"• المحرك: `{tactical_plan['source_mode']}` | الدمج العصبي: `{'مفعّل' if tactical_plan['neural_prior_used'] else 'تكتيكي فيزيائي'}`\n\n"
        f"{step1}\n\n"
        f"{step2}\n\n"
        f"{step3}\n\n"
        f"{step4}{totem_note}"
    ).strip()
