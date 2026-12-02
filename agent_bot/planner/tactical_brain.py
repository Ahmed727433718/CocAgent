"""
Pro-Level TH19 3-Star Tactical Brain (v3.0 — Deep Physics & Esports Logic).

Core Upgrades (v3.0):
  1. True Additive Defense-Stat Threat Model: Evaluates ALL defenses + Rage Spell Tower aura (x1.60)
     without blindly assuming a Rage zone always outranks a denser un-raged defense cluster.
  2. Healer-Cloud Firespitter Geometry: Models Healers hovering ~5 tiles BEHIND the Archer Queen.
     Firespitter hitting the Queen alone is manageable; Firespitter piercing through to Healers is lethal!
  3. Probabilistic Funnel Clearing Engine (King + Dragon Duke): Does NOT require funnel heroes to survive —
     instead simulates their actual EHP + DPS + Equipment Burst vs the flank's real DPS + HP + Difficulty
     modifiers to compute exact `funnel_clear_prob` (0–100%) and rejects flanks they would fail to close!
  4. Dynamic Need × Containment Heroic Torch Optimizer: Scans along the entire push corridor (no fixed
     early/late rule!) to find the exact tile where Wall-Bypass Need is high AND Lateral Split Risk is low!
"""
import os
import math
from typing import Dict, Any, Tuple, Optional
import numpy as np

from bot.army_profile import extract_tactical_capabilities
from planner.th19_defense_db import DIFFICULTY_MODIFIERS, HERO_FUNNEL_SPECS

CLOCK_LABELS = [
    (0, "3:00 (شرق)"), (30, "4:00 (جنوب شرق)"), (60, "5:00 (جنوب شرق)"),
    (90, "6:00 (جنوب)"), (120, "7:00 (جنوب غرب)"), (150, "8:00 (جنوب غرب)"),
    (180, "9:00 (غرب)"), (210, "10:00 (شمال غرب)"), (240, "11:00 (شمال غرب)"),
    (270, "12:00 (شمال)"), (300, "1:00 (شمال شرق)"), (330, "2:00 (شمال شرق)"),
]


def angle_to_clock_ar(deg: float) -> str:
    d = deg % 360.0
    best = min(CLOCK_LABELS, key=lambda x: min(abs(d - x[0]), 360.0 - abs(d - x[0])))
    return best[1]


def _ang_diff_deg(a: float, b: float) -> float:
    d = abs((a - b) % 360.0)
    return min(d, 360.0 - d)


def _sample_wedge(
    grid: np.ndarray,
    angle_deg: float,
    r_min: float,
    r_max: float,
    half_width_deg: float = 18.0,
) -> Tuple[float, float]:
    yy, xx = np.mgrid[0:44, 0:44]
    dx = xx - 22.0
    dy = yy - 22.0
    r = np.hypot(dx, dy)
    ang = (np.degrees(np.arctan2(dy, dx)) + 360.0) % 360.0
    diff = np.abs(((ang - angle_deg + 180.0) % 360.0) - 180.0)
    mask = (r >= r_min) & (r <= r_max) & (diff <= half_width_deg)
    if not np.any(mask):
        return 0.0, 0.0
    vals = grid[mask]
    return float(vals.mean()), float(np.percentile(vals, 90))


def _sample_disk(grid: np.ndarray, cx: float, cy: float, radius: float) -> float:
    yy, xx = np.mgrid[0:44, 0:44]
    mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (radius ** 2)
    if not np.any(mask):
        return 0.0
    return float(grid[mask].mean())


def _sample_corridor(
    grid: np.ndarray,
    push_angle_deg: float,
    half_width_tiles: float = 4.5,
    r_start: float = 21.0,
    r_end: float = -10.0,
) -> float:
    rad = math.radians(push_angle_deg)
    ux, uy = -math.cos(rad), -math.sin(rad)
    px, py = -uy, ux
    yy, xx = np.mgrid[0:44, 0:44]
    dx = xx - 22.0
    dy = yy - 22.0
    proj_out = dx * math.cos(rad) + dy * math.sin(rad)
    perp = np.abs(dx * px + dy * py)
    mask = (proj_out <= r_start) & (proj_out >= r_end) & (perp <= half_width_tiles)
    if not np.any(mask):
        return 0.0
    return float(grid[mask].mean())


def _eval_opening_survivability(
    base: Dict[str, Any],
    angle_deg: float,
    difficulty: str,
    caps: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Evaluate Queen Charge / RC Charge survivability using:
      - Queen body exposure (r=10..18)
      - Healer Cloud exposure ~5 tiles BEHIND Queen (r=15..22) for Firespitter pierce & Air Defense sniping!
      - True effective DPS (already includes Rage Spell Tower x1.60 where applicable)
    """
    threat = base["threat_map"]
    healer_map = base.get("healer_threat_map", base["air_threat"])
    density = base["density_map"]
    walls = base["wall_map"]

    dmod = DIFFICULTY_MODIFIERS.get(difficulty, DIFFICULTY_MODIFIERS["no_modifiers"])
    diff_mult = dmod["def_dps"]
    atk_mult = dmod["atk_hero"]

    # Queen body zone (r=10..18)
    mean_dps, peak_dps = _sample_wedge(threat, angle_deg, r_min=9.5, r_max=18.5, half_width_deg=17.0)
    # Healer cloud zone (~5 tiles behind Queen: r=14.5..22.0)
    _, healer_peak = _sample_wedge(healer_map, angle_deg, r_min=14.0, r_max=22.0, half_width_deg=18.0)
    mean_den, _ = _sample_wedge(density, angle_deg, r_min=10.5, r_max=21.0, half_width_deg=18.0)
    mean_wall, _ = _sample_wedge(walls, angle_deg, r_min=11.0, r_max=19.5, half_width_deg=16.0)

    # Check Firespitter pierce alignment if YOLO detected exact Firespitters
    rad = math.radians(angle_deg)
    queen_x, queen_y = 22.0 + math.cos(rad) * 14.0, 22.0 + math.sin(rad) * 14.0
    healer_x, healer_y = 22.0 + math.cos(rad) * 19.0, 22.0 + math.sin(rad) * 19.0
    fs_healer_penalty = 0.0
    for fs in base.get("firespitters", []):
        d_q = math.hypot(queen_x - fs["gx"], queen_y - fs["gy"])
        d_h = math.hypot(healer_x - fs["gx"], healer_y - fs["gy"])
        # If Firespitter is in front of Queen AND Healers lie directly behind Queen along the firing line (d_h > d_q and <= 16)
        if d_q <= 13.0 and d_h <= 16.5 and d_h > d_q + 2.5:
            fs_healer_penalty = max(fs_healer_penalty, 0.30)

    # Proximity to top walled killzones
    min_kz_dist = 99.0
    kz_intensity = 0.0
    for kz in base.get("killzones", []):
        d = math.hypot(queen_x - kz["gx"], queen_y - kz["gy"])
        if d < min_kz_dist:
            min_kz_dist = d
            kz_intensity = kz["intensity"]

    opening = caps["opening_style"]
    if opening == "RC_CHARGE":
        raw_danger = (0.55 * mean_dps + 0.45 * peak_dps) * diff_mult
        sustain_bonus = (0.05 * min(6, caps["invis_count"]) + 0.04 * min(3, caps["freeze_count"])) * atk_mult
        healer_safety = 1.0
    else:
        jelly_risk = 1.12 if caps["aq_targets_defenses_first"] else 1.0
        # Healer cloud safety is modeled separately: Firespitter/AD hitting Healers is much deadlier than hitting Queen alone!
        healer_danger = (healer_peak * 0.42 + fs_healer_penalty) * diff_mult if caps["healers"] >= 4 else 0.0
        healer_safety = float(np.clip(1.0 - healer_danger, 0.10, 0.99))

        queen_body_danger = (0.48 * mean_dps + 0.52 * peak_dps) * jelly_risk * diff_mult
        sustain_bonus = (
            (0.15 if caps["healers"] >= 5 else 0.08 if caps["healers"] >= 3 else 0.0) * healer_safety
            + (0.09 if caps["aq_has_self_sustain"] else 0.0) * atk_mult
            + 0.045 * min(3, caps["freeze_count"] + caps["invis_count"])
            + (0.05 if caps["rage_count"] >= 2 else 0.0)
        )
        raw_danger = queen_body_danger + 0.55 * healer_danger

    kz_penalty = 0.24 * kz_intensity if min_kz_dist < 6.5 else 0.0
    effective_danger = max(0.0, raw_danger + kz_penalty - sustain_bonus)
    survival_prob = float(np.clip(1.0 - effective_danger * 0.85, 0.05, 0.98))

    if survival_prob < 0.50 or healer_safety < 0.45 or (min_kz_dist < 5.5 and peak_dps * diff_mult > 0.78):
        verdict = "GRAVEYARD"
        verdict_ar = "مقبرة (مرفوض)"
    elif survival_prob < 0.70:
        verdict = "MODERATE"
        verdict_ar = "متوسط المخاطرة (يحتاج تجميد/غضب)"
    else:
        verdict = "SAFE"
        verdict_ar = "آمن ومستقر"

    funnel_value = float(np.clip(mean_den * 1.4, 0.0, 1.0))
    return {
        "survival_prob": round(survival_prob, 2),
        "healer_safety": round(healer_safety, 2),
        "verdict": verdict,
        "verdict_ar": verdict_ar,
        "mean_dps": round(mean_dps, 2),
        "peak_dps": round(peak_dps, 2),
        "funnel_value": round(funnel_value, 2),
        "wall_density": round(mean_wall, 2),
    }


def _eval_opposite_funnel_clearing(
    base: Dict[str, Any],
    opp_angle: float,
    difficulty: str,
    caps: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Simulate whether the Opposite Funnel Heroes (e.g., Dragon Duke + Barbarian King)
    will ACTUALLY finish closing the flank BEFORE dying!
    Note: Hero survival is NOT required — finishing the funnel job IS!
    """
    threat = base["threat_map"]
    density = base["density_map"]
    rage_map = base.get("rage_boost_map", np.ones((44, 44), dtype=np.float32))
    dmod = DIFFICULTY_MODIFIERS.get(difficulty, DIFFICULTY_MODIFIERS["no_modifiers"])

    mean_dps, peak_dps = _sample_wedge(threat, opp_angle, r_min=10.0, r_max=21.0, half_width_deg=18.0)
    mean_den, _ = _sample_wedge(density, opp_angle, r_min=11.0, r_max=21.0, half_width_deg=18.0)
    _, peak_rage = _sample_wedge(rage_map, opp_angle, r_min=10.0, r_max=20.0, half_width_deg=16.0)

    # Calculate total clearing power of the user's actual opposite-funnel heroes
    total_ehp = 0.0
    total_dps = 0.0
    total_burst = 0.0
    active = caps["active_heroes"]

    funnel_hero_names = []
    if caps.get("has_duke"):
        funnel_hero_names.append("Dragon Duke")
    if caps.get("has_king"):
        funnel_hero_names.append("Barbarian King")
    if not funnel_hero_names and caps.get("has_rc") and caps["opening_style"] != "RC_CHARGE":
        funnel_hero_names.append("Royal Champion")

    for hname in funnel_hero_names:
        spec = HERO_FUNNEL_SPECS.get(hname, {"base_ehp": 8000.0, "base_dps": 700.0, "burst_damage": 4000.0})
        cfg = active.get(hname, {})
        eq_str = " ".join(cfg.get("equipment", [])).lower()
        pet_str = cfg.get("pet", "").lower()

        ehp = spec["base_ehp"] * dmod["atk_hero"]
        dps = spec["base_dps"] * dmod["atk_hero"]
        burst = spec["burst_damage"] * dmod["atk_hero"]

        # Equipment & Pet bonuses grounded in verified mechanics
        if "spirit fox" in pet_str:
            ehp *= 1.32   # Periodic 4s invisibility drastically extends funnel time
        elif "phoenix" in pet_str:
            ehp *= 1.28   # 8s invulnerable egg revive guarantees extra funnel buildings!
        elif "frosty" in pet_str:
            ehp *= 1.15   # Slows defenses & defending heroes
        if "stun blaster" in eq_str:
            ehp *= 1.18   # Stuns nearby defenses/heroes
        if "electro fangs" in eq_str or "spiky ball" in eq_str:
            burst *= 1.25
        if "snake bracelet" in eq_str:
            ehp *= 1.15

        total_ehp += ehp
        total_dps += dps
        total_burst += burst

    if total_ehp <= 0:
        # Trash-troop funnel only (Baby Dragon / Wizard)
        total_ehp, total_dps, total_burst = 3200.0, 350.0, 800.0

    # Estimate true incoming DPS in this flank (scaled to realistic TH19 Legend DPS: 450..2400 DPS)
    est_incoming_dps = (420.0 + (0.55 * mean_dps + 0.45 * peak_dps) * 1650.0) * dmod["def_dps"]
    if peak_rage > 1.05:
        est_incoming_dps *= 1.25  # Extra burst spike when Rage Tower triggers on flank

    # Check proximity to killzones & defending heroes
    rad = math.radians(opp_angle)
    fx, fy = 22.0 + math.cos(rad) * 15.0, 22.0 + math.sin(rad) * 15.0
    for kz in base.get("killzones", []):
        if math.hypot(fx - kz["gx"], fy - kz["gy"]) < 6.5:
            est_incoming_dps *= 1.28
    def_heroes_nearby = sum(1 for (hx, hy) in base.get("defending_heroes_pos", []) if math.hypot(fx - hx, fy - hy) < 8.0)
    if def_heroes_nearby > 0:
        est_incoming_dps += def_heroes_nearby * 520.0 * dmod["def_hero"]

    # Expected time alive (seconds) & total damage dealt before dying
    time_alive = total_ehp / max(300.0, est_incoming_dps)
    total_damage_output = total_burst + total_dps * min(time_alive, 28.0)

    # Required damage to clear ~4-5 funnel buildings (proportional to flank building density)
    required_funnel_hp = 16000.0 + mean_den * 18000.0
    clear_ratio = total_damage_output / max(1.0, required_funnel_hp)
    clear_prob = float(np.clip(clear_ratio * 0.78, 0.12, 0.98))

    if clear_prob >= 0.72:
        verdict = "RELIABLE"
        verdict_ar = "مضمون الإغلاق (حتى لو ماتا بعد إغلاق الجناح)"
    elif clear_prob >= 0.52:
        verdict = "TIGHT"
        verdict_ar = "ممكن لكنه ضيق (يحتاج دعم آيس غولم أو تجميد)"
    else:
        verdict = "FAIL_RISK"
        verdict_ar = "خطر فشل إغلاق الجناح — كثافة دفاعية عالية جداً"

    return {
        "clear_prob": round(clear_prob, 2),
        "time_alive_est": round(time_alive, 1),
        "verdict": verdict,
        "verdict_ar": verdict_ar,
        "heroes_used": funnel_hero_names,
        "rage_in_flank": bool(peak_rage > 1.05),
    }


def _find_optimal_torch_and_walls(
    base: Dict[str, Any],
    push_angle: float,
    qc_angle: float,
    opp_angle: float,
    caps: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Dynamic Need × Containment Heroic Torch Optimizer (NO hardcoded early/late rule!):
    Scans every point along the push corridor from r=16 down to r=2 to find the exact tile where:
      - Wall-bypass need + heavy defense pressure are HIGH
      - Lateral split pull is LOW (flanks already cleared or sealed by Overgrowth!)
    """
    walls = base["wall_map"]
    density = base["density_map"]
    threat = base["threat_map"]

    rad = math.radians(push_angle)
    ux, uy = -math.cos(rad), -math.sin(rad)   # inward direction
    px, py = -uy, ux                          # perpendicular (left/right flanks)

    # Determine which side is cleared by QC and which by Opposite Funnel
    left_a = (push_angle + 36.0) % 360.0
    right_a = (push_angle - 36.0) % 360.0
    left_cleared = (_ang_diff_deg(left_a, qc_angle) < 48.0) or (_ang_diff_deg(left_a, opp_angle) < 48.0)
    right_cleared = (_ang_diff_deg(right_a, qc_angle) < 48.0) or (_ang_diff_deg(right_a, opp_angle) < 48.0)

    # Scan candidate Torch activation depths along the push corridor (r=15.5 -> r=2.0)
    best_u = -1e9
    best_pt = (22.0, 22.0)
    best_r = 9.0
    best_split_risk = 0.45
    best_og_pos = (22.0, 22.0)

    for r_pos in np.linspace(15.0, 2.0, 10):
        cx = float(np.clip(22.0 + math.cos(rad) * r_pos, 5.0, 39.0))
        cy = float(np.clip(22.0 + math.sin(rad) * r_pos, 5.0, 39.0))

        # 1) Wall Barrier Need right ahead of this tile (next 5 tiles inward)
        ahead_x = float(np.clip(cx + ux * 3.5, 4.0, 40.0))
        ahead_y = float(np.clip(cy + uy * 3.5, 4.0, 40.0))
        wall_need = _sample_disk(walls, ahead_x, ahead_y, radius=3.5)
        pressure_need = _sample_disk(threat, ahead_x, ahead_y, radius=4.5)

        # 2) Lateral Split Pull on Left and Right sides of THIS exact tile!
        lx, ly = float(np.clip(cx + px * 7.0, 3.0, 41.0)), float(np.clip(cy + py * 7.0, 3.0, 41.0))
        rx, ry = float(np.clip(cx - px * 7.0, 3.0, 41.0)), float(np.clip(cy - py * 7.0, 3.0, 41.0))
        l_pull = _sample_disk(density, lx, ly, radius=4.0) * (0.35 if (left_cleared and r_pos > 9.0) else 1.0)
        r_pull = _sample_disk(density, rx, ry, radius=4.0) * (0.35 if (right_cleared and r_pos > 9.0) else 1.0)

        if caps["has_overgrowth"]:
            # Overgrowth seals whichever lateral flank pulls harder!
            og_pt = (lx, ly) if l_pull >= r_pull else (rx, ry)
            split_risk = min(l_pull, r_pull) * 0.75 + max(l_pull, r_pull) * 0.25
        else:
            og_pt = (lx, ly) if l_pull >= r_pull else (rx, ry)
            split_risk = max(l_pull, r_pull)

        if caps["has_heroic_torch"]:
            # Torch disables walls -> split risk amplifies if flanks aren't clean!
            eff_split = float(np.clip(split_risk * 1.35, 0.05, 0.98))
            need = 0.55 * wall_need + 0.45 * pressure_need
            utility = need * (1.10 - 0.85 * eff_split)
        else:
            eff_split = float(np.clip(split_risk * 0.70, 0.05, 0.90))
            utility = pressure_need * (1.0 - 0.4 * eff_split)

        if utility > best_u:
            best_u = utility
            best_pt = (cx, cy)
            best_r = float(r_pos)
            best_split_risk = eff_split
            best_og_pos = og_pt

    # Translate optimal physical depth `best_r` into exact tactical phase & timing!
    if best_r >= 11.5:
        torch_phase_ar = "مبكر (عند أول جدار رئيسي لأن الجناحين مغلقان وهناك حاجة لاختراق سريع)"
        depth_delay = 10.0
    elif best_r >= 6.5:
        torch_phase_ar = "متوسط (عند دخول قلب القرية لابتلاع التاون هول/القلب بدون تفرق)"
        depth_delay = 15.0
    else:
        torch_phase_ar = "متأخر (داخل العمق الخلفي لاختراق الجدران الأخيرة بعد إغلاق الأطراف)"
        depth_delay = 20.0

    corridor_walls = _sample_corridor(walls, push_angle, half_width_tiles=4.0, r_start=19.0, r_end=2.0)
    wall_penalty = 0.0
    if not caps["has_heroic_torch"] and caps["wall_break_capacity"] < 3:
        wall_penalty = corridor_walls * 40.0

    if not caps["has_heroic_torch"]:
        torch_risk_ar = "غير مجهّز بـ Heroic Torch — الاعتماد على فتح السور الطبيعي"
    elif best_split_risk < 0.35:
        torch_risk_ar = "منخفض (الممر محكم في هذه النقطة)"
    elif best_split_risk < 0.58:
        torch_risk_ar = "متوسط (احرص على إكمال التنظيف الجانبي قبل الضغط على الشعلة)"
    else:
        torch_risk_ar = "مرتفع (تأكد من اصطفاف السوبر بولر بكتلة واحدة قبل التفعيل)"

    return {
        "corridor_walls": round(corridor_walls, 2),
        "torch_split_risk": round(best_split_risk, 2),
        "torch_risk_ar": torch_risk_ar,
        "torch_phase_ar": torch_phase_ar,
        "torch_depth_delay": depth_delay,
        "torch_pop_pos": (round(best_pt[0], 1), round(best_pt[1], 1)),
        "og_pos": (round(best_og_pos[0], 1), round(best_og_pos[1], 1)),
        "wall_penalty": round(wall_penalty, 2),
    }


def _get_neural_prior(base: Dict[str, Any], difficulty: str) -> Optional[Dict[str, float]]:
    agent_path = os.environ.get("AGENT_WEIGHTS", "checkpoints/agent_best.pt")
    if not os.path.exists(agent_path):
        return None
    try:
        import torch
        from agent.action_codec import decode_action, difficulty_to_onehot
        ckpt = torch.load(agent_path, map_location="cpu")
        state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
        try:
            from agent.policy_net import TitanBrain
            tier = ckpt.get("tier", "pro") if isinstance(ckpt, dict) else "pro"
            model = TitanBrain(tier=tier)
            model.load_state_dict(state, strict=False)
        except Exception:
            from agent.policy_net import TH19SuperBowlerNet
            model = TH19SuperBowlerNet()
            model.load_state_dict(state, strict=False)
        model.eval()
        grid = torch.from_numpy(base["spatial_10ch"][None, ...])
        dvec = torch.from_numpy(difficulty_to_onehot(difficulty)[None, ...])
        with torch.no_grad():
            mean, _, _ = model(grid, dvec)
            return decode_action(mean[0].numpy())
    except Exception:
        return None


def compute_tactical_plan(
    base: Dict[str, Any],
    difficulty: str,
    army_profile: Dict[str, Any],
) -> Dict[str, Any]:
    caps = extract_tactical_capabilities(army_profile)
    neural_prior = _get_neural_prior(base, difficulty)

    core_gx, core_gy = base["core_pos"]
    core_angle = (math.degrees(math.atan2(core_gy - 22.0, core_gx - 22.0)) + 360.0) % 360.0
    core_dist_from_center = math.hypot(core_gx - 22.0, core_gy - 22.0)

    angles_24 = [float(a) for a in range(0, 360, 15)]
    surv_cache = {a: _eval_opening_survivability(base, a, difficulty, caps) for a in angles_24}
    funnel_cache = {a: _eval_opposite_funnel_clearing(base, a, difficulty, caps) for a in angles_24}

    best_score = -1e9
    best_result = None

    for qc_a in angles_24:
        surv = surv_cache[qc_a]
        graveyard_pen = -500.0 if surv["verdict"] == "GRAVEYARD" else (-30.0 if surv["verdict"] == "MODERATE" else 0.0)

        for push_a in angles_24:
            sep = _ang_diff_deg(qc_a, push_a)
            if caps["opening_style"] in ("QUEEN_CHARGE_RECALL", "RC_CHARGE"):
                if sep < 50.0 or sep > 135.0:
                    continue
                ideal_sep = 90.0
            else:
                if sep < 25.0 or sep > 80.0:
                    continue
                ideal_sep = 45.0

            signed_delta = ((qc_a - push_a + 180.0) % 360.0) - 180.0
            opp_sign = -1.0 if signed_delta >= 0 else 1.0
            # Snap opposite funnel to nearest 15 deg sector to use cached clearing simulation
            opp_a = round(((push_a + opp_sign * 45.0) % 360.0) / 15.0) * 15.0 % 360.0
            opp_eval = funnel_cache[opp_a]

            # 1) Opening Survivability (Queen + Healer-Cloud Firespitter Safety)
            s_opening = (
                surv["survival_prob"] * 95.0
                + surv["healer_safety"] * 40.0
                + surv["funnel_value"] * 40.0
                + graveyard_pen
            )

            # 2) Opposite Funnel Clearing Probability (King + Duke simulation — survival NOT required, clearing IS!)
            opp_fail_pen = -140.0 if opp_eval["verdict"] == "FAIL_RISK" else (-25.0 if opp_eval["verdict"] == "TIGHT" else 0.0)
            s_opp_funnel = opp_eval["clear_prob"] * 85.0 + opp_fail_pen

            # 3) Anti-2-Star-Rush & True 3-Star L-Shape Pathing
            corridor_value = _sample_corridor(base["density_map"], push_angle_deg=push_a, half_width_tiles=5.0, r_start=20.0, r_end=-12.0)
            corridor_threat = _sample_corridor(base["threat_map"], push_angle_deg=push_a, half_width_tiles=5.0, r_start=18.0, r_end=-8.0)
            l_shape_bonus = 35.0 * (1.0 - abs(sep - ideal_sep) / 90.0)

            th_rush_pen = 0.0
            if core_dist_from_center > 3.5:
                ang_to_core = _ang_diff_deg(push_a, core_angle)
                if ang_to_core < 25.0:
                    th_rush_pen = -45.0
                elif 45.0 <= ang_to_core <= 135.0:
                    th_rush_pen = +22.0

            s_pathing = corridor_value * 70.0 + corridor_threat * 45.0 + l_shape_bonus + th_rush_pen

            # 4) Dynamic Need × Containment Heroic Torch + Wall Score
            wt = _find_optimal_torch_and_walls(base, push_a, qc_a, opp_a, caps)
            torch_pen = wt["torch_split_risk"] * (85.0 if caps["has_heroic_torch"] else 28.0)
            s_walls = -torch_pen - wt["wall_penalty"]

            # 5) Soft Neural Prior
            s_prior = 0.0
            if neural_prior is not None:
                d_qc = _ang_diff_deg(qc_a, neural_prior["qc_angle_deg"])
                d_pu = _ang_diff_deg(push_a, neural_prior["push_angle_deg"])
                s_prior = 14.0 * math.exp(-((d_qc / 45.0) ** 2 + (d_pu / 45.0) ** 2))

            total_score = s_opening + s_opp_funnel + s_pathing + s_walls + s_prior
            if total_score > best_score:
                best_score = total_score
                recall_t = 28.0 if surv["verdict"] == "MODERATE" else 33.0
                if caps["opening_style"] == "RC_CHARGE":
                    recall_t = 35.0

                base_t = recall_t if caps["has_recall"] else 24.0
                tome_t = round(base_t + wt["torch_depth_delay"], 1)

                est_pct = int(np.clip(
                    70
                    + surv["survival_prob"] * 14
                    + opp_eval["clear_prob"] * 12
                    + (1.0 - wt["torch_split_risk"]) * 10
                    - (5 if difficulty in ("legend_1", "esports") else 0),
                    65, 100
                ))
                est_stars = 3 if est_pct >= 94 else 2

                best_result = {
                    "qc_angle_deg": qc_a,
                    "push_angle_deg": push_a,
                    "opp_angle_deg": opp_a,
                    "funnel_offset_rad": round(math.radians(opp_sign * 45.0), 3),
                    "recall_t": recall_t,
                    "tome_t": tome_t,
                    "qc_clock_ar": angle_to_clock_ar(qc_a),
                    "push_clock_ar": angle_to_clock_ar(push_a),
                    "opp_clock_ar": angle_to_clock_ar(opp_a),
                    "survivability": surv,
                    "opp_funnel": opp_eval,
                    "walls_torch": wt,
                    "capabilities": caps,
                    "killzones": base.get("killzones", []),
                    "core_pos": base["core_pos"],
                    "source_mode": base["source_mode"],
                    "neural_prior_used": neural_prior is not None,
                    "tactical_score": round(total_score, 1),
                    "sim_estimate": {
                        "difficulty": difficulty,
                        "destruction_pct": est_pct,
                        "stars": est_stars,
                        "siege_selected": caps["siege"],
                    },
                }

    return best_result
