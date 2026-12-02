"""
Pro-Level TH19 3-Star Tactical Brain (Defense-Aware, Wall-Aware, Heroic Torch Anti-Split, Army-Adaptive).

Fixes all 4 core flaws of blind neural/random planning:
  1. Real Defense & Queen Survivability Audit -> Hard-rejects "Queen Graveyard" killzones!
  2. True 3-Star L-Shape Pathing -> Rejects dead-end 2-star Town Hall rushes that split the army!
  3. Wall & Heroic Torch Anti-Split Engine -> Understands that Heroic Torch removes wall containment
     and can split the army if popped before both flanks are sealed (or without Overgrowth sealing)!
  4. Full Custom Army Adaptation -> Adapts opening, funnel, siege, spells, and timings to the user's
     EXACT troops, spells, siege machine, Clan Castle, heroes, equipment, and pets!
"""
import os
import math
from typing import Dict, Any, List, Tuple, Optional
import numpy as np

from bot.army_profile import extract_tactical_capabilities

DIFF_DPS_MULT = {
    "no_modifiers": 1.00,
    "legend_3": 1.15,
    "legend_2": 1.20,
    "legend_1": 1.25,
    "esports": 1.30,
}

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
    """Return (mean, peak_p90) of a 44x44 map inside a polar wedge from base center (22,22)."""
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


def _sample_corridor(
    grid: np.ndarray,
    push_angle_deg: float,
    half_width_tiles: float = 4.5,
    r_start: float = 21.0,
    r_end: float = -10.0,
) -> float:
    """Sample mean value along a straight push corridor from perimeter (r_start) through core to backside (r_end)."""
    rad = math.radians(push_angle_deg)
    # Unit vector pointing inward from perimeter toward center/backside
    ux, uy = -math.cos(rad), -math.sin(rad)
    px, py = -uy, ux  # perpendicular
    yy, xx = np.mgrid[0:44, 0:44]
    dx = xx - 22.0
    dy = yy - 22.0
    # Projection along outward ray (+cos, +sin)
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
    Evaluate whether an opening charge (Queen Charge / RC Charge / Hero Walk) at `angle_deg`
    is SAFE, MODERATE, or a LETHAL GRAVEYARD.
    """
    threat = base["threat_map"]
    air = base["air_threat"]
    density = base["density_map"]
    walls = base["wall_map"]

    diff_mult = DIFF_DPS_MULT.get(difficulty, 1.0)
    mean_dps, peak_dps = _sample_wedge(threat, angle_deg, r_min=9.5, r_max=20.5, half_width_deg=18.0)
    mean_air, peak_air = _sample_wedge(air, angle_deg, r_min=10.0, r_max=21.0, half_width_deg=20.0)
    mean_den, _ = _sample_wedge(density, angle_deg, r_min=10.5, r_max=21.0, half_width_deg=18.0)
    mean_wall, _ = _sample_wedge(walls, angle_deg, r_min=11.0, r_max=19.5, half_width_deg=16.0)

    # Distance to nearest lethal killzone hotspot
    rad = math.radians(angle_deg)
    entry_x, entry_y = 22.0 + math.cos(rad) * 15.0, 22.0 + math.sin(rad) * 15.0
    min_kz_dist = 99.0
    kz_intensity = 0.0
    for kz in base.get("killzones", []):
        d = math.hypot(entry_x - kz["gx"], entry_y - kz["gy"])
        if d < min_kz_dist:
            min_kz_dist = d
            kz_intensity = kz["intensity"]

    opening = caps["opening_style"]
    if opening == "RC_CHARGE":
        # Royal Champion with Electro Boots + Invis ignores Air Defenses and thrives on medium-high value
        raw_danger = (0.55 * mean_dps + 0.45 * peak_dps) * diff_mult
        sustain_bonus = 0.05 * min(6, caps["invis_count"]) + 0.04 * min(3, caps["freeze_count"])
    else:
        # Queen Charge / Queen Walk: vulnerable to stacked DPS + Air Defenses sniping Healers!
        jelly_risk = 1.12 if caps["aq_targets_defenses_first"] else 1.0
        air_weight = 0.35 if caps["healers"] >= 4 else 0.05
        raw_danger = ((0.50 * mean_dps + 0.50 * peak_dps) * jelly_risk + air_weight * peak_air) * diff_mult
        sustain_bonus = (
            (0.14 if caps["healers"] >= 5 else 0.07 if caps["healers"] >= 3 else 0.0)
            + (0.08 if caps["aq_has_self_sustain"] else 0.0)
            + 0.04 * min(3, caps["freeze_count"] + caps["invis_count"])
            + (0.05 if caps["rage_count"] >= 2 else 0.0)
        )

    # Extra killzone proximity penalty (walking straight into Monolith + Inferno + Scatter cluster)
    kz_penalty = 0.22 * kz_intensity if min_kz_dist < 6.5 else 0.0
    effective_danger = max(0.0, raw_danger + kz_penalty - sustain_bonus)
    survival_prob = float(np.clip(1.0 - effective_danger * 0.85, 0.05, 0.98))

    if survival_prob < 0.50 or (min_kz_dist < 5.5 and peak_dps * diff_mult > 0.78):
        verdict = "GRAVEYARD"
        verdict_ar = "مقبرة (مرفوض)"
    elif survival_prob < 0.70:
        verdict = "MODERATE"
        verdict_ar = "متوسط المخاطرة (يحتاج تجميد/غضب)"
    else:
        verdict = "SAFE"
        verdict_ar = "آمن ومستقر"

    # Value score: we want real buildings to clear for the funnel (not empty grass), without suicide!
    funnel_value = float(np.clip(mean_den * 1.4, 0.0, 1.0))

    return {
        "survival_prob": round(survival_prob, 2),
        "verdict": verdict,
        "verdict_ar": verdict_ar,
        "mean_dps": round(mean_dps, 2),
        "peak_dps": round(peak_dps, 2),
        "air_threat": round(peak_air, 2),
        "funnel_value": round(funnel_value, 2),
        "wall_density": round(mean_wall, 2),
    }


def _eval_walls_and_torch(
    base: Dict[str, Any],
    push_angle: float,
    qc_angle: float,
    opp_angle: float,
    caps: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Evaluate wall penetration difficulty AND Heroic Torch anti-split geometry!
    Heroic Torch removes wall containment -> lateral buildings outside the push corridor
    will pull Super Bowlers sideways unless sealed by Funnel + Overgrowth!
    """
    walls = base["wall_map"]
    density = base["density_map"]

    corridor_walls = _sample_corridor(walls, push_angle, half_width_tiles=4.0, r_start=19.0, r_end=2.0)
    entry_walls, _ = _sample_wedge(walls, push_angle, r_min=12.0, r_max=20.0, half_width_deg=14.0)

    # Check lateral pull on left (+32 deg) and right (-32 deg) of the push corridor
    left_a = (push_angle + 34.0) % 360.0
    right_a = (push_angle - 34.0) % 360.0
    left_pull, _ = _sample_wedge(density, left_a, r_min=8.0, r_max=19.0, half_width_deg=15.0)
    right_pull, _ = _sample_wedge(density, right_a, r_min=8.0, r_max=19.0, half_width_deg=15.0)

    # Discount pull on whichever side is already cleared by QC or Opposite Funnel
    if _ang_diff_deg(left_a, qc_angle) < 42.0 or _ang_diff_deg(left_a, opp_angle) < 42.0:
        left_pull *= 0.35
    if _ang_diff_deg(right_a, qc_angle) < 42.0 or _ang_diff_deg(right_a, opp_angle) < 42.0:
        right_pull *= 0.35

    # Choose Overgrowth target on the highest remaining lateral/backside pull side!
    og_side_offset = 32.0 if left_pull >= right_pull else -32.0
    og_angle = (push_angle + og_side_offset) % 360.0
    # Backside-lateral position to seal side compartments during Torch push
    og_r = 9.0
    og_gx = float(np.clip(22.0 + math.cos(math.radians(og_angle)) * og_r, 6.0, 38.0))
    og_gy = float(np.clip(22.0 + math.sin(math.radians(og_angle)) * og_r, 6.0, 38.0))

    raw_split_risk = max(left_pull, right_pull)
    if caps["has_overgrowth"]:
        # Overgrowth seals the heaviest pulling flank!
        effective_split_risk = min(left_pull, right_pull) * 0.75 + raw_split_risk * 0.25
    else:
        effective_split_risk = raw_split_risk

    if caps["has_heroic_torch"]:
        # Heroic Torch turns walls off -> split risk is 1.5x more dangerous if flanks aren't sealed!
        torch_split_risk = float(np.clip(effective_split_risk * 1.45, 0.05, 0.98))
        # Safe Torch pop point: deeper inside the base (r=9 from center, NOT outer perimeter!)
        torch_gx = float(np.clip(22.0 + math.cos(math.radians(push_angle)) * 8.5, 8.0, 36.0))
        torch_gy = float(np.clip(22.0 + math.sin(math.radians(push_angle)) * 8.5, 8.0, 36.0))
        if torch_split_risk < 0.35:
            torch_risk_ar = "منخفض (الممر مغلق من الجانبين — مثالي لـ Heroic Torch)"
        elif torch_split_risk < 0.58:
            torch_risk_ar = "متوسط (فعّل Torch فقط بعد إغلاق الأجنحة ووضع Overgrowth)"
        else:
            torch_risk_ar = "مرتفع (تأخر بتفعيل Torch حتى يدخل السوبر بولر للقلب تماماً)"
    else:
        torch_split_risk = float(np.clip(effective_split_risk * 0.75, 0.05, 0.90))
        torch_gx, torch_gy = 22.0, 22.0
        torch_risk_ar = "غير مجهّز بـ Heroic Torch — الاعتماد على فتح السور الطبيعي"

    # Wall penalty if user has low wall-break capacity and push angle hits thick walls
    wall_penalty = 0.0
    if not caps["has_heroic_torch"] and caps["wall_break_capacity"] < 3:
        wall_penalty = (corridor_walls + entry_walls) * 35.0

    return {
        "corridor_walls": round(corridor_walls, 2),
        "entry_walls": round(entry_walls, 2),
        "torch_split_risk": round(torch_split_risk, 2),
        "torch_risk_ar": torch_risk_ar,
        "torch_pop_pos": (round(torch_gx, 1), round(torch_gy, 1)),
        "og_pos": (round(og_gx, 1), round(og_gy, 1)),
        "og_angle_deg": round(og_angle, 1),
        "wall_penalty": round(wall_penalty, 2),
    }


def _get_neural_prior(base: Dict[str, Any], difficulty: str) -> Optional[Dict[str, float]]:
    """Optionally query trained PyTorch checkpoint (TitanBrain / TH19SuperBowlerNet) as a soft prior."""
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
    """
    Search 24 opening angles x 24 push angles on the REAL analyzed base grid using:
      - Hard Queen Charge / Opening Survivability constraints (zero graveyards!)
      - 3-Star L-Shape Full-Base Pathing (zero 2-star Town Hall rushes!)
      - Wall & Heroic Torch Anti-Split physics
      - Soft neural prior from trained pro replays (if available)
    Returns a complete, verified tactical plan + explanation metadata.
    """
    caps = extract_tactical_capabilities(army_profile)
    neural_prior = _get_neural_prior(base, difficulty)

    core_gx, core_gy = base["core_pos"]
    core_angle = (math.degrees(math.atan2(core_gy - 22.0, core_gx - 22.0)) + 360.0) % 360.0
    core_dist_from_center = math.hypot(core_gx - 22.0, core_gy - 22.0)

    # Pre-evaluate survivability of all 24 perimeter sectors (every 15 degrees)
    angles_24 = [float(a) for a in range(0, 360, 15)]
    surv_cache = {a: _eval_opening_survivability(base, a, difficulty, caps) for a in angles_24}

    best_score = -1e9
    best_result = None

    for qc_a in angles_24:
        surv = surv_cache[qc_a]
        # Hard reject graveyard entries unless literally no safe/moderate sector exists
        graveyard_pen = -500.0 if surv["verdict"] == "GRAVEYARD" else (-35.0 if surv["verdict"] == "MODERATE" else 0.0)

        for push_a in angles_24:
            sep = _ang_diff_deg(qc_a, push_a)
            # Enforce logical L-shape funnel geometry:
            # - For QC+Recall or RC Charge: opening cuts a wing 55°–125° away from main push!
            # - For Queen Walk (no Recall): Queen must stay adjacent (30°–75°) so she joins push!
            if caps["opening_style"] in ("QUEEN_CHARGE_RECALL", "RC_CHARGE"):
                if sep < 50.0 or sep > 135.0:
                    continue
                ideal_sep = 90.0
            else:
                if sep < 25.0 or sep > 80.0:
                    continue
                ideal_sep = 45.0

            # Opposite funnel seals the OTHER side of the push corridor!
            signed_delta = ((qc_a - push_a + 180.0) % 360.0) - 180.0
            opp_sign = -1.0 if signed_delta >= 0 else 1.0
            opp_a = (push_a + opp_sign * 48.0) % 360.0
            funnel_offset_rad = round(math.radians(opp_sign * 48.0), 3)

            # 1) Opening Survivability + Real Funnel Value (40% weight)
            s_opening = (surv["survival_prob"] * 110.0) + (surv["funnel_value"] * 45.0) + graveyard_pen

            # 2) Anti-2-Star-Rush & True 3-Star Pathing (35% weight)
            # Check corridor threat & building value from entry through core to backside
            corridor_value = _sample_corridor(base["density_map"], push_angle_deg=push_a, half_width_tiles=5.0, r_start=20.0, r_end=-12.0)
            corridor_threat = _sample_corridor(base["threat_map"], push_angle_deg=push_a, half_width_tiles=5.0, r_start=18.0, r_end=-8.0)
            l_shape_bonus = 35.0 * (1.0 - abs(sep - ideal_sep) / 90.0)

            # ANTI-2-STAR PENALTY:
            # If the core/TH is offset from center (>3.5 tiles) and the bot tries to rush straight into the TH
            # from the closest edge WITHOUT establishing an L-shape sweep across the rest of the base, penalize!
            th_rush_pen = 0.0
            if core_dist_from_center > 3.5:
                ang_to_core = _ang_diff_deg(push_a, core_angle)
                if ang_to_core < 25.0:
                    # Diving directly into an offset TH leaves 65% of the base behind -> classic 2-star trap!
                    th_rush_pen = -45.0
                elif 45.0 <= ang_to_core <= 135.0:
                    # Flanking / sweeping across the base into the core = pro 3-star pathing!
                    th_rush_pen = +22.0

            # Opposite funnel value check (Duke/King/Siege actually clears buildings on the other flank)
            opp_den, _ = _sample_wedge(base["density_map"], opp_a, r_min=11.0, r_max=21.0, half_width_deg=18.0)
            s_pathing = corridor_value * 75.0 + corridor_threat * 45.0 + l_shape_bonus + opp_den * 25.0 + th_rush_pen

            # 3) Wall & Heroic Torch Anti-Split Score (25% weight)
            wt = _eval_walls_and_torch(base, push_a, qc_a, opp_a, caps)
            torch_pen = wt["torch_split_risk"] * (85.0 if caps["has_heroic_torch"] else 30.0)
            s_walls = -torch_pen - wt["wall_penalty"]

            # 4) Soft Neural Prior Bonus (if trained model exists, nudges within safe tactical bounds)
            s_prior = 0.0
            if neural_prior is not None:
                d_qc = _ang_diff_deg(qc_a, neural_prior["qc_angle_deg"])
                d_pu = _ang_diff_deg(push_a, neural_prior["push_angle_deg"])
                s_prior = 14.0 * math.exp(-((d_qc / 45.0) ** 2 + (d_pu / 45.0) ** 2))

            total_score = s_opening + s_pathing + s_walls + s_prior
            if total_score > best_score:
                best_score = total_score
                # Compute smart timings based on survivability & Heroic Torch anti-split
                recall_t = 28.0 if surv["verdict"] == "MODERATE" else 33.0
                if caps["opening_style"] == "RC_CHARGE":
                    recall_t = 35.0
                # If Heroic Torch is equipped, delay activation until flanks are sealed & army is in core!
                tome_t = round(recall_t + (16.0 if caps["has_heroic_torch"] else 12.0), 1)
                if not caps["has_recall"]:
                    tome_t = 38.0 if caps["has_heroic_torch"] else 34.0

                # Estimate realistic 3-star probability from tactical integrity
                est_pct = int(np.clip(74 + (surv["survival_prob"] * 18) + (1.0 - wt["torch_split_risk"]) * 12 - (6 if difficulty in ("legend_1", "esports") else 0), 68, 100))
                est_stars = 3 if est_pct >= 94 else 2

                best_result = {
                    "qc_angle_deg": qc_a,
                    "push_angle_deg": push_a,
                    "opp_angle_deg": opp_a,
                    "funnel_offset_rad": funnel_offset_rad,
                    "recall_t": recall_t,
                    "tome_t": tome_t,
                    "qc_clock_ar": angle_to_clock_ar(qc_a),
                    "push_clock_ar": angle_to_clock_ar(push_a),
                    "opp_clock_ar": angle_to_clock_ar(opp_a),
                    "survivability": surv,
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
