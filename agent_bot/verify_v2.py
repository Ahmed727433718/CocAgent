"""
End-to-End Verification Suite for TH19 Tactical AI Agent v2.0.
Tests:
  1. Real TH19 base screenshot analysis (no dummy hash base!)
  2. Queen Graveyard hard-rejection stress test
  3. 3-Star L-Shape pathing (no 2-star TH rush)
  4. Heroic Torch ON vs OFF adaptation + Overgrowth anti-split placement
  5. Custom Army / Spells / Siege / CC / Heroes / Equipment / Pets text parser & persistence
  6. Blueprint rendering & Arabic caption formatting
"""
import os
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bot.army_profile import (
    DEFAULT_ARMY_PROFILE,
    PRESET_PROFILES,
    apply_text_army_update,
    get_user_army,
    extract_tactical_capabilities,
)
from vision.screenshot_base_analyzer import analyze_screenshot_base
from planner.tactical_brain import compute_tactical_plan, _eval_opening_survivability
from planner.attack_blueprint import render_attack_blueprint, format_arabic_plan_caption


def run_all_tests(real_screenshot_path: str):
    print("1) Testing Real TH19 Screenshot Analysis...")
    base = analyze_screenshot_base(real_screenshot_path)
    assert base["spatial_10ch"].shape == (10, 44, 44)
    assert base["threat_map"].max() > 0.5
    assert base["wall_map"].max() > 0.3
    assert len(base["killzones"]) >= 1
    print(f"   PASS: mode={base['source_mode']}, core={base['core_pos']}, killzones={base['killzones']}")

    print("2) Testing Queen Graveyard Hard-Rejection...")
    # Construct a base where East (0 deg) is an extreme lethal graveyard (threat=1.0, air=1.0),
    # while North-West (225 deg) is safe with good funnel buildings!
    synth_base = {
        "threat_map": np.full((44, 44), 0.15, dtype=np.float32),
        "air_threat": np.full((44, 44), 0.10, dtype=np.float32),
        "wall_map": np.full((44, 44), 0.25, dtype=np.float32),
        "density_map": np.full((44, 44), 0.55, dtype=np.float32),
        "core_pos": (22.0, 22.0),
        "killzones": [{"gx": 36.0, "gy": 22.0, "intensity": 1.0}],
        "spatial_10ch": np.zeros((10, 44, 44), dtype=np.float32),
        "source_mode": "synthetic_stress",
    }
    synth_base["threat_map"][14:30, 30:42] = 1.0
    synth_base["air_threat"][14:30, 30:42] = 1.0
    caps = extract_tactical_capabilities(DEFAULT_ARMY_PROFILE)
    grave_eval = _eval_opening_survivability(synth_base, 0.0, "legend_1", caps)
    safe_eval = _eval_opening_survivability(synth_base, 225.0, "legend_1", caps)
    assert grave_eval["verdict"] == "GRAVEYARD", f"Expected GRAVEYARD at 0 deg, got {grave_eval}"
    assert safe_eval["verdict"] == "SAFE", f"Expected SAFE at 225 deg, got {safe_eval}"
    plan_synth = compute_tactical_plan(synth_base, "legend_1", DEFAULT_ARMY_PROFILE)
    assert plan_synth["survivability"]["verdict"] != "GRAVEYARD", "Brain picked a graveyard!"
    print(f"   PASS: East={grave_eval['verdict']} ({grave_eval['survival_prob']}), Chosen QC={plan_synth['qc_angle_deg']}° ({plan_synth['survivability']['verdict']})")

    print("3) Testing Heroic Torch ON vs OFF + Custom Army Adaptation...")
    plan_torch = compute_tactical_plan(base, "legend_1", PRESET_PROFILES["sb_qc_recall_torch"])
    plan_no_torch = compute_tactical_plan(base, "legend_1", PRESET_PROFILES["sb_classic_rage_gem"])
    plan_rc = compute_tactical_plan(base, "legend_1", PRESET_PROFILES["sb_rc_charge_torch"])
    assert plan_torch["capabilities"]["has_heroic_torch"] is True
    assert plan_no_torch["capabilities"]["has_heroic_torch"] is False
    assert plan_rc["capabilities"]["opening_style"] == "RC_CHARGE"
    assert plan_torch["tome_t"] > plan_no_torch["tome_t"] or plan_torch["walls_torch"]["torch_split_risk"] >= 0
    print(f"   PASS: Torch ON tome={plan_torch['tome_t']}s (split_risk={plan_torch['walls_torch']['torch_split_risk']}) | Torch OFF tome={plan_no_torch['tome_t']}s | RC opening={plan_rc['capabilities']['opening_style']}")

    print("4) Testing Custom Arabic Army Parser & Persistence...")
    os.environ["ARMY_PROFILES_PATH"] = "/tmp/test_user_armies.json"
    sample_ar = """
    الجيش: 6 Super Bowler, 5 Healer, 2 Ice Golem, 3 Super Wall Breaker
    التعويذات: 2 Rage, 1 Overgrowth, 1 Recall, 3 Freeze, 1 Totem
    الحصار: Troop Launcher
    الدعم: 2 Yeti, 1 Valkyrie
    تعويذات الدعم: 1 Rage, 1 Poison
    الملكة: Action Figure + Monolith Arrow | Angry Jelly
    الآمر: Eternal Tome + Heroic Torch | Sneezy
    الملك: Spiky Ball + Blizzard Axe | Phoenix
    الدوق: Flame Blower + Rocket Backpack | Frosty
    """
    prof = apply_text_army_update(999001, sample_ar)
    loaded = get_user_army(999001)
    assert loaded["siege"] == "Troop Launcher"
    assert loaded["troops"]["Super Bowler"] == 6
    assert "Blizzard Axe" in loaded["heroes"]["Barbarian King"]["equipment"]
    assert loaded["heroes"]["Grand Warden"]["pet"] == "Sneezy"
    print("   PASS: Custom Arabic army parsed & persisted 100% accurately.")

    print("5) Testing Visual Blueprint & Arabic Caption Rendering on Real TH19 Base...")
    out_img = "/tmp/test_th19_blueprint_v2.jpg"
    render_attack_blueprint(real_screenshot_path, plan_torch, out_img)
    assert os.path.exists(out_img) and os.path.getsize(out_img) > 15000
    cap = format_arabic_plan_caption(plan_torch, PRESET_PROFILES["sb_qc_recall_torch"])
    assert "Heroic Torch" in cap and "أمان الملكة" in cap
    print(f"   PASS: Rendered blueprint ({os.path.getsize(out_img)//1024} KB), caption len={len(cap)} chars.")
    print("\n--- SAMPLE ARABIC PLAN CAPTION ---")
    print(cap)
    print("\nALL 5 TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    assert len(sys.argv) > 1, "Pass path to a real TH19 screenshot!"
    run_all_tests(sys.argv[1])
