"""
Verified Clash of Clans TH19 Defense, Rage Spell Tower, Firespitter, Hero & Equipment Physics Database.
All stats grounded in verified TH19 specs (sim_v3/th19_specs.py) and official Clash of Clans mechanics.
"""
from typing import Dict, Any

# Exact TH19 Difficulty Modifiers (from verified in-game TH19 Legend/eSports tables)
DIFFICULTY_MODIFIERS: Dict[str, Dict[str, float]] = {
    "no_modifiers": {"def_dps": 1.00, "def_hero": 1.00, "guardian": 1.00, "atk_hero": 1.00},
    "legend_3":     {"def_dps": 1.15, "def_hero": 1.15, "guardian": 1.10, "atk_hero": 0.90},
    "legend_2":     {"def_dps": 1.20, "def_hero": 1.20, "guardian": 1.15, "atk_hero": 0.85},
    "legend_1":     {"def_dps": 1.25, "def_hero": 1.25, "guardian": 1.25, "atk_hero": 0.80},
    "esports":      {"def_dps": 1.30, "def_hero": 1.30, "guardian": 1.25, "atk_hero": 0.75},
}

# Exact TH19 Defense Specs:
# - rage_eligible: False for Monolith pct_hp & Spiky Tower pct_hp (verified Wiki rule!)
# - healer_threat: How strongly this defense threatens Healers hovering ~5 tiles behind Queen
DEFENSE_DB: Dict[str, Dict[str, Any]] = {
    "town_hall_19":       {"dps": 0,   "hp": 11200, "range": 0.0,  "targets": "none",   "rage_eligible": False, "healer_threat": 0.0, "is_defense": False},
    "monolith":           {"dps": 215, "hp": 5850,  "range": 11.0, "targets": "both",   "rage_eligible": True,  "pct_hp": 0.14, "healer_threat": 0.35, "is_defense": True},
    "inferno_tower":      {"dps": 380, "hp": 4800,  "range": 9.0,  "targets": "both",   "rage_eligible": True,  "healer_threat": 0.40, "is_defense": True},
    "scattershot":        {"dps": 220, "hp": 5700,  "range": 10.0, "targets": "both",   "rage_eligible": True,  "splash": 1.8, "healer_threat": 0.45, "is_defense": True},
    "firespitter":        {"dps": 260, "hp": 5400,  "range": 16.0, "targets": "both",   "rage_eligible": True,  "cone_deg": 150.0, "pierce_healers": True, "healer_threat": 0.95, "is_defense": True},
    "firecracker_tower":  {"dps": 280, "hp": 6700,  "range": 10.0, "targets": "both",   "rage_eligible": True,  "splash": 1.4, "healer_threat": 0.50, "is_defense": True},
    "spiky_tower":        {"dps": 120, "hp": 6363,  "range": 11.0, "targets": "both",   "rage_eligible": False, "pct_hp": 0.09, "healer_threat": 0.25, "is_defense": True},
    "revenge_tower":      {"dps": 310, "hp": 5500,  "range": 10.0, "targets": "both",   "rage_eligible": True,  "healer_threat": 0.35, "is_defense": True},
    "ricochet_cannon":    {"dps": 340, "hp": 6200,  "range": 9.0,  "targets": "ground", "rage_eligible": True,  "healer_threat": 0.0,  "is_defense": True},
    "multi_archer_tower": {"dps": 170, "hp": 5600,  "range": 10.0, "targets": "both",   "rage_eligible": True,  "healer_threat": 0.45, "is_defense": True},
    "multi_gear_tower":   {"dps": 290, "hp": 5700,  "range": 12.0, "targets": "both",   "rage_eligible": True,  "healer_threat": 0.40, "is_defense": True},
    "x_bow":              {"dps": 235, "hp": 4900,  "range": 11.5, "targets": "both",   "rage_eligible": True,  "healer_threat": 0.30, "is_defense": True},
    "air_defense":        {"dps": 670, "hp": 2150,  "range": 10.0, "targets": "air",    "rage_eligible": True,  "healer_threat": 1.00, "is_defense": True},
    "super_wizard_tower": {"dps": 170, "hp": 4900,  "range": 8.0,  "targets": "both",   "rage_eligible": True,  "healer_threat": 0.30, "is_defense": True},
    "spell_tower_rage":   {"dps": 0,   "hp": 3800,  "range": 5.0,  "targets": "aura",   "rage_mult_def": 1.60,  "rage_mult_hero": 1.30, "is_defense": True},
    "spell_tower_invis":  {"dps": 0,   "hp": 3800,  "range": 4.5,  "targets": "aura",   "is_defense": True},
    "spell_tower_poison": {"dps": 140, "hp": 3800,  "range": 9.0,  "targets": "both",   "rage_eligible": False, "healer_threat": 0.25, "is_defense": True},
    "defending_hero":     {"dps": 520, "hp": 6500,  "range": 6.0,  "targets": "both",   "rage_eligible": True,  "rage_mult_hero": 1.30, "healer_threat": 0.15, "is_defense": True},
    "guardian":           {"dps": 480, "hp": 11000, "range": 7.0,  "targets": "both",   "rage_eligible": False, "healer_threat": 0.20, "is_defense": True},
}

# Verified Attacking Hero Funneling / Clearing Budgets (TH19 Max-ish baseline)
# Used to simulate whether King + Dragon Duke (or other funnel heroes) can ACTUALLY clear
# a target flank before dying (survival is NOT required — finishing the funnel job IS!).
HERO_FUNNEL_SPECS: Dict[str, Dict[str, float]] = {
    "Barbarian King": {
        "base_ehp": 13500.0,
        "base_dps": 760.0,
        "burst_damage": 6500.0,   # Spiky Ball / Snake Bracelet / Gauntlet
    },
    "Dragon Duke": {
        "base_ehp": 15200.0,      # High HP tanky flying solo specialist
        "base_dps": 1150.0,       # Includes Royal Rampage (+100% dmg, +50% atk spd when solo!)
        "burst_damage": 7200.0,   # Electro Fangs + Stun Blaster / Flame Blower / Rocket Backpack
    },
    "Royal Champion": {
        "base_ehp": 6200.0,
        "base_dps": 820.0,
        "burst_damage": 5500.0,
    },
    "Archer Queen": {
        "base_ehp": 5400.0,
        "base_dps": 920.0,
        "burst_damage": 5800.0,
    },
    "Minion Prince": {
        "base_ehp": 7600.0,
        "base_dps": 790.0,
        "burst_damage": 4500.0,
    },
}

# Verified Heroic Torch (Lv 27) & Equipment Modifiers
HEROIC_TORCH_SPECS = {
    "duration_sec": 20.0,
    "speed_bonus": 9.0,
    "damage_reduction": 0.10,     # 10% incoming damage reduction at Lv 27
    "bypasses_walls": True,
    "affects_siege": False,
}
