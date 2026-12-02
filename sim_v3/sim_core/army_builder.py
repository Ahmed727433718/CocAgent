"""
Modular TH19 Army Builder & Validator — v3.0.
Supports ANY TH19 army composition (not limited to Super Bowler), validated against TH19 352+60 capacities.
"""
from typing import Dict, List, Any
from sim_core.th19_specs import TH19_CAPACITIES, UNIT_SPECS


def build_army(
    troops: Dict[str, int],
    spells: Dict[str, int],
    heroes: List[str],
    siege: str = "Flame Flinger",
    name: str = "Custom_TH19_Army",
    strict: bool = True,
) -> Dict[str, Any]:
    total_hs = sum(UNIT_SPECS[t]["hs"] * cnt for t, cnt in troops.items() if t in UNIT_SPECS)
    spell_cost = {
        "Rage": 2, "Jump": 2, "Freeze": 1, "Invisibility": 1, "Poison": 1,
        "Overgrowth": 2, "Heroic": 2, "Earthquake": 1, "Healing": 2, "Recall": 2, "Totem": 1
    }
    total_sp = sum(spell_cost.get(s, 1) * cnt for s, cnt in spells.items())

    max_troops = TH19_CAPACITIES["army_housing_space"] + TH19_CAPACITIES["clan_castle_troops"]  # 352 + 60 = 412
    max_spells = TH19_CAPACITIES["total_spell_space"]  # 14

    if strict:
        assert total_hs <= max_troops, f"Army housing space {total_hs} exceeds TH19 max ({max_troops})"
        assert total_sp <= max_spells, f"Spell space {total_sp} exceeds TH19 max ({max_spells})"
        assert len(heroes) <= TH19_CAPACITIES["attacking_heroes"], f"Max 4 attacking heroes, got {len(heroes)}"

    return {
        "name": name,
        "total_housing_space": total_hs,
        "total_spell_space": total_sp,
        "troops": troops,
        "spells": spells,
        "heroes": heroes,
        "siege": siege,
    }


PRESET_ARMIES = {
    "super_bowler_smash": build_army(
        name="TH19 Super Bowler Smash (Core)",
        troops={
            "Super Bowler": 5,        # 150 hs
            "Healer": 5,              # 70 hs
            "Super Wall Breaker": 3,  # 24 hs
            "Yeti": 3,                # 54 hs
            "Ice Golem": 2,           # 30 hs
            "Apprentice Warden": 1,   # 20 hs
            "Balloon": 4,             # 20 hs
            "Baby Dragon": 2,         # 20 hs
            "Wizard": 6,              # 24 hs
        },  # 412 hs
        spells={"Rage": 3, "Jump": 1, "Overgrowth": 1, "Freeze": 3, "Poison": 1},  # 14
        heroes=["Grand Warden", "Archer Queen", "Barbarian King", "Royal Champion"],
        siege="Flame Flinger",
    ),
    "root_rider_smash": build_army(
        name="TH19 Root Rider Smash (Alternative Proof)",
        troops={
            "Root Rider": 8,          # 160 hs
            "Healer": 5,              # 70 hs
            "Yeti": 4,                # 72 hs
            "Apprentice Warden": 2,   # 40 hs
            "Ice Golem": 2,           # 30 hs
            "Wizard": 10,             # 40 hs
        },
        spells={"Rage": 3, "Overgrowth": 2, "Freeze": 3, "Poison": 1},
        heroes=["Grand Warden", "Archer Queen", "Barbarian King", "Royal Champion"],
        siege="Siege Barracks",
    ),
    "super_bowler_qc_recall": build_army(
        name="TH19 Super Bowler + QC + Recall (Meta)",
        troops={
            "Super Bowler": 5,        # 150 hs
            "Healer": 5,              # 70 hs
            "Ruin Witch": 2,          # 52 hs
            "Ice Golem": 3,           # 45 hs
            "Super Wall Breaker": 3,  # 24 hs
            "Yeti": 2,                # 36 hs
            "Balloon": 3,             # 15 hs
            "Baby Dragon": 2,         # 20 hs
        },  # 412 hs
        spells={"Rage": 2, "Overgrowth": 1, "Recall": 1, "Invisibility": 2, "Freeze": 2, "Totem": 1, "Poison": 1},  # 14
        heroes=["Archer Queen", "Grand Warden", "Barbarian King", "Dragon Duke"],
        siege="Sky Wagon",
    ),
}
