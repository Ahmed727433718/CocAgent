"""
TH19 Custom Army, Spells, Siege, Clan Castle, Heroes, Equipment & Pets Profile Manager.
Persists per-user loadouts in JSON and computes tactical capability flags used by TacticalBrain.
"""
import os
import json
from copy import deepcopy
from typing import Dict, Any, List, Optional

DATA_PATH = os.environ.get("ARMY_PROFILES_PATH", "data/user_armies.json")

DEFAULT_ARMY_PROFILE: Dict[str, Any] = {
    "name": "TH19 Super Bowler + QC + Recall (Meta)",
    "troops": {
        "Super Bowler": 5,
        "Healer": 5,
        "Ruin Witch": 2,
        "Ice Golem": 3,
        "Super Wall Breaker": 3,
        "Yeti": 2,
        "Balloon": 3,
        "Baby Dragon": 2,
    },
    "spells": {
        "Rage": 2,
        "Overgrowth": 1,
        "Recall": 1,
        "Invisibility": 2,
        "Freeze": 2,
        "Totem": 1,
        "Poison": 1,
    },
    "siege": "Sky Wagon",
    "cc": {
        "troops": {"Yeti": 2, "Valkyrie": 1, "Barbarian": 4},
        "spells": {"Rage": 1, "Freeze": 1},
    },
    "heroes": {
        "Archer Queen": {
            "active": True,
            "equipment": ["Action Figure", "Monolith Arrow"],
            "pet": "Angry Jelly",
        },
        "Grand Warden": {
            "active": True,
            "equipment": ["Eternal Tome", "Heroic Torch"],
            "pet": "Sneezy",
        },
        "Barbarian King": {
            "active": True,
            "equipment": ["Spiky Ball", "Snake Bracelet"],
            "pet": "Phoenix",
        },
        "Dragon Duke": {
            "active": True,
            "equipment": ["Flame Blower", "Rocket Backpack"],
            "pet": "Frosty",
        },
        "Royal Champion": {
            "active": False,
            "equipment": ["Electro Boots", "Rocket Spear"],
            "pet": "Spirit Fox",
        },
        "Minion Prince": {
            "active": False,
            "equipment": ["Dark Orb", "Henchmen Puppet"],
            "pet": "Phoenix",
        },
    },
}

PRESET_PROFILES: Dict[str, Dict[str, Any]] = {
    "sb_qc_recall_torch": deepcopy(DEFAULT_ARMY_PROFILE),
    "sb_rc_charge_torch": {
        **deepcopy(DEFAULT_ARMY_PROFILE),
        "name": "TH19 Super Bowler + RC Charge + Heroic Torch",
        "spells": {
            "Invisibility": 5,
            "Rage": 2,
            "Overgrowth": 1,
            "Freeze": 2,
            "Totem": 1,
            "Poison": 1,
        },
        "siege": "Troop Launcher",
        "heroes": {
            "Archer Queen": {"active": True, "equipment": ["Magic Mirror", "Action Figure"], "pet": "Unicorn"},
            "Grand Warden": {"active": True, "equipment": ["Eternal Tome", "Heroic Torch"], "pet": "Sneezy"},
            "Barbarian King": {"active": True, "equipment": ["Spiky Ball", "Blizzard Axe"], "pet": "Phoenix"},
            "Royal Champion": {"active": True, "equipment": ["Electro Boots", "Rocket Spear"], "pet": "Spirit Fox"},
            "Dragon Duke": {"active": False, "equipment": ["Flame Blower", "Rocket Backpack"], "pet": "Frosty"},
            "Minion Prince": {"active": False, "equipment": ["Dark Orb", "Henchmen Puppet"], "pet": "Phoenix"},
        },
    },
    "sb_classic_rage_gem": {
        **deepcopy(DEFAULT_ARMY_PROFILE),
        "name": "TH19 Super Bowler Smash (No Torch / Rage Gem + Jump)",
        "spells": {
            "Rage": 3,
            "Jump": 1,
            "Overgrowth": 1,
            "Recall": 1,
            "Freeze": 2,
            "Poison": 1,
        },
        "siege": "Flame Flinger",
        "heroes": {
            "Archer Queen": {"active": True, "equipment": ["Frozen Arrow", "Magic Mirror"], "pet": "Unicorn"},
            "Grand Warden": {"active": True, "equipment": ["Eternal Tome", "Rage Gem"], "pet": "Diggy"},
            "Barbarian King": {"active": True, "equipment": ["Spiky Ball", "Earthquake Boots"], "pet": "Phoenix"},
            "Dragon Duke": {"active": True, "equipment": ["Flame Blower", "Rocket Backpack"], "pet": "Frosty"},
            "Royal Champion": {"active": False, "equipment": ["Electro Boots", "Seeking Shield"], "pet": "Spirit Fox"},
            "Minion Prince": {"active": False, "equipment": ["Dark Orb", "Henchmen Puppet"], "pet": "Phoenix"},
        },
    },
}


def _load_all() -> Dict[str, Any]:
    if not os.path.exists(DATA_PATH):
        return {}
    try:
        with open(DATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_all(data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(DATA_PATH) or ".", exist_ok=True)
    with open(DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_user_army(chat_id: int) -> Dict[str, Any]:
    data = _load_all()
    key = str(chat_id)
    if key in data:
        return data[key]
    return deepcopy(DEFAULT_ARMY_PROFILE)


def save_user_army(chat_id: int, profile: Dict[str, Any]) -> Dict[str, Any]:
    data = _load_all()
    data[str(chat_id)] = profile
    _save_all(data)
    return profile


def set_user_preset(chat_id: int, preset_key: str) -> Dict[str, Any]:
    prof = deepcopy(PRESET_PROFILES.get(preset_key, DEFAULT_ARMY_PROFILE))
    return save_user_army(chat_id, prof)


def _parse_kv_pairs(text: str) -> Dict[str, int]:
    """Parse '5 Super Bowler, 5 Healer' or 'Super Bowler:5, Healer:5'."""
    out: Dict[str, int] = {}
    for raw in text.replace("،", ",").split(","):
        item = raw.strip()
        if not item:
            continue
        if ":" in item:
            k, v = item.rsplit(":", 1)
            try:
                out[k.strip()] = max(1, int(v.strip()))
            except ValueError:
                out[k.strip()] = 1
        else:
            parts = item.split()
            if parts and parts[0].isdigit():
                out[" ".join(parts[1:]).strip()] = int(parts[0])
            elif parts and parts[-1].isdigit():
                out[" ".join(parts[:-1]).strip()] = int(parts[-1])
            else:
                out[item] = 1
    return out


def apply_text_army_update(chat_id: int, raw_text: str) -> Dict[str, Any]:
    """
    Parse structured multi-line Arabic or English army definition from Telegram text.
    Supported prefixes (Arabic or English):
      الجيش / troops: 5 Super Bowler, 5 Healer, ...
      التعويذات / spells: 2 Rage, 1 Overgrowth, 1 Recall, ...
      الحصار / siege: Sky Wagon
      الدعم / cc: 2 Yeti, 1 Rage
      الملوك / heroes:
        Queen: Action Figure + Monolith Arrow | Angry Jelly
        Warden: Eternal Tome + Heroic Torch | Sneezy
        King: Spiky Ball + Snake Bracelet | Phoenix
        Duke: Flame Blower + Rocket Backpack | Frosty
    """
    prof = get_user_army(chat_id)
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    hero_aliases = {
        "queen": "Archer Queen", "aq": "Archer Queen", "الملكة": "Archer Queen",
        "warden": "Grand Warden", "gw": "Grand Warden", "الآمر": "Grand Warden", "الامر": "Grand Warden",
        "king": "Barbarian King", "bk": "Barbarian King", "الملك": "Barbarian King",
        "duke": "Dragon Duke", "dd": "Dragon Duke", "الدوق": "Dragon Duke",
        "rc": "Royal Champion", "champion": "Royal Champion", "البطلة": "Royal Champion",
        "prince": "Minion Prince", "mp": "Minion Prince", "الأمير": "Minion Prince", "الامير": "Minion Prince",
    }

    parsed_any_hero = False
    for line in lines:
        if ":" not in line:
            continue
        head, val = line.split(":", 1)
        h_low = head.strip().lower()
        val = val.strip()
        if not val:
            continue

        if h_low in ("troops", "army", "الجيش", "القوات"):
            prof["troops"] = _parse_kv_pairs(val)
            prof["name"] = "Custom TH19 Army"
        elif h_low in ("spells", "التعويذات", "السحر"):
            prof["spells"] = _parse_kv_pairs(val)
        elif h_low in ("siege", "آلة الحصار", "الة الحصار", "الحصار"):
            prof["siege"] = val
        elif h_low in ("cc", "clan castle", "الدعم", "دعم القبيلة"):
            prof["cc"] = {"troops": _parse_kv_pairs(val), "spells": prof.get("cc", {}).get("spells", {})}
        elif h_low in ("cc spells", "تعويذات الدعم"):
            prof.setdefault("cc", {"troops": {}, "spells": {}})["spells"] = _parse_kv_pairs(val)
        elif h_low in hero_aliases:
            if not parsed_any_hero:
                # Reset active flags only when user explicitly lists heroes
                for hk in prof["heroes"]:
                    prof["heroes"][hk]["active"] = False
                parsed_any_hero = True
            h_name = hero_aliases[h_low]
            if "|" in val:
                eq_part, pet_part = val.split("|", 1)
                pet = pet_part.strip()
            else:
                eq_part, pet = val, prof["heroes"][h_name].get("pet", "Phoenix")
            eqs = [e.strip() for e in eq_part.replace("+", ",").replace("،", ",").split(",") if e.strip()]
            prof["heroes"][h_name] = {
                "active": True,
                "equipment": eqs[:2] if eqs else prof["heroes"][h_name].get("equipment", []),
                "pet": pet,
            }

    return save_user_army(chat_id, prof)


def extract_tactical_capabilities(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Derive tactical flags directly from the user's exact army, spells, heroes, equipment, and pets."""
    troops = {k.lower(): v for k, v in profile.get("troops", {}).items()}
    spells = {k.lower(): v for k, v in profile.get("spells", {}).items()}
    cc_spells = {k.lower(): v for k, v in profile.get("cc", {}).get("spells", {}).items()}
    all_spells = dict(spells)
    for k, v in cc_spells.items():
        all_spells[k] = all_spells.get(k, 0) + v

    heroes = profile.get("heroes", {})
    active_heroes = {h: cfg for h, cfg in heroes.items() if cfg.get("active", False)}
    all_equip_lower = set()
    for cfg in active_heroes.values():
        for eq in cfg.get("equipment", []):
            all_equip_lower.add(eq.lower())

    aq_cfg = active_heroes.get("Archer Queen", {})
    gw_cfg = active_heroes.get("Grand Warden", {})
    rc_cfg = active_heroes.get("Royal Champion", {})
    bk_cfg = active_heroes.get("Barbarian King", {})
    dd_cfg = active_heroes.get("Dragon Duke", {})

    healers = sum(v for k, v in troops.items() if "healer" in k)
    swb = sum(v for k, v in troops.items() if "wall breaker" in k)
    root_riders = sum(v for k, v in troops.items() if "root rider" in k)
    super_bowlers = sum(v for k, v in troops.items() if "bowler" in k)

    has_heroic_torch = any("torch" in e for e in [x.lower() for x in gw_cfg.get("equipment", [])])
    has_eternal_tome = any("eternal" in e or "tome" in e for e in [x.lower() for x in gw_cfg.get("equipment", [])])
    has_fireball = any("fireball" in e for e in [x.lower() for x in gw_cfg.get("equipment", [])])
    has_eq_boots = any("earthquake" in e for e in [x.lower() for x in bk_cfg.get("equipment", [])])
    has_electro_boots = any("electro" in e for e in [x.lower() for x in rc_cfg.get("equipment", [])])

    has_recall = any("recall" in k for k in all_spells)
    has_overgrowth = any("overgrowth" in k for k in all_spells)
    has_totem = any("totem" in k for k in all_spells)
    has_jump = any("jump" in k for k in all_spells)
    invis_count = sum(v for k, v in all_spells.items() if "invis" in k)
    freeze_count = sum(v for k, v in all_spells.items() if "freeze" in k)
    rage_count = sum(v for k, v in all_spells.items() if "rage" in k)

    aq_pet = aq_cfg.get("pet", "").lower()
    aq_targets_defenses_first = "jelly" in aq_pet
    aq_has_self_sustain = any(
        kw in " ".join(aq_cfg.get("equipment", [])).lower()
        for kw in ("healer", "frozen", "mirror", "invis", "action")
    ) or ("unicorn" in aq_pet)

    # Opening mode inferred strictly from actual army
    if bool(rc_cfg) and has_electro_boots and invis_count >= 4:
        opening_style = "RC_CHARGE"
    elif bool(aq_cfg) and healers >= 4:
        opening_style = "QUEEN_CHARGE_RECALL" if has_recall else "QUEEN_WALK"
    else:
        opening_style = "HERO_FUNNEL"

    siege = profile.get("siege", "Sky Wagon")
    siege_opens_walls = siege.lower() in ("log launcher", "wall wrecker", "battle drill")
    wall_break_capacity = (
        (3 if root_riders >= 4 else 0)
        + (2 if has_heroic_torch else 0)
        + (2 if siege_opens_walls else 0)
        + (2 if has_jump or has_eq_boots else 0)
        + min(2, swb)
    )

    return {
        "opening_style": opening_style,
        "healers": healers,
        "super_bowlers": super_bowlers,
        "swb_count": swb,
        "root_riders": root_riders,
        "has_heroic_torch": has_heroic_torch,
        "has_eternal_tome": has_eternal_tome,
        "has_fireball": has_fireball,
        "has_recall": has_recall,
        "has_overgrowth": has_overgrowth,
        "has_totem": has_totem,
        "has_jump": has_jump,
        "invis_count": invis_count,
        "freeze_count": freeze_count,
        "rage_count": rage_count,
        "aq_targets_defenses_first": aq_targets_defenses_first,
        "aq_has_self_sustain": aq_has_self_sustain,
        "siege": siege,
        "siege_opens_walls": siege_opens_walls,
        "wall_break_capacity": wall_break_capacity,
        "active_heroes": active_heroes,
        "has_duke": bool(dd_cfg),
        "has_king": bool(bk_cfg),
        "has_rc": bool(rc_cfg),
        "has_queen": bool(aq_cfg),
        "has_warden": bool(gw_cfg),
    }


def format_army_summary_ar(profile: Dict[str, Any]) -> str:
    troops_str = ", ".join(f"{v}× {k}" for k, v in profile.get("troops", {}).items())
    spells_str = ", ".join(f"{v}× {k}" for k, v in profile.get("spells", {}).items())
    cc_t = ", ".join(f"{v}× {k}" for k, v in profile.get("cc", {}).get("troops", {}).items())
    cc_s = ", ".join(f"{v}× {k}" for k, v in profile.get("cc", {}).get("spells", {}).items())
    hero_lines = []
    for h, cfg in profile.get("heroes", {}).items():
        if cfg.get("active"):
            eqs = " + ".join(cfg.get("equipment", []))
            hero_lines.append(f"  • *{h}*: `{eqs}` | 🐾 `{cfg.get('pet', '-')}`")
    heroes_block = "\n".join(hero_lines) if hero_lines else "  • (لا يوجد ملوك مفعّلين)"
    return (
        f"⚔️ *جيشك المعتمد حالياً:* {profile.get('name', 'Custom')}\n\n"
        f"🪖 *القوات:* {troops_str}\n"
        f"🧪 *التعويذات:* {spells_str}\n"
        f"🚜 *آلة الحصار:* `{profile.get('siege', 'Sky Wagon')}`\n"
        f"🏰 *الدعم (CC):* {cc_t or '-'} | سحر: {cc_s or '-'}\n"
        f"👑 *الملوك والمعدات والحيوانات:*\n{heroes_block}"
    )
