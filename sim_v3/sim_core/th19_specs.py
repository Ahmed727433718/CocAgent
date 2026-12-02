"""
TH19 Exact Dimensions, Capacities, Building Footprints, Physics Specs, Defending Heroes/CC, and Difficulty Modifiers.
All dimensions strictly match Clash of Clans Home Village Town Hall 19 (44x44 playfield + 2-tile border).
v3.0 — True-CoC Physics & AI Edition.
"""
from typing import Dict, Any, List

PLAYFIELD_SIZE = 44       # 44x44 buildable village grid (0..43)
BORDER_TILES = 2          # 2-tile deployable outer border on all sides
TOTAL_MAP_SIZE = 48       # 48x48 total map (-2..45)
COC_TICK_SEC = 0.064      # Native CoC simulation tick (64ms)

TH19_CAPACITIES = {
    "town_hall": 19,
    "army_camp_count": 4,
    "army_camp_each": 88,
    "army_housing_space": 352,      # 4 x 88
    "clan_castle_troops": 60,       # CC Lv 15
    "clan_castle_spells": 3,
    "clan_castle_siege": 1,
    "spell_factory_space": 11,      # 10 Elixir + 1 Dark
    "total_spell_space": 14,        # 11 + 3 CC
    "attacking_heroes": 4,
    "max_walls": 350,
}

DIFFICULTY_MODIFIERS: Dict[str, Dict[str, Any]] = {
    "no_modifiers": {"name": "No Modifiers", "defense_dps_mult": 1.00, "defending_hero_mult": 1.00, "defending_guardian_mult": 1.00, "attacking_hero_mult": 1.00, "common_eq_delta": 0, "epic_eq_delta": 0},
    "legend_3":     {"name": "Legend III",   "defense_dps_mult": 1.15, "defending_hero_mult": 1.15, "defending_guardian_mult": 1.10, "attacking_hero_mult": 0.90, "common_eq_delta": 0, "epic_eq_delta": 0},
    "legend_2":     {"name": "Legend II",    "defense_dps_mult": 1.20, "defending_hero_mult": 1.20, "defending_guardian_mult": 1.15, "attacking_hero_mult": 0.85, "common_eq_delta": 0, "epic_eq_delta": 0},
    "legend_1":     {"name": "Legend I",     "defense_dps_mult": 1.25, "defending_hero_mult": 1.25, "defending_guardian_mult": 1.25, "attacking_hero_mult": 0.80, "common_eq_delta": 0, "epic_eq_delta": 0},
    "esports":      {"name": "eSports",      "defense_dps_mult": 1.30, "defending_hero_mult": 1.30, "defending_guardian_mult": 1.25, "attacking_hero_mult": 0.75, "common_eq_delta": -3, "epic_eq_delta": -6},
}

# Exact TH19 Building & Defense Specs (with real CoC attack intervals, splash, cones, blind spots, and special mechanics)
BUILDING_SPECS: Dict[str, Dict[str, Any]] = {
    "Town Hall 19":        {"size": (4, 4), "count": 1, "hp": 11200, "dps": 0,   "atk_spd": 1.0, "range": 0,    "targets": "none",   "is_defense": False, "h3d": 2.6, "color": "#1E3A8A"},
    "Clan Castle":         {"size": (3, 3), "count": 1, "hp": 5800,  "dps": 0,   "atk_spd": 1.0, "range": 12.0, "targets": "none",   "is_defense": False, "h3d": 1.9, "color": "#475569", "special": "cc_lure"},
    "Firecracker Tower":   {"size": (3, 3), "count": 2, "hp": 6700,  "dps": 280, "atk_spd": 1.6, "range": 10.0, "targets": "both",   "is_defense": True,  "h3d": 2.3, "color": "#DC2626", "special": "cone_90", "cone_deg": 90, "splash": 1.4},
    "Spiky Tower":         {"size": (3, 3), "count": 2, "hp": 6363,  "dps": 0,   "atk_spd": 1.0, "range": 11.0, "targets": "both",   "is_defense": True,  "h3d": 2.2, "color": "#7C3AED", "special": "spiky_retaliate_9pct"},
    "Monolith":            {"size": (3, 3), "count": 1, "hp": 5850,  "dps": 215, "atk_spd": 1.2, "range": 11.0, "targets": "both",   "is_defense": True,  "h3d": 2.5, "color": "#581C87", "special": "pct_max_hp_14", "proj_spd": 18.0},
    "Multi-Archer Tower":  {"size": (3, 3), "count": 3, "hp": 5600,  "dps": 170, "atk_spd": 0.5, "range": 10.0, "targets": "both",   "is_defense": True,  "h3d": 2.0, "color": "#0284C7", "special": "multi_3", "proj_spd": 24.0},
    "Ricochet Cannon":     {"size": (3, 3), "count": 3, "hp": 6200,  "dps": 340, "atk_spd": 0.8, "range": 9.0,  "targets": "ground", "is_defense": True,  "h3d": 1.6, "color": "#334155", "special": "ricochet_2", "ricochet_range": 3.5, "proj_spd": 20.0},
    "Multi-Gear Tower":    {"size": (3, 3), "count": 1, "hp": 5700,  "dps": 290, "atk_spd": 0.6, "range": 12.0, "targets": "both",   "is_defense": True,  "h3d": 2.1, "color": "#0F766E", "proj_spd": 22.0},
    "Firespitter":         {"size": (3, 3), "count": 2, "hp": 5400,  "dps": 260, "atk_spd": 0.7, "range": 14.0, "targets": "both",   "is_defense": True,  "h3d": 1.9, "color": "#EA580C", "special": "cone_fire", "cone_deg": 55, "splash": 1.1},
    "Super Wizard Tower":  {"size": (3, 3), "count": 2, "hp": 4900,  "dps": 170, "atk_spd": 1.3, "range": 8.0,  "targets": "both",   "is_defense": True,  "h3d": 2.0, "color": "#2563EB", "special": "chain_splash", "chain_max": 10, "chain_range": 3.5},
    "Revenge Tower":       {"size": (3, 3), "count": 1, "hp": 5300,  "dps": 240, "atk_spd": 0.8, "range": 10.0, "targets": "both",   "is_defense": True,  "h3d": 2.1, "color": "#991B1B", "special": "revenge_scale", "proj_spd": 20.0},
    "Inferno Tower":       {"size": (2, 2), "count": 3, "hp": 4600,  "dps": 145, "atk_spd": 0.25,"range": 9.0,  "targets": "both",   "is_defense": True,  "h3d": 2.2, "color": "#B91C1C", "special": "multi_5"},
    "X-Bow":               {"size": (3, 3), "count": 4, "hp": 4900,  "dps": 235, "atk_spd": 0.25,"range": 11.5, "targets": "both",   "is_defense": True,  "h3d": 1.5, "color": "#4F46E5", "proj_spd": 28.0},
    "Air Defense":         {"size": (3, 3), "count": 5, "hp": 2150,  "dps": 670, "atk_spd": 1.0, "range": 10.0, "targets": "air",    "is_defense": True,  "h3d": 1.7, "color": "#E11D48", "proj_spd": 16.0},
    "Spell Tower":         {"size": (2, 2), "count": 2, "hp": 3600,  "dps": 0,   "atk_spd": 50.0,"range": 9.0,  "targets": "both",   "is_defense": True,  "h3d": 1.8, "color": "#D97706", "special": "rage_tower"},
    "Hidden Tesla":        {"size": (2, 2), "count": 5, "hp": 1800,  "dps": 195, "atk_spd": 0.6, "range": 7.0,  "targets": "both",   "is_defense": True,  "h3d": 1.4, "color": "#06B6D4", "hidden": True, "reveal_range": 6.0},
    "Bomb Tower":          {"size": (3, 3), "count": 2, "hp": 3100,  "dps": 115, "atk_spd": 1.1, "range": 6.0,  "targets": "ground", "is_defense": True,  "h3d": 1.6, "color": "#92400E", "special": "death_bomb", "splash": 1.5, "death_dmg": 800, "death_radius": 2.75},
    "Wizard Tower":        {"size": (3, 3), "count": 2, "hp": 3200,  "dps": 110, "atk_spd": 1.3, "range": 7.0,  "targets": "both",   "is_defense": True,  "h3d": 1.8, "color": "#7E22CE", "special": "splash", "splash": 1.0, "proj_spd": 16.0},
    "Mortar":              {"size": (3, 3), "count": 4, "hp": 1500,  "dps": 65,  "atk_spd": 5.0, "range": 11.0, "min_range": 4.0, "targets": "ground", "is_defense": True, "h3d": 1.2, "color": "#64748B", "special": "splash", "splash": 1.5, "proj_spd": 7.5},
    "Air Sweeper":         {"size": (2, 2), "count": 2, "hp": 1150,  "dps": 0,   "atk_spd": 5.0, "range": 15.0, "targets": "air",    "is_defense": True,  "h3d": 1.2, "color": "#0EA5E9", "special": "push_air", "cone_deg": 60, "push_tiles": 3.2},
    "Builder's Hut":       {"size": (2, 2), "count": 5, "hp": 2100,  "dps": 145, "atk_spd": 0.4, "range": 6.0,  "targets": "both",   "is_defense": True,  "h3d": 1.1, "color": "#CA8A04", "special": "repair", "repair_hps": 85.0, "repair_range": 7.0},
    "Crafting Station":    {"size": (3, 3), "count": 1, "hp": 4500,  "dps": 220, "atk_spd": 0.8, "range": 10.0, "targets": "both",   "is_defense": True,  "h3d": 1.9, "color": "#059669"},
    # Non-Defense & Resource Buildings
    "Army Camp":           {"size": (4, 4), "count": 4, "hp": 950,   "dps": 0, "atk_spd": 1.0, "range": 0, "targets": "none", "is_defense": False, "h3d": 0.6, "color": "#65A30D"},
    "Hero Hall":           {"size": (4, 4), "count": 1, "hp": 2000,  "dps": 0, "atk_spd": 1.0, "range": 0, "targets": "none", "is_defense": False, "h3d": 1.5, "color": "#4338CA"},
    "Workshop":            {"size": (4, 4), "count": 1, "hp": 1600,  "dps": 0, "atk_spd": 1.0, "range": 0, "targets": "none", "is_defense": False, "h3d": 1.4, "color": "#78716C"},
    "Laboratory":          {"size": (3, 3), "count": 1, "hp": 1550,  "dps": 0, "atk_spd": 1.0, "range": 0, "targets": "none", "is_defense": False, "h3d": 1.3, "color": "#0D9488"},
    "Spell Factory":       {"size": (3, 3), "count": 1, "hp": 1220,  "dps": 0, "atk_spd": 1.0, "range": 0, "targets": "none", "is_defense": False, "h3d": 1.3, "color": "#6D28D9"},
    "Dark Spell Factory":  {"size": (3, 3), "count": 1, "hp": 1070,  "dps": 0, "atk_spd": 1.0, "range": 0, "targets": "none", "is_defense": False, "h3d": 1.2, "color": "#4C1D95"},
    "Pet House":           {"size": (3, 3), "count": 1, "hp": 1400,  "dps": 0, "atk_spd": 1.0, "range": 0, "targets": "none", "is_defense": False, "h3d": 1.2, "color": "#16A34A"},
    "Blacksmith":          {"size": (3, 3), "count": 1, "hp": 1500,  "dps": 0, "atk_spd": 1.0, "range": 0, "targets": "none", "is_defense": False, "h3d": 1.2, "color": "#52525B"},
    "Squad Barracks":      {"size": (3, 3), "count": 1, "hp": 1160,  "dps": 0, "atk_spd": 1.0, "range": 0, "targets": "none", "is_defense": False, "h3d": 1.2, "color": "#0369A1"},
    "Barracks":            {"size": (3, 3), "count": 1, "hp": 1350,  "dps": 0, "atk_spd": 1.0, "range": 0, "targets": "none", "is_defense": False, "h3d": 1.1, "color": "#9A3412"},
    "Dark Barracks":       {"size": (3, 3), "count": 1, "hp": 1200,  "dps": 0, "atk_spd": 1.0, "range": 0, "targets": "none", "is_defense": False, "h3d": 1.1, "color": "#3F3F46"},
    "Helper Hut":          {"size": (3, 3), "count": 1, "hp": 1000,  "dps": 0, "atk_spd": 1.0, "range": 0, "targets": "none", "is_defense": False, "h3d": 1.0, "color": "#15803D"},
    "B.O.B's Hut":         {"size": (2, 2), "count": 1, "hp": 1000,  "dps": 0, "atk_spd": 1.0, "range": 0, "targets": "none", "is_defense": False, "h3d": 1.0, "color": "#A16207"},
    "Gold Storage":        {"size": (3, 3), "count": 4, "hp": 4400,  "dps": 0, "atk_spd": 1.0, "range": 0, "targets": "none", "is_defense": False, "h3d": 1.1, "color": "#EAB308"},
    "Elixir Storage":      {"size": (3, 3), "count": 4, "hp": 4400,  "dps": 0, "atk_spd": 1.0, "range": 0, "targets": "none", "is_defense": False, "h3d": 1.1, "color": "#C026D3"},
    "Dark Elixir Storage": {"size": (3, 3), "count": 1, "hp": 4800,  "dps": 0, "atk_spd": 1.0, "range": 0, "targets": "none", "is_defense": False, "h3d": 1.2, "color": "#1E1B4B"},
    "Gold Mine":           {"size": (3, 3), "count": 7, "hp": 1450,  "dps": 0, "atk_spd": 1.0, "range": 0, "targets": "none", "is_defense": False, "h3d": 0.9, "color": "#CA8A04"},
    "Elixir Collector":    {"size": (3, 3), "count": 7, "hp": 1450,  "dps": 0, "atk_spd": 1.0, "range": 0, "targets": "none", "is_defense": False, "h3d": 0.9, "color": "#A21CAF"},
    "Dark Elixir Drill":   {"size": (3, 3), "count": 3, "hp": 1650,  "dps": 0, "atk_spd": 1.0, "range": 0, "targets": "none", "is_defense": False, "h3d": 1.0, "color": "#312E81"},
}

WALL_SPEC = {"size": (1, 1), "hp": 15500, "h3d": 0.95, "color": "#94A3B8"}  # Wall Lv 20

TRAP_SPECS: Dict[str, Dict[str, Any]] = {
    "Giga Bomb":        {"size": (2, 2), "count": 1,  "damage": 1400, "trigger_radius": 3.5, "damage_radius": 4.5, "trigger_hs": 18, "targets": "both",   "visible": True,  "knockback": 2.5},
    "Giant Bomb":       {"size": (2, 2), "count": 8,  "damage": 490,  "trigger_radius": 2.0, "damage_radius": 4.2, "trigger_hs": 1,  "targets": "ground", "visible": False, "fuse": 0.8},
    "Spring Trap":      {"size": (1, 1), "count": 10, "damage": 1500, "trigger_radius": 0.8, "damage_radius": 0.8, "spring_cap": 18, "targets": "ground", "visible": False},
    "Tornado Trap":     {"size": (1, 1), "count": 1,  "damage": 55,   "trigger_radius": 3.0, "damage_radius": 3.0, "duration": 7.0,  "targets": "both",   "visible": False},
    "Seeking Air Mine": {"size": (1, 1), "count": 9,  "damage": 3000, "trigger_radius": 4.0, "damage_radius": 0.5, "trigger_hs": 4,  "targets": "air",    "visible": False},
    "Air Bomb":         {"size": (1, 1), "count": 8,  "damage": 350,  "trigger_radius": 4.0, "damage_radius": 3.0, "trigger_hs": 1,  "targets": "air",    "visible": False},
    "Bomb":             {"size": (1, 1), "count": 8,  "damage": 120,  "trigger_radius": 1.5, "damage_radius": 3.0, "trigger_hs": 1,  "targets": "ground", "visible": False},
    "Skeleton Trap":    {"size": (1, 1), "count": 4,  "damage": 0,    "trigger_radius": 5.0, "damage_radius": 5.0, "trigger_hs": 1,  "targets": "ground", "visible": False, "spawn_count": 4},
}

UNIT_SPECS: Dict[str, Dict[str, Any]] = {
    "Super Bowler":       {"hs": 30, "hp": 3700,  "dps": 310, "atk_spd": 2.2, "speed": 1.75, "range": 3.0, "air": False, "fav": "any",     "bounces": 3, "bounce_step": 3.0, "splash": 0.75, "proj_spd": 10.0, "color": "#9333EA"},
    "Healer":             {"hs": 14, "hp": 2200,  "dps": 0,   "hps": 85,      "atk_spd": 0.7, "speed": 2.0, "range": 5.0, "air": True,  "fav": "heal",    "heal_splash": 1.5, "color": "#FDE047"},
    "Super Wall Breaker": {"hs": 8,  "hp": 575,   "dps": 170, "wall_dmg": 16520, "wall_splash": 2.0, "atk_spd": 1.0, "speed": 3.5, "range": 0.6, "air": False, "fav": "wall", "color": "#F97316"},
    "Yeti":               {"hs": 18, "hp": 4300,  "dps": 310, "atk_spd": 1.0, "speed": 1.5,  "range": 0.8, "air": False, "fav": "any",     "yetimites_max": 12, "color": "#38BDF8"},
    "Yetimite":           {"hs": 0,  "hp": 450,   "dps": 180, "atk_spd": 1.0, "speed": 3.0,  "range": 0.6, "air": False, "fav": "defense", "jump_walls": True, "suicide_dmg": 220, "color": "#BAE6FD"},
    "Ice Golem":          {"hs": 15, "hp": 4400,  "dps": 52,  "atk_spd": 2.2, "speed": 1.5,  "range": 1.0, "air": False, "fav": "defense", "death_freeze_r": 7.0, "death_freeze_dur": 6.0, "color": "#7DD3FC"},
    "Balloon":            {"hs": 5,  "hp": 1240,  "dps": 300, "atk_spd": 3.0, "speed": 1.25, "range": 0.5, "air": True,  "fav": "defense", "splash": 1.2, "death_dmg": 340, "color": "#EF4444"},
    "Baby Dragon":        {"hs": 10, "hp": 2100,  "dps": 195, "atk_spd": 1.0, "speed": 2.5,  "range": 2.75,"air": True,  "fav": "any",     "tantrum_mult": 2.0, "color": "#22C55E"},
    "Wizard":             {"hs": 4,  "hp": 310,   "dps": 290, "atk_spd": 1.5, "speed": 2.0,  "range": 3.0, "air": False, "fav": "any",     "splash": 0.4, "proj_spd": 18.0, "color": "#3B82F6"},
    "Apprentice Warden":  {"hs": 20, "hp": 2100,  "dps": 215, "atk_spd": 0.9, "speed": 2.5,  "range": 5.0, "air": False, "fav": "any",     "aura_radius": 7.0, "aura_hp_mult": 1.24, "color": "#A855F7"},
    "Root Rider":         {"hs": 20, "hp": 7200,  "dps": 120, "atk_spd": 2.2, "speed": 1.5,  "range": 1.0, "air": False, "fav": "defense", "wall_crush": True, "color": "#15803D"},
    "Giant":              {"hs": 5,  "hp": 2500,  "dps": 95,  "atk_spd": 2.0, "speed": 1.5,  "range": 0.8, "air": False, "fav": "defense", "color": "#D97706"},
    "Flame Flinger":      {"hs": 1,  "hp": 2100,  "dps": 190, "atk_spd": 5.0, "speed": 0.8,  "range": 11.0,"air": False, "fav": "defense", "is_siege": True, "splash": 2.0, "color": "#F59E0B"},
    "Siege Barracks":     {"hs": 1,  "hp": 4900,  "dps": 0,   "atk_spd": 2.0, "speed": 0.0,  "range": 0.0, "air": False, "fav": "any",     "is_siege": True, "color": "#B45309"},
    # Heroes (TH19 max base + Meta Equipment boosts)
    "Grand Warden":       {"hs": 0, "hp": 3100,  "dps": 360,  "atk_spd": 1.8, "speed": 2.0, "range": 7.0, "air": False, "fav": "support", "is_hero": True, "jump_walls": True, "aura_radius": 9.5, "aura_hp_mult": 1.50, "aura_hp_cap": 1000, "color": "#60A5FA"},
    "Archer Queen":       {"hs": 0, "hp": 4813,  "dps": 1015, "atk_spd": 0.75,"speed": 3.0, "range": 5.0, "air": False, "fav": "any",     "is_hero": True, "proj_spd": 26.0, "color": "#EC4899"},
    "Barbarian King":     {"hs": 0, "hp": 21840, "dps": 977,  "atk_spd": 1.2, "speed": 2.0, "range": 1.0, "air": False, "fav": "any",     "is_hero": True, "color": "#F59E0B"},
    "Royal Champion":     {"hs": 0, "hp": 5200,  "dps": 640,  "atk_spd": 1.2, "speed": 3.0, "range": 3.0, "air": False, "fav": "defense", "is_hero": True, "jump_walls": True, "proj_spd": 22.0, "color": "#06B6D4"},
    "Dragon Duke":        {"hs": 0, "hp": 17575, "dps": 506,  "atk_spd": 1.2, "speed": 2.4, "range": 3.5, "air": True,  "fav": "any",     "is_hero": True, "splash": 1.0, "color": "#F97316"},
    # TH19 Meta Troops & Sieges
    "Ruin Witch":         {"hs": 26, "hp": 3300,  "dps": 29,  "atk_spd": 2.0, "speed": 1.5, "range": 0.8, "air": False, "fav": "any",     "spawns_knights": True, "color": "#14B8A6"},
    "Ruin Knight":        {"hs": 0,  "hp": 1400,  "dps": 165, "atk_spd": 1.0, "speed": 2.2, "range": 0.8, "air": False, "fav": "any",     "color": "#2DD4BF"},
    "Giant Giant":        {"hs": 0,  "hp": 12500, "dps": 280, "atk_spd": 1.5, "speed": 1.5, "range": 1.0, "air": False, "fav": "defense", "color": "#F43F5E"},
    "Sky Wagon":          {"hs": 1,  "hp": 4200,  "dps": 180, "atk_spd": 2.0, "speed": 2.0, "range": 5.5, "air": True,  "fav": "defense", "is_siege": True, "color": "#38BDF8"},
    "Troop Launcher":     {"hs": 1,  "hp": 2600,  "dps": 0,   "atk_spd": 6.0, "speed": 0.0, "range": 18.0,"air": False, "fav": "any",     "is_siege": True, "barrels": 7, "color": "#D97706"},
    "Totem Decoy":        {"hs": 0,  "hp": 14000, "dps": 0,   "atk_spd": 9.0, "speed": 0.0, "range": 0.0, "air": False, "fav": "any",     "is_decoy": True, "color": "#10B981"},
}

HEALER_STACK_CURVE = [1.0, 1.0, 0.9, 0.9, 0.7, 0.4, 0.1]

GUARDIAN_SPECS = {
    "Smasher":  {"hp": 21000, "dps": 950, "atk_spd": 1.4, "range": 2.5,  "speed": 2.2, "targets": "ground", "splash": 1.5, "color": "#DC2626"},
    "Logger":   {"hp": 12000, "dps": 350, "atk_spd": 1.6, "range": 6.0,  "speed": 2.0, "targets": "ground", "splash": 1.2, "color": "#92400E"},
    "Longshot": {"hp": 11000, "dps": 450, "atk_spd": 1.5, "range": 11.0, "speed": 1.8, "targets": "both",   "splash": 0.8, "color": "#7C3AED"},
}

# Defending Heroes patrolling their altars (scaled by defending_hero_mult!)
DEFENDING_HERO_SPECS: Dict[str, Dict[str, Any]] = {
    "Def_Barbarian_King": {"hp": 14500, "dps": 680, "atk_spd": 1.2, "range": 1.2, "speed": 2.0, "patrol_r": 9.0, "targets": "ground", "air": False, "color": "#B45309"},
    "Def_Archer_Queen":   {"hp": 4100,  "dps": 880, "atk_spd": 0.75,"range": 5.0, "speed": 3.0, "patrol_r": 9.5, "targets": "both",   "air": False, "color": "#BE185D"},
    "Def_Royal_Champion": {"hp": 5200,  "dps": 640, "atk_spd": 1.2, "range": 3.0, "speed": 3.0, "patrol_r": 9.5, "targets": "both",   "air": False, "color": "#0E7490"},
    "Def_Minion_Prince":  {"hp": 4800,  "dps": 540, "atk_spd": 1.0, "range": 4.0, "speed": 2.6, "patrol_r": 10.0,"targets": "both",   "air": True,  "color": "#4338CA"},
}

# Defending Clan Castle Troops (exact TH19 Meta CC compositions up to 60 housing space)
DEFENDING_CC_UNIT_SPECS: Dict[str, Dict[str, Any]] = {
    "CC_Ice_Golem":    {"hs": 15, "hp": 4400, "dps": 52,  "atk_spd": 2.2, "range": 1.0, "speed": 1.5, "targets": "ground", "air": False, "death_freeze_r": 5.5, "death_freeze_dur": 5.0, "color": "#38BDF8"},
    "CC_Super_Minion": {"hs": 12, "hp": 1900, "dps": 380, "atk_spd": 1.0, "range": 9.0, "speed": 2.0, "targets": "both",   "air": True,  "color": "#6366F1"},
    "CC_Headhunter":   {"hs": 6,  "hp": 440,  "dps": 140, "atk_spd": 0.6, "range": 3.0, "speed": 3.0, "targets": "both",   "air": False, "hero_mult": 4.0, "poison_slow": True, "color": "#9333EA"},
    "CC_Archer":       {"hs": 1,  "hp": 68,   "dps": 40,  "atk_spd": 1.0, "range": 3.5, "speed": 3.0, "targets": "both",   "air": False, "color": "#F472B6"},
    "Def_Skeleton":    {"hs": 0,  "hp": 35,   "dps": 25,  "atk_spd": 1.0, "range": 0.5, "speed": 3.0, "targets": "ground", "air": False, "color": "#E2E8F0"},
}

CC_DEFENSE_PRESETS: Dict[str, List[str]] = {
    "meta_ice_golem_sm": ["CC_Ice_Golem", "CC_Ice_Golem", "CC_Super_Minion", "CC_Headhunter", "CC_Headhunter", "CC_Archer", "CC_Archer", "CC_Archer", "CC_Archer", "CC_Archer", "CC_Archer"],  # 60 hs
    "triple_ice_golem":  ["CC_Ice_Golem", "CC_Ice_Golem", "CC_Ice_Golem", "CC_Headhunter", "CC_Headhunter", "CC_Archer", "CC_Archer", "CC_Archer"],  # 60 hs
    "super_minion_hh":   ["CC_Super_Minion", "CC_Super_Minion", "CC_Super_Minion", "CC_Headhunter", "CC_Headhunter", "CC_Headhunter", "CC_Archer", "CC_Archer", "CC_Archer", "CC_Archer", "CC_Archer", "CC_Archer"],  # 60 hs
}
