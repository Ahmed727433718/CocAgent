"""
True-CoC 3D Physics & AI Battle Simulator — v3.0 (TH19 Meta Edition).
Implements authentic Clash of Clans psychology & physics:
  - Rule of 3 + Wall-Weighted A* Pathfinding + Inner Hitbox Geometry (0.5-tile building margin)
  - Target Locking & Defensive Aggro (Defending Heroes, CC Troops, Guardian, Skeletons)
  - Grand Warden Follow-the-Pack AI, Life Aura, Aura-Scoped Eternal Tome & Heroic Torch wall-phasing
  - Super Wall Breaker compartment-wall targeting + 2.0-tile splash breach (on contact or death)
  - Super Bowler 3-bounce vector physics hitting buildings AND defending units
  - Healer target-locking + 1.5-tile splash healing + exact stack diminishing curve
  - Ice Golem death freeze nova, Yeti Yetimites, Root Rider wall-crushing, Baby Dragon tantrum
  - Hidden Tesla pop-up (6-tile trigger / 51% reveal), Clan Castle lure & sequential deploy
  - All TH19 special defenses: Spell Tower Rage, Single/Multi Inferno ramp, Monolith %HP,
    Ricochet Cannon bounce, Firecracker/Firespitter cones, Super Wizard chain lightning,
    Spiky Tower retaliation, Revenge Tower scaling, Mortar blind-spot + flight time,
    Bomb Tower death bomb, Air Sweeper pushback, Builder's Hut repair, Tornado Trap vortex,
    Skeleton Trap spawns, Poison Spell slow+DoT, Overgrowth immunity, Invisibility hiding both sides.
"""
import copy
import json
import math
from typing import Dict, List, Any, Optional, Tuple
from sim_core.th19_specs import (
    PLAYFIELD_SIZE, DIFFICULTY_MODIFIERS, UNIT_SPECS, GUARDIAN_SPECS,
    HEALER_STACK_CURVE, DEFENDING_CC_UNIT_SPECS, CC_DEFENSE_PRESETS
)
from sim_core.base_layout import VillageLayout
from sim_core.pathfinding import CoCPathfinder, point_to_building_hitbox


def _angle_diff(a: float, b: float) -> float:
    d = (a - b + math.pi) % (2 * math.pi) - math.pi
    return abs(d)


class BattleSim3D:
    def __init__(
        self,
        layout: VillageLayout,
        army: Dict[str, Any],
        difficulty: str = "no_modifiers",
        guardian_type: str = "Smasher",
        cc_preset: str = "meta_ice_golem_sm",
        dt: float = 0.1,
    ):
        self.base_data = layout.to_dict()
        self.army = army
        self.difficulty = difficulty
        self.mod = DIFFICULTY_MODIFIERS.get(difficulty, DIFFICULTY_MODIFIERS["no_modifiers"])
        self.dt = dt
        self.time = 0.0
        self.max_time = 180.0

        self.buildings: List[Dict[str, Any]] = copy.deepcopy(self.base_data["buildings"])
        self.walls: List[Dict[str, Any]] = copy.deepcopy(self.base_data["walls"])
        self.traps: List[Dict[str, Any]] = copy.deepcopy(self.base_data["traps"])

        # Initialize runtime state on buildings
        self.bldg_by_id: Dict[str, Dict[str, Any]] = {}
        for b in self.buildings:
            b["cd"] = 0.0
            b["freeze_t"] = 0.0
            b["locked_ids"] = []
            b["ramp_t"] = 0.0
            b["rage_cd"] = 0.0
            b["is_hidden_now"] = b.get("hidden", False)
            self.bldg_by_id[b["id"]] = b

        for t in self.traps:
            t["triggered"] = False
            t["active_t"] = 0.0
            t["fuse_t"] = 0.0
            t["detonated"] = False

        # Initialize Pathfinding Engine with real walls & building margins
        self.pathfinder = CoCPathfinder(self.buildings, self.walls)

        # Defending Units List: Guardian + 4 Defending Heroes + CC Troops + Skeletons
        self.defenders: List[Dict[str, Any]] = []
        th = next((b for b in self.buildings if b["type"] == "Town Hall 19"), self.buildings[0])
        gspec = GUARDIAN_SPECS.get(guardian_type, GUARDIAN_SPECS["Smasher"])
        gmult = self.mod["defending_guardian_mult"]
        self.guardian_type = guardian_type
        self.guardian = {
            "id": "def_guardian",
            "kind": "guardian",
            "type": f"Guardian:{guardian_type}",
            "x": th["cx"] + 2.2, "y": th["cy"] + 2.2, "z": 0.3,
            "ax": th["cx"] + 2.2, "ay": th["cy"] + 2.2, "patrol_r": 12.0,
            "hp": gspec["hp"] * gmult, "max_hp": gspec["hp"] * gmult,
            "dps": gspec["dps"] * gmult, "atk_spd": gspec.get("atk_spd", 1.4), "cd": 0.0,
            "range": gspec["range"], "speed": gspec["speed"],
            "targets": gspec["targets"], "air": False, "splash": gspec.get("splash", 1.2),
            "color": gspec["color"], "alive": True, "freeze_t": 0.0, "poison_t": 0.0,
            "locked_id": None,
        }
        self.defenders.append(self.guardian)

        # Spawn 4 Defending Heroes scaled by defending_hero_mult!
        hmult = self.mod["defending_hero_mult"]
        for idx, dh in enumerate(self.base_data.get("defending_heroes", [])):
            self.defenders.append({
                "id": f"def_hero_{idx}",
                "kind": "hero",
                "type": dh["type"],
                "x": float(dh["x"]), "y": float(dh["y"]), "z": 2.2 if dh.get("air") else 0.0,
                "ax": float(dh["ax"]), "ay": float(dh["ay"]), "patrol_r": dh["patrol_r"],
                "hp": dh["hp"] * hmult, "max_hp": dh["hp"] * hmult,
                "dps": dh["dps"] * hmult, "atk_spd": dh["atk_spd"], "cd": 0.0,
                "range": dh["range"], "speed": dh["speed"],
                "targets": dh["targets"], "air": dh.get("air", False), "splash": 0.0,
                "color": dh["color"], "alive": True, "freeze_t": 0.0, "poison_t": 0.0,
                "locked_id": None,
            })

        # Clan Castle Lure Queue
        self.cc_bldg = next((b for b in self.buildings if b["type"] == "Clan Castle"), None)
        self.cc_queue: List[str] = list(CC_DEFENSE_PRESETS.get(cc_preset, CC_DEFENSE_PRESETS["meta_ice_golem_sm"]))
        self.cc_lured = False
        self.cc_spawn_cd = 0.0

        self.units: List[Dict[str, Any]] = []
        self.unit_by_id: Dict[str, Dict[str, Any]] = {}
        self.recalled_units: List[Dict[str, Any]] = []
        self.active_spells: List[Dict[str, Any]] = []
        self.def_rage_zones: List[Dict[str, Any]] = []
        self.in_flight_projectiles: List[Dict[str, Any]] = []
        self.frame_visual_proj: List[Dict[str, Any]] = []
        self.replay_frames: List[Dict[str, Any]] = []

        self.total_buildings = len(self.buildings)
        self.initial_walls_count = len(self.walls)
        self.walls_broken = 0
        self.teslas_popped = 0
        self.rage_towers_triggered = 0
        self.deployed_hs = 0
        self.torch_t = 0.0
        self.angry_jelly_t = 35.0
        self.events_log: List[str] = []

    def spawn_unit(self, utype: str, x: float, y: float) -> Dict[str, Any]:
        spec = UNIT_SPECS[utype]
        is_hero = spec.get("is_hero", False)
        hp = spec["hp"] * (self.mod["attacking_hero_mult"] if is_hero else 1.0)
        dps = spec.get("dps", 0) * (self.mod["attacking_hero_mult"] if is_hero else 1.0)
        self.deployed_hs += spec.get("hs", 0)
        uid = f"u_{len(self.units)}"
        u = {
            "id": uid,
            "type": utype,
            "x": float(x), "y": float(y),
            "z": 2.6 if spec.get("air") else 0.0,
            "hp": hp, "max_hp": hp, "base_max_hp": hp,
            "dps": dps, "hps": spec.get("hps", 0),
            "atk_spd": spec["atk_spd"], "cd": 0.0, "spawn_cd": 6.0,
            "speed": spec["speed"], "range": spec["range"],
            "air": spec.get("air", False), "fav": spec["fav"],
            "hs": spec["hs"], "is_hero": is_hero,
            "is_decoy": spec.get("is_decoy", False),
            "jump_walls": spec.get("jump_walls", False),
            "wall_crush": spec.get("wall_crush", False),
            "wall_dmg": spec.get("wall_dmg", 0.0),
            "wall_splash": spec.get("wall_splash", 2.0),
            "bounces": spec.get("bounces", 0),
            "bounce_step": spec.get("bounce_step", 0.0),
            "splash": spec.get("splash", 0.0),
            "heal_splash": spec.get("heal_splash", 1.5),
            "proj_spd": spec.get("proj_spd", 0.0),
            "spawns_knights": spec.get("spawns_knights", False),
            "barrels": spec.get("barrels", 0),
            "death_freeze_r": spec.get("death_freeze_r", 0.0),
            "death_freeze_dur": spec.get("death_freeze_dur", 0.0),
            "death_dmg": spec.get("death_dmg", 0.0),
            "suicide_dmg": spec.get("suicide_dmg", 0.0),
            "tantrum_mult": spec.get("tantrum_mult", 1.0),
            "yetimites_left": spec.get("yetimites_max", 0),
            "dmg_taken_acc": 0.0,
            "aura_radius": spec.get("aura_radius", 0.0),
            "aura_hp_mult": spec.get("aura_hp_mult", 1.0),
            "aura_hp_cap": spec.get("aura_hp_cap", 1000.0),
            "color": spec["color"],
            "alive": True,
            "stun_t": 0.0,
            "freeze_t": 0.0,
            "poison_t": 0.0,
            "tome_t": 0.0,
            "locked_bldg_id": None,
            "locked_wall_id": None,
            "locked_def_id": None,
            "locked_heal_id": None,
            "waypoints": [],
            "path_ver": -1,
        }
        self.units.append(u)
        self.unit_by_id[uid] = u
        return u

    def _spawn_defender(self, dtype: str, x: float, y: float, kind: str = "cc"):
        spec = DEFENDING_CC_UNIT_SPECS[dtype]
        did = f"def_{kind}_{len(self.defenders)}"
        self.defenders.append({
            "id": did,
            "kind": kind,
            "type": dtype,
            "x": float(x), "y": float(y), "z": 2.2 if spec.get("air") else 0.0,
            "ax": float(x), "ay": float(y), "patrol_r": 28.0,
            "hp": spec["hp"], "max_hp": spec["hp"],
            "dps": spec["dps"], "atk_spd": spec["atk_spd"], "cd": 0.0,
            "range": spec["range"], "speed": spec["speed"],
            "targets": spec["targets"], "air": spec.get("air", False), "splash": 0.0,
            "hero_mult": spec.get("hero_mult", 1.0),
            "death_freeze_r": spec.get("death_freeze_r", 0.0),
            "death_freeze_dur": spec.get("death_freeze_dur", 0.0),
            "color": spec["color"], "alive": True, "freeze_t": 0.0, "poison_t": 0.0,
            "locked_id": None,
        })

    def cast_spell(self, stype: str, x: float, y: float):
        if stype == "Recall":
            cap_left = 120
            picked = []
            # Prioritize heroes then healers then highest-HS units inside 5-tile radius
            elig = [u for u in self.units if u["alive"] and not u["is_decoy"] and math.hypot(u["x"] - x, u["y"] - y) <= 5.5]
            elig.sort(key=lambda u: (0 if u["is_hero"] else (1 if u["type"] == "Healer" else 2), -u["hs"]))
            for u in elig:
                cost = 25 if u["is_hero"] else max(1, u["hs"])
                if cost <= cap_left:
                    u["alive"] = False
                    cap_left -= cost
                    saved = copy.deepcopy(u)
                    saved["locked_bldg_id"] = None
                    saved["locked_wall_id"] = None
                    saved["locked_def_id"] = None
                    saved["waypoints"] = []
                    picked.append(saved)
            self.recalled_units.extend(picked)
            self.events_log.append(f"t={self.time:.1f}s Recall lifted {len(picked)} units")
            self.active_spells.append({"type": "Recall", "x": float(x), "y": float(y), "radius": 5.0, "t_left": 1.5, "color": "#06B6D4"})
            return

        if stype == "Totem":
            self.spawn_unit("Totem Decoy", x, y)
            self.events_log.append(f"t={self.time:.1f}s Totem Decoy (14k HP) at ({x:.1f},{y:.1f})")
            self.active_spells.append({"type": "Totem", "x": float(x), "y": float(y), "radius": 5.0, "t_left": 2.0, "color": "#10B981"})
            return

        cfg = {
            "Rage":         {"radius": 5.0, "dur": 18.0, "color": "#A855F7"},
            "Jump":         {"radius": 3.5, "dur": 60.0, "color": "#22C55E"},
            "Freeze":       {"radius": 3.5, "dur": 5.5,  "color": "#38BDF8"},
            "Invisibility": {"radius": 4.0, "dur": 4.25, "color": "#93C5FD"},
            "Overgrowth":   {"radius": 7.5, "dur": 28.0, "color": "#15803D"},
            "Heroic":       {"radius": 5.0, "dur": 11.5, "color": "#F59E0B"},
            "Poison":       {"radius": 4.0, "dur": 16.0, "color": "#EA580C"},
            "Healing":      {"radius": 5.0, "dur": 12.0, "color": "#FACC15"},
        }.get(stype, {"radius": 4.0, "dur": 12.0, "color": "#94A3B8"})
        self.active_spells.append({
            "type": stype, "x": float(x), "y": float(y),
            "radius": cfg["radius"], "t_left": cfg["dur"], "color": cfg["color"]
        })
        if stype == "Jump":
            self.pathfinder.invalidate_cache()
        elif stype == "Freeze":
            # Immediately freeze buildings & defenders in radius (resets Single Inferno!)
            for b in self.buildings:
                if b["hp"] > 0 and math.hypot(b["cx"] - x, b["cy"] - y) <= cfg["radius"] + b["w"] * 0.35:
                    b["freeze_t"] = max(b["freeze_t"], cfg["dur"])
                    b["ramp_t"] = 0.0
            for d in self.defenders:
                if d["alive"] and math.hypot(d["x"] - x, d["y"] - y) <= cfg["radius"]:
                    d["freeze_t"] = max(d["freeze_t"], cfg["dur"])

    def redeploy_recalled(self, x: float, y: float):
        count = len(self.recalled_units)
        for idx, u in enumerate(self.recalled_units):
            u["alive"] = True
            u["x"] = float(x) + (idx % 3 - 1) * 0.65
            u["y"] = float(y) + (idx // 3) * 0.65
            u["id"] = f"u_{len(self.units)}"
            self.units.append(u)
            self.unit_by_id[u["id"]] = u
        self.events_log.append(f"t={self.time:.1f}s Redeployed {count} recalled units at ({x:.1f},{y:.1f})")
        self.recalled_units = []

    def activate_hero_ability(self, hero_name: str):
        hero = next((u for u in self.units if u["alive"] and u["type"] == hero_name), None)
        if not hero:
            return
        if hero_name == "Grand Warden":
            # Real CoC: Eternal Tome applies ONLY to friendly units inside the 9.5-tile aura!
            aura_r = hero["aura_radius"]
            blessed = 0
            for u in self.units:
                if u["alive"] and not u["is_decoy"] and math.hypot(u["x"] - hero["x"], u["y"] - hero["y"]) <= aura_r:
                    u["tome_t"] = max(u["tome_t"], 8.2)
                    blessed += 1
            self.torch_t = 27.5
            self.pathfinder.invalidate_cache()
            self.events_log.append(f"t={self.time:.1f}s Warden Tome ({blessed} units blessed) + Heroic Torch (27.5s)")
        elif hero_name == "Archer Queen":
            self.spawn_unit("Giant Giant", hero["x"] + 0.8, hero["y"] + 0.8)
            hero["hp"] = min(hero["max_hp"], hero["hp"] + 1200)
            self.events_log.append(f"t={self.time:.1f}s AQ Action Figure -> Giant Giant spawned")
        elif hero_name == "Barbarian King":
            alive_b = [b for b in self.buildings if b["hp"] > 0 and not b["is_hidden_now"] and not self._is_in_spell("Overgrowth", b["cx"], b["cy"])]
            alive_b.sort(key=lambda b: math.hypot(b["cx"] - hero["x"], b["cy"] - hero["y"]))
            for b in alive_b[:8]:
                self._damage_building(b, 3250 * self.mod["attacking_hero_mult"], hero)
                self.frame_visual_proj.append({"sx": hero["x"], "sy": hero["y"], "sz": 0.8, "tx": b["cx"], "ty": b["cy"], "tz": 1.0, "color": "#F59E0B", "kind": "spiky_ball"})
            self.events_log.append(f"t={self.time:.1f}s BK Spiky Ball (8 bounces)")
        elif hero_name == "Dragon Duke":
            alive_b = [
                b for b in self.buildings
                if b["hp"] > 0 and not b["is_hidden_now"]
                and not self._is_in_spell("Overgrowth", b["cx"], b["cy"])
                and math.hypot(b["cx"] - hero["x"], b["cy"] - hero["y"]) <= 12.0
            ]
            alive_b.sort(key=lambda b: math.hypot(b["cx"] - hero["x"], b["cy"] - hero["y"]))
            for b in alive_b[:4]:
                self._damage_building(b, 4650 * self.mod["attacking_hero_mult"], hero)
                self.frame_visual_proj.append({"sx": hero["x"], "sy": hero["y"], "sz": 2.4, "tx": b["cx"], "ty": b["cy"], "tz": 1.0, "color": "#FB923C", "kind": "flame_blower"})
            hero["hp"] = min(hero["max_hp"], hero["hp"] + 3500)
            self.events_log.append(f"t={self.time:.1f}s Dragon Duke Flame Blower + Rocket Backpack")

    def choose_best_siege(self, entry_x: float, entry_y: float) -> str:
        near_ad = any(
            b["type"] == "Air Defense" and b["hp"] > 0 and math.hypot(b["cx"] - entry_x, b["cy"] - entry_y) <= 11.5
            for b in self.buildings
        )
        return "Troop Launcher" if near_ad else "Sky Wagon"

    def _is_in_spell(self, stype: str, x: float, y: float) -> bool:
        for sp in self.active_spells:
            if sp["type"] == stype and (x - sp["x"]) ** 2 + (y - sp["y"]) ** 2 <= sp["radius"] ** 2:
                return True
        return False

    def _is_in_def_rage(self, x: float, y: float) -> bool:
        for rz in self.def_rage_zones:
            if (x - rz["x"]) ** 2 + (y - rz["y"]) ** 2 <= rz["radius"] ** 2:
                return True
        return False

    def _in_warden_aura(self, u: Dict[str, Any], warden: Optional[Dict[str, Any]]) -> bool:
        if not warden or not warden["alive"]:
            return False
        return math.hypot(u["x"] - warden["x"], u["y"] - warden["y"]) <= warden["aura_radius"]

    def _break_walls_splash(self, cx: float, cy: float, radius: float, wall_dmg: float):
        broken_any = False
        for w in self.walls:
            if w["hp"] > 0 and math.hypot(w["cx"] - cx, w["cy"] - cy) <= radius:
                w["hp"] = max(0.0, w["hp"] - wall_dmg)
                if w["hp"] <= 0:
                    self.pathfinder.remove_wall(w["x"], w["y"])
                    self.walls_broken += 1
                    broken_any = True
        if broken_any:
            self.frame_visual_proj.append({"sx": cx, "sy": cy, "sz": 0.4, "tx": cx + 0.1, "ty": cy + 0.1, "tz": 1.6, "color": "#F97316", "kind": "wall_blast"})

    def _damage_building(self, b: Dict[str, Any], dmg: float, attacker: Optional[Dict[str, Any]]):
        if b["hp"] <= 0:
            return
        if self._is_in_spell("Overgrowth", b["cx"], b["cy"]):
            return  # Real CoC: Overgrown buildings are completely immune to all damage!
        b["hp"] = max(0.0, b["hp"] - dmg)
        if b["special"] == "spiky_retaliate_9pct" and b["hp"] > 0 and attacker and attacker["alive"]:
            self._apply_spiky_retaliation(b, attacker)
        if b["hp"] <= 0:
            # Bomb Tower death bomb!
            if b["special"] == "death_bomb" and b["death_dmg"] > 0:
                for u in self.units:
                    if u["alive"] and not u["air"] and math.hypot(u["x"] - b["cx"], u["y"] - b["cy"]) <= b["death_radius"]:
                        self._damage_unit(u, b["death_dmg"] * self.mod["defense_dps_mult"])
                self.frame_visual_proj.append({"sx": b["cx"], "sy": b["cy"], "sz": 0.5, "tx": b["cx"], "ty": b["cy"], "tz": 2.2, "color": "#F97316", "kind": "death_bomb"})
            self.pathfinder.rebuild_building_tiles(self.buildings)

    def _damage_unit(self, u: Dict[str, Any], raw_dmg: float, warden: Optional[Dict[str, Any]] = None):
        if not u["alive"]:
            return
        if u["tome_t"] > 0:
            return  # Eternal Tome invincibility!
        dr = 0.85 if (self.torch_t > 0 and self._in_warden_aura(u, warden)) else 1.0
        actual = raw_dmg * dr
        u["hp"] -= actual

        # Yeti spawns Yetimites every 600 damage taken!
        if u["yetimites_left"] > 0 and u["hp"] > 0:
            u["dmg_taken_acc"] += actual
            while u["dmg_taken_acc"] >= 600.0 and u["yetimites_left"] > 0:
                u["dmg_taken_acc"] -= 600.0
                u["yetimites_left"] -= 1
                self.spawn_unit("Yetimite", u["x"] + 0.3, u["y"] - 0.3)

        if u["hp"] <= 0:
            u["alive"] = False
            # Super Wall Breaker explodes on death too!
            if u["type"] == "Super Wall Breaker":
                self._break_walls_splash(u["x"], u["y"], u["wall_splash"], u["wall_dmg"])
            # Ice Golem Death Freeze Nova!
            elif u["death_freeze_r"] > 0:
                r = u["death_freeze_r"]
                dur = u["death_freeze_dur"]
                for b in self.buildings:
                    if b["hp"] > 0 and math.hypot(b["cx"] - u["x"], b["cy"] - u["y"]) <= r:
                        b["freeze_t"] = max(b["freeze_t"], dur)
                        b["ramp_t"] = 0.0
                for d in self.defenders:
                    if d["alive"] and math.hypot(d["x"] - u["x"], d["y"] - u["y"]) <= r:
                        d["freeze_t"] = max(d["freeze_t"], dur)
                self.active_spells.append({"type": "IceNova", "x": u["x"], "y": u["y"], "radius": r, "t_left": 1.4, "color": "#7DD3FC"})
                self.events_log.append(f"t={self.time:.1f}s Ice Golem Freeze Nova ({r}t / {dur}s)")
            # Yeti remaining Yetimites on death
            elif u["yetimites_left"] > 0:
                for i in range(min(4, u["yetimites_left"])):
                    ang = i * (math.pi / 2)
                    self.spawn_unit("Yetimite", u["x"] + math.cos(ang) * 0.5, u["y"] + math.sin(ang) * 0.5)
                u["yetimites_left"] = 0
            # Balloon death damage
            elif u["death_dmg"] > 0:
                for b in self.buildings:
                    if b["hp"] > 0 and math.hypot(b["cx"] - u["x"], b["cy"] - u["y"]) <= 1.5:
                        self._damage_building(b, u["death_dmg"], None)

    def _damage_defender(self, d: Dict[str, Any], dmg: float):
        if not d["alive"]:
            return
        d["hp"] -= dmg
        if d["hp"] <= 0:
            d["alive"] = False
            # CC Ice Golem death freeze nova against attackers!
            if d.get("death_freeze_r", 0) > 0:
                r = d["death_freeze_r"]
                dur = d["death_freeze_dur"]
                for u in self.units:
                    if u["alive"] and math.hypot(u["x"] - d["x"], u["y"] - d["y"]) <= r:
                        u["freeze_t"] = max(u["freeze_t"], dur)
                self.active_spells.append({"type": "IceNova", "x": d["x"], "y": d["y"], "radius": r, "t_left": 1.2, "color": "#38BDF8"})

    def _apply_spiky_retaliation(self, tower: Dict[str, Any], attacker: Dict[str, Any]):
        if tower["hp"] <= 0 or not attacker["alive"]:
            return
        if math.hypot(tower["cx"] - attacker["x"], tower["cy"] - attacker["y"]) <= tower["range"]:
            warden = next((u for u in self.units if u["alive"] and u["type"] == "Grand Warden"), None)
            self._damage_unit(attacker, attacker["max_hp"] * 0.09 * self.mod["defense_dps_mult"], warden)
            self.frame_visual_proj.append({
                "sx": tower["cx"], "sy": tower["cy"], "sz": tower["h3d"],
                "tx": attacker["x"], "ty": attacker["y"], "tz": attacker["z"] + 0.4,
                "color": "#A855F7", "kind": "spike"
            })

    def _resolve_in_flight_projectiles(self, warden: Optional[Dict[str, Any]]):
        still_flying = []
        for p in self.in_flight_projectiles:
            p["t_left"] -= self.dt
            if p["t_left"] > 0:
                still_flying.append(p)
                continue
            # Impact!
            if p["side"] == "def":
                if p["splash"] > 0:
                    for u in self.units:
                        if u["alive"] and (p["targets"] == "both" or (p["targets"] == "air" and u["air"]) or (p["targets"] == "ground" and not u["air"])):
                            if math.hypot(u["x"] - p["tx"], u["y"] - p["ty"]) <= p["splash"]:
                                self._damage_unit(u, p["dmg"], warden)
                else:
                    tgt = self.unit_by_id.get(p.get("target_id", ""))
                    if tgt and tgt["alive"]:
                        self._damage_unit(tgt, p["dmg"], warden)
            elif p["side"] == "atk_bounce":
                bx, by = p["tx"], p["ty"]
                attacker = self.unit_by_id.get(p.get("attacker_id", ""))
                for bldg in self.buildings:
                    if bldg["hp"] > 0 and not bldg["is_hidden_now"]:
                        d_hit, _, _ = point_to_building_hitbox(bx, by, bldg)
                        if d_hit <= p["splash"] + 0.45:
                            self._damage_building(bldg, p["dmg"], attacker)
                # Real CoC: Super Bowler bounces ALSO damage defending Heroes, CC troops & Guardian!
                for d in self.defenders:
                    if d["alive"] and not d["air"] and math.hypot(d["x"] - bx, d["y"] - by) <= p["splash"] + 0.6:
                        self._damage_defender(d, p["dmg"])
        self.in_flight_projectiles = still_flying

    def step(self, record_frame: bool = False):
        self.frame_visual_proj = []
        dt = self.dt
        prev_torch = self.torch_t > 0
        self.torch_t = max(0.0, self.torch_t - dt)
        if prev_torch and self.torch_t <= 0:
            self.pathfinder.invalidate_cache()
        self.angry_jelly_t = max(0.0, self.angry_jelly_t - dt)

        # Update spells
        jump_before = sum(1 for sp in self.active_spells if sp["type"] == "Jump")
        for sp in self.active_spells:
            sp["t_left"] -= dt
        self.active_spells = [sp for sp in self.active_spells if sp["t_left"] > 0]
        jump_spells = [sp for sp in self.active_spells if sp["type"] == "Jump"]
        if len(jump_spells) != jump_before:
            self.pathfinder.invalidate_cache()

        for rz in self.def_rage_zones:
            rz["t_left"] -= dt
        self.def_rage_zones = [rz for rz in self.def_rage_zones if rz["t_left"] > 0]

        warden = next((u for u in self.units if u["alive"] and u["type"] == "Grand Warden"), None)

        # Resolve delayed projectiles (Mortar shells, Super Bowler 2nd/3rd bounces)
        self._resolve_in_flight_projectiles(warden)

        # 0. Hidden Tesla Reveal Check (6.0-tile proximity OR >= 51% destruction)
        cur_pct = self.destruction_pct()
        for b in self.buildings:
            if b["hp"] > 0 and b["is_hidden_now"]:
                reveal = cur_pct >= 51.0 or any(
                    u["alive"] and not u["is_decoy"] and math.hypot(u["x"] - b["cx"], u["y"] - b["cy"]) <= b["reveal_range"]
                    for u in self.units
                )
                if reveal:
                    b["is_hidden_now"] = False
                    self.teslas_popped += 1
                    self.events_log.append(f"t={self.time:.1f}s Hidden Tesla revealed at ({b['cx']:.0f},{b['cy']:.0f})")

        # 0b. Clan Castle Lure & Sequential Deployment
        if self.cc_bldg and self.cc_bldg["hp"] > 0 and self.cc_queue:
            if not self.cc_lured:
                if any(u["alive"] and not u["is_decoy"] and not self._is_in_spell("Invisibility", u["x"], u["y"]) and math.hypot(u["x"] - self.cc_bldg["cx"], u["y"] - self.cc_bldg["cy"]) <= 12.0 for u in self.units):
                    self.cc_lured = True
                    self.events_log.append(f"t={self.time:.1f}s Clan Castle lured ({len(self.cc_queue)} troops)")
            if self.cc_lured:
                self.cc_spawn_cd -= dt
                if self.cc_spawn_cd <= 0:
                    self.cc_spawn_cd = 0.5
                    cc_unit = self.cc_queue.pop(0)
                    self._spawn_defender(cc_unit, self.cc_bldg["cx"], self.cc_bldg["cy"], kind="cc")

        # 1. Traps Check (including Tornado Vortex, Skeleton Trap spawns, Giga Bomb knockback)
        for tr in self.traps:
            # Active Tornado Trap vortex pulling all units inside 3.0 tiles!
            if tr["type"] == "Tornado Trap" and tr["triggered"] and tr["active_t"] > 0:
                tr["active_t"] -= dt
                for u in self.units:
                    if u["alive"] and not u["is_decoy"]:
                        dx, dy = tr["cx"] - u["x"], tr["cy"] - u["y"]
                        d = math.hypot(dx, dy)
                        if d <= tr["damage_radius"]:
                            # Pull inward + tangential spin
                            if d > 0.2:
                                pull = min(d, 2.2 * dt)
                                u["x"] += (dx / d) * pull - (dy / d) * (1.2 * dt)
                                u["y"] += (dy / d) * pull + (dx / d) * (1.2 * dt)
                            self._damage_unit(u, (tr["damage"] / tr["duration"]) * dt, warden)
                continue

            if tr["triggered"]:
                continue

            elig = [
                u for u in self.units
                if u["alive"] and not u["is_decoy"]
                and (tr["targets"] == "both" or (tr["targets"] == "air" and u["air"]) or (tr["targets"] == "ground" and not u["air"]))
                and math.hypot(u["x"] - tr["cx"], u["y"] - tr["cy"]) <= tr["trigger_radius"]
            ]
            if not elig:
                continue
            if sum(max(1, u["hs"]) for u in elig) >= tr.get("trigger_hs", 1):
                tr["triggered"] = True
                if tr["type"] == "Spring Trap":
                    target_u = max(elig, key=lambda u: u["hs"])
                    if target_u["hs"] <= tr["spring_cap"] and not target_u["is_hero"]:
                        target_u["hp"] = 0
                        target_u["alive"] = False
                        self.events_log.append(f"t={self.time:.1f}s Spring Trap flung {target_u['type']}")
                    else:
                        self._damage_unit(target_u, tr["damage"], warden)
                        target_u["stun_t"] = 1.0
                elif tr["type"] == "Tornado Trap":
                    tr["active_t"] = tr.get("duration", 7.0)
                    self.active_spells.append({"type": "Tornado", "x": tr["cx"], "y": tr["cy"], "radius": tr["damage_radius"], "t_left": tr["active_t"], "color": "#38BDF8"})
                    self.events_log.append(f"t={self.time:.1f}s Tornado Trap triggered!")
                elif tr["type"] == "Skeleton Trap":
                    for si in range(tr.get("spawn_count", 4)):
                        ang = si * (math.pi / 2)
                        self._spawn_defender("Def_Skeleton", tr["cx"] + math.cos(ang) * 0.6, tr["cy"] + math.sin(ang) * 0.6, kind="skel")
                elif tr["type"] == "Seeking Air Mine":
                    self._damage_unit(elig[0], tr["damage"], warden)
                    self.frame_visual_proj.append({"sx": tr["cx"], "sy": tr["cy"], "sz": 0.2, "tx": elig[0]["x"], "ty": elig[0]["y"], "tz": 2.6, "color": "#111827", "kind": "sam"})
                elif tr["damage"] > 0:
                    kb = tr.get("knockback", 0.0)
                    for u in self.units:
                        if u["alive"] and math.hypot(u["x"] - tr["cx"], u["y"] - tr["cy"]) <= tr["damage_radius"]:
                            if tr["targets"] == "both" or (tr["targets"] == "air" and u["air"]) or (tr["targets"] == "ground" and not u["air"]):
                                self._damage_unit(u, tr["damage"], warden)
                                if kb > 0:
                                    dx, dy = u["x"] - tr["cx"], u["y"] - tr["cy"]
                                    d = max(0.1, math.hypot(dx, dy))
                                    u["x"] = max(-1.5, min(PLAYFIELD_SIZE + 1.5, u["x"] + dx / d * kb))
                                    u["y"] = max(-1.5, min(PLAYFIELD_SIZE + 1.5, u["y"] + dy / d * kb))

        # 1b. Grand Warden & Apprentice Warden Life Aura HP Buff
        app_wardens = [u for u in self.units if u["alive"] and u["type"] == "Apprentice Warden"]
        for u in self.units:
            if not u["alive"] or u["is_decoy"]:
                continue
            bonus_hp = 0.0
            if warden and u["id"] != warden["id"] and self._in_warden_aura(u, warden):
                bonus_hp = max(bonus_hp, min(warden["aura_hp_cap"], u["base_max_hp"] * (warden["aura_hp_mult"] - 1.0)))
            for aw in app_wardens:
                if u["id"] != aw["id"] and not u["air"] and math.hypot(u["x"] - aw["x"], u["y"] - aw["y"]) <= aw["aura_radius"]:
                    bonus_hp = max(bonus_hp, u["base_max_hp"] * (aw["aura_hp_mult"] - 1.0))
            new_max = u["base_max_hp"] + bonus_hp
            if new_max > u["max_hp"]:
                u["hp"] += (new_max - u["max_hp"])
            u["max_hp"] = new_max
            u["hp"] = min(u["hp"], u["max_hp"])

        # 2. Attacking Units Update (True CoC Psychology + Wall-Weighted A* + Target Locking + Defensive Aggro)
        healer_counts: Dict[str, int] = {}
        new_spawns: List[Tuple[str, float, float]] = []
        alive_defenders = [d for d in self.defenders if d["alive"]]

        # Compute Warden pack center (highest housing-space friendly cluster!)
        warden_pack_target_id: Optional[str] = None
        warden_pack_xy: Optional[Tuple[float, float]] = None
        if warden:
            pack = [a for a in self.units if a["alive"] and not a["is_decoy"] and not a["air"] and a["id"] != warden["id"]]
            if pack:
                total_w = sum(max(5, a["hs"] if not a["is_hero"] else 25) for a in pack)
                wx = sum(a["x"] * max(5, a["hs"] if not a["is_hero"] else 25) for a in pack) / total_w
                wy = sum(a["y"] * max(5, a["hs"] if not a["is_hero"] else 25) for a in pack) / total_w
                warden_pack_xy = (wx, wy)
                # Assist the building targeted by the pack
                for a in sorted(pack, key=lambda x: -(25 if x["is_hero"] else x["hs"])):
                    if a.get("locked_bldg_id"):
                        warden_pack_target_id = a["locked_bldg_id"]
                        break

        for u in self.units:
            if not u["alive"] or u["is_decoy"]:
                continue
            u["tome_t"] = max(0.0, u["tome_t"] - dt)
            if u["stun_t"] > 0:
                u["stun_t"] -= dt
                continue
            if u["freeze_t"] > 0:
                u["freeze_t"] -= dt
                continue

            # Healing Spell & Action Figure passive self-heal
            if self._is_in_spell("Healing", u["x"], u["y"]):
                u["hp"] = min(u["max_hp"], u["hp"] + 115.0 * dt)
            if u["type"] == "Archer Queen":
                u["hp"] = min(u["max_hp"], u["hp"] + 40.0 * dt)

            # Ruin Witch spawns Ruin Knights
            if u["spawns_knights"]:
                u["spawn_cd"] -= dt
                if u["spawn_cd"] <= 0:
                    u["spawn_cd"] = 6.5
                    new_spawns.append(("Ruin Knight", u["x"] + 0.5, u["y"] + 0.5))

            # Troop Launcher launches barrels
            if u["type"] == "Troop Launcher":
                u["spawn_cd"] -= dt
                if u["spawn_cd"] <= 0 and u["barrels"] > 0:
                    u["spawn_cd"] = 6.0
                    u["barrels"] -= 1
                    front = next((a for a in self.units if a["alive"] and a["type"] == "Super Bowler"), None)
                    if front:
                        new_spawns.append(("Giant", front["x"], front["y"]))
                continue

            raged = self._is_in_spell("Rage", u["x"], u["y"])
            in_torch = self.torch_t > 0 and self._in_warden_aura(u, warden)
            dmg_mult = 2.7 if raged else 1.0
            spd_mult = 1.5 if raged else (1.35 if in_torch else 1.0)
            if u["poison_t"] > 0:
                u["poison_t"] -= dt
                spd_mult *= 0.65

            # Baby Dragon Tantrum (2x DPS if no other friendly air unit within 4.5 tiles!)
            if u["tantrum_mult"] > 1.0:
                alone_air = not any(
                    a["alive"] and a["air"] and a["id"] != u["id"] and math.hypot(a["x"] - u["x"], a["y"] - u["y"]) <= 4.5
                    for a in self.units
                )
                if alone_air:
                    dmg_mult *= u["tantrum_mult"]

            # --- HEALER AI (Target-Locking + 1.5-Tile Splash Healing + Exact Stack Curve) ---
            if u["fav"] == "heal":
                ally = self.unit_by_id.get(u.get("locked_heal_id", ""))
                # Switch target only if dead, or at full HP while another ground ally is damaged!
                if not ally or not ally["alive"] or ally["hp"] >= ally["max_hp"] * 0.99:
                    ground_allies = [a for a in self.units if a["alive"] and not a["air"] and not a["is_decoy"]]
                    if not ground_allies:
                        continue
                    damaged = [a for a in ground_allies if a["hp"] < a["max_hp"] * 0.99]
                    pool = damaged if damaged else ground_allies
                    pool.sort(key=lambda a: (
                        0 if a["type"] in ("Archer Queen", "Super Bowler") else 1,
                        math.hypot(a["x"] - u["x"], a["y"] - u["y"])
                    ))
                    ally = pool[0]
                    u["locked_heal_id"] = ally["id"]

                dist = math.hypot(ally["x"] - u["x"], ally["y"] - u["y"])
                if dist > u["range"]:
                    step_d = min(dist - u["range"] + 0.1, u["speed"] * spd_mult * dt)
                    u["x"] += (ally["x"] - u["x"]) / dist * step_d
                    u["y"] += (ally["y"] - u["y"]) / dist * step_d
                else:
                    u["cd"] -= dt
                    if u["cd"] <= 0:
                        u["cd"] = u["atk_spd"]
                        # Splash heal all ground allies within 1.5 tiles of primary heal target!
                        for ha in self.units:
                            if ha["alive"] and not ha["air"] and not ha["is_decoy"] and math.hypot(ha["x"] - ally["x"], ha["y"] - ally["y"]) <= u["heal_splash"]:
                                cnt = healer_counts.get(ha["id"], 0)
                                healer_counts[ha["id"]] = cnt + 1
                                stack_m = HEALER_STACK_CURVE[min(cnt, len(HEALER_STACK_CURVE) - 1)]
                                hero_m = 0.5 if ha["is_hero"] else 1.0
                                heal_amt = u["hps"] * u["atk_spd"] * stack_m * hero_m * (1.7 if raged else 1.0)
                                ha["hp"] = min(ha["max_hp"], ha["hp"] + heal_amt)
                        self.frame_visual_proj.append({"sx": u["x"], "sy": u["y"], "sz": u["z"], "tx": ally["x"], "ty": ally["y"], "tz": 0.5, "color": "#4ADE80", "kind": "heal"})
                continue

            # --- SUPER WALL BREAKER AI (Targets Compartment-Enclosing Walls + Splash Breach!) ---
            if u["fav"] == "wall":
                w_tgt = self.pathfinder.pick_wall_breaker_target(u, self.buildings)
                if w_tgt:
                    dx, dy = w_tgt["cx"] - u["x"], w_tgt["cy"] - u["y"]
                    d = math.hypot(dx, dy)
                    if d > u["range"] + 0.55:
                        step_d = min(d - u["range"], u["speed"] * spd_mult * dt)
                        u["x"] += dx / d * step_d
                        u["y"] += dy / d * step_d
                    else:
                        # Detonate & open a 2.0-tile splash breach!
                        self._break_walls_splash(w_tgt["cx"], w_tgt["cy"], u["wall_splash"], u["wall_dmg"])
                        u["hp"] = 0
                        u["alive"] = False
                        self.events_log.append(f"t={self.time:.1f}s Super Wall Breaker breached wall at ({w_tgt['x']},{w_tgt['y']})")
                    continue
                # If no walls left, fall through to attack buildings!

            # --- DEFENSIVE AGGRO PSYCHOLOGY (Non-Defense-Targeting Units Fight Nearby Defenders!) ---
            want_def = (u["fav"] == "defense") or (u["type"] == "Archer Queen" and self.angry_jelly_t > 0)
            if not want_def and alive_defenders:
                aggro_d = None
                best_dd = 6.5
                for d in alive_defenders:
                    if d["air"] and u["range"] < 2.0:
                        continue  # Melee ground units can't hit air defenders
                    dd = math.hypot(d["x"] - u["x"], d["y"] - u["y"])
                    if dd < best_dd:
                        best_dd = dd
                        aggro_d = d
                if aggro_d:
                    dx, dy = aggro_d["x"] - u["x"], aggro_d["y"] - u["y"]
                    gd = max(0.01, math.hypot(dx, dy))
                    if gd > u["range"] + 0.4:
                        step_d = min(gd - u["range"], u["speed"] * spd_mult * dt)
                        u["x"] += dx / gd * step_d
                        u["y"] += dy / gd * step_d
                    else:
                        u["cd"] -= dt
                        if u["cd"] <= 0:
                            u["cd"] = u["atk_spd"]
                            hit_dmg = u["dps"] * u["atk_spd"] * dmg_mult
                            self._damage_defender(aggro_d, hit_dmg)
                            self.frame_visual_proj.append({"sx": u["x"], "sy": u["y"], "sz": u["z"] + 0.5, "tx": aggro_d["x"], "ty": aggro_d["y"], "tz": aggro_d["z"] + 0.5, "color": u["color"], "kind": "shot"})
                    continue

            # --- GRAND WARDEN FOLLOW-THE-PACK AI ---
            if u["fav"] == "support" and warden_pack_xy:
                px, py = warden_pack_xy
                dp = math.hypot(px - u["x"], py - u["y"])
                if dp > 4.5:
                    step_d = min(dp - 3.5, u["speed"] * spd_mult * dt)
                    u["x"] += (px - u["x"]) / dp * step_d
                    u["y"] += (py - u["y"]) / dp * step_d
                    continue
                if warden_pack_target_id and warden_pack_target_id in self.bldg_by_id:
                    b_assist = self.bldg_by_id[warden_pack_target_id]
                    if b_assist["hp"] > 0 and not self._is_in_spell("Overgrowth", b_assist["cx"], b_assist["cy"]):
                        u["locked_bldg_id"] = b_assist["id"]

            # --- TARGET LOCKING + RULE OF 3 + WALL-WEIGHTED A* ---
            target = self.bldg_by_id.get(u.get("locked_bldg_id", ""))
            need_retarget = (
                target is None
                or target["hp"] <= 0
                or target["is_hidden_now"]
                or self._is_in_spell("Overgrowth", target["cx"], target["cy"])
                or self._is_in_spell("Invisibility", target["cx"], target["cy"])
                or u["path_ver"] != self.pathfinder.grid_version
            )
            if need_retarget:
                alive_b = [
                    b for b in self.buildings
                    if b["hp"] > 0 and not b["is_hidden_now"]
                    and not self._is_in_spell("Overgrowth", b["cx"], b["cy"])
                    and not self._is_in_spell("Invisibility", b["cx"], b["cy"])
                ]
                if want_def:
                    defs = [b for b in alive_b if b["is_defense"]]
                    if defs:
                        alive_b = defs
                chosen_b, wall_hit, wps = self.pathfinder.pick_rule_of_3_target(u, alive_b, jump_spells, in_torch)
                target = chosen_b
                u["locked_bldg_id"] = target["id"] if target else None
                u["locked_wall_id"] = wall_hit["id"] if wall_hit else None
                u["waypoints"] = list(wps)
                u["path_ver"] = self.pathfinder.grid_version

            if not target:
                continue

            # Root Rider Wall Crushing Physics!
            if u["wall_crush"]:
                tx, ty = int(math.floor(u["x"])), int(math.floor(u["y"]))
                for ox in (-1, 0, 1):
                    for oy in (-1, 0, 1):
                        w = self.pathfinder.wall_map.get((tx + ox, ty + oy))
                        if w and math.hypot(w["cx"] - u["x"], w["cy"] - u["y"]) <= 1.15:
                            w["hp"] = 0
                            self.pathfinder.remove_wall(w["x"], w["y"])
                            self.walls_broken += 1

            # Check if blocked by a wall on our A* path
            wall_obj = None
            if u["locked_wall_id"] and not (u["air"] or u["jump_walls"] or u["wall_crush"] or in_torch):
                # Look up wall in wall_map
                for w in self.pathfinder.wall_map.values():
                    if w["id"] == u["locked_wall_id"] and w["hp"] > 0:
                        wall_obj = w
                        break
                if wall_obj is None:
                    u["locked_wall_id"] = None
                    u["path_ver"] = -1  # Force clean repath through the breach!

            # Measure exact edge-to-edge hitbox distance to target building!
            edge_dist, nx, ny = point_to_building_hitbox(u["x"], u["y"], target)

            # Can we attack the building right now (ranged units shoot over walls if in range!)?
            if edge_dist <= u["range"] + 0.1 and (wall_obj is None or u["range"] >= 2.0):
                u["cd"] -= dt
                if u["cd"] <= 0:
                    u["cd"] = u["atk_spd"]
                    hit_dmg = u["dps"] * u["atk_spd"] * dmg_mult
                    # Monolith Arrow bonus % max HP damage on Archer Queen!
                    if u["type"] == "Archer Queen":
                        bonus_pct = 0.14 if self.deployed_hs <= 180 else (0.10 if self.deployed_hs <= 250 else 0.05)
                        hit_dmg += target["max_hp"] * bonus_pct

                    if u["suicide_dmg"] > 0:
                        self._damage_building(target, u["suicide_dmg"], u)
                        u["hp"] = 0
                        u["alive"] = False
                    elif u["bounces"] > 0:
                        dx_v, dy_v = nx - u["x"], ny - u["y"]
                        dv = max(0.01, math.hypot(dx_v, dy_v))
                        ux, uy = dx_v / dv, dy_v / dv
                        for b_idx in range(u["bounces"]):
                            bx = nx + ux * (b_idx * u["bounce_step"])
                            by = ny + uy * (b_idx * u["bounce_step"])
                            if b_idx == 0:
                                # Immediate 1st bounce impact
                                for bldg in self.buildings:
                                    if bldg["hp"] > 0 and not bldg["is_hidden_now"]:
                                        d_h, _, _ = point_to_building_hitbox(bx, by, bldg)
                                        if d_h <= u["splash"] + 0.45:
                                            self._damage_building(bldg, hit_dmg, u)
                                for d in alive_defenders:
                                    if d["alive"] and not d["air"] and math.hypot(d["x"] - bx, d["y"] - by) <= u["splash"] + 0.6:
                                        self._damage_defender(d, hit_dmg)
                            else:
                                # Real delayed 2nd & 3rd bounce physics!
                                self.in_flight_projectiles.append({
                                    "side": "atk_bounce", "t_left": 0.32 * b_idx,
                                    "tx": bx, "ty": by, "dmg": hit_dmg,
                                    "splash": u["splash"], "attacker_id": u["id"],
                                })
                            self.frame_visual_proj.append({
                                "sx": u["x"] if b_idx == 0 else nx + ux * ((b_idx - 1) * u["bounce_step"]),
                                "sy": u["y"] if b_idx == 0 else ny + uy * ((b_idx - 1) * u["bounce_step"]),
                                "sz": 0.65, "tx": bx, "ty": by, "tz": 0.4,
                                "color": "#C084FC", "kind": "boulder"
                            })
                    else:
                        if u["splash"] > 0:
                            for bldg in self.buildings:
                                if bldg["hp"] > 0 and not bldg["is_hidden_now"]:
                                    d_h, _, _ = point_to_building_hitbox(nx, ny, bldg)
                                    if d_h <= u["splash"]:
                                        self._damage_building(bldg, hit_dmg, u)
                        else:
                            self._damage_building(target, hit_dmg, u)
                        if u["range"] >= 2.0:
                            self.frame_visual_proj.append({"sx": u["x"], "sy": u["y"], "sz": u["z"] + 0.5, "tx": nx, "ty": ny, "tz": target["h3d"] * 0.5, "color": u["color"], "kind": "shot"})
                continue

            # If we have a blocking wall and are right next to it, ATTACK THE WALL!
            if wall_obj is not None:
                wd = math.hypot(wall_obj["cx"] - u["x"], wall_obj["cy"] - u["y"])
                if wd <= max(1.1, u["range"] * 0.6):
                    u["cd"] -= dt
                    if u["cd"] <= 0:
                        u["cd"] = u["atk_spd"]
                        wall_obj["hp"] = max(0.0, wall_obj["hp"] - u["dps"] * u["atk_spd"] * dmg_mult)
                        self.frame_visual_proj.append({"sx": u["x"], "sy": u["y"], "sz": 0.4, "tx": wall_obj["cx"], "ty": wall_obj["cy"], "tz": 0.6, "color": "#CBD5E1", "kind": "wall_hit"})
                        if wall_obj["hp"] <= 0:
                            self.pathfinder.remove_wall(wall_obj["x"], wall_obj["y"])
                            self.walls_broken += 1
                            u["locked_wall_id"] = None
                            u["path_ver"] = -1
                    continue

            # Move smoothly along A* waypoints!
            if u["waypoints"]:
                wx, wy = u["waypoints"][0]
                dx, dy = wx - u["x"], wy - u["y"]
                d = math.hypot(dx, dy)
                if d < 0.35 and len(u["waypoints"]) > 1:
                    u["waypoints"].pop(0)
                    wx, wy = u["waypoints"][0]
                    dx, dy = wx - u["x"], wy - u["y"]
                    d = math.hypot(dx, dy)
            else:
                dx, dy = nx - u["x"], ny - u["y"]
                d = math.hypot(dx, dy)

            if d > 0.01:
                step_d = min(d, u["speed"] * spd_mult * dt)
                u["x"] += (dx / d) * step_d
                u["y"] += (dy / d) * step_d

        # Subtle Anti-Clumping Separation for ground units (realistic splash/cone spacing!)
        ground_alive = [u for u in self.units if u["alive"] and not u["air"] and not u["is_decoy"]]
        for i in range(len(ground_alive)):
            ui = ground_alive[i]
            for j in range(i + 1, min(i + 8, len(ground_alive))):
                uj = ground_alive[j]
                dx, dy = ui["x"] - uj["x"], ui["y"] - uj["y"]
                d2 = dx * dx + dy * dy
                if 0.0001 < d2 < 0.22:
                    d = math.sqrt(d2)
                    push = (0.47 - d) * 0.15
                    ui["x"] += (dx / d) * push
                    ui["y"] += (dy / d) * push
                    uj["x"] -= (dx / d) * push
                    uj["y"] -= (dy / d) * push

        for ut, sx, sy in new_spawns:
            self.spawn_unit(ut, sx, sy)

        # 3. Defending Units AI (Guardian + 4 Defending Heroes + CC Troops + Skeletons)
        for d in self.defenders:
            if not d["alive"]:
                continue
            if d["freeze_t"] > 0:
                d["freeze_t"] -= dt
                continue

            # Poison Spell slow + ramping DoT!
            poisoned = self._is_in_spell("Poison", d["x"], d["y"])
            spd_m = 0.60 if poisoned else 1.0
            atk_m = 0.60 if poisoned else 1.0
            if poisoned:
                self._damage_defender(d, 210.0 * dt)
                if not d["alive"]:
                    continue

            # Target locking for defenders
            tgt = self.unit_by_id.get(d.get("locked_id", ""))
            if not tgt or not tgt["alive"] or self._is_in_spell("Invisibility", tgt["x"], tgt["y"]):
                vis = [
                    u for u in self.units
                    if u["alive"] and not self._is_in_spell("Invisibility", u["x"], u["y"])
                    and (d["targets"] == "both" or (d["targets"] == "ground" and not u["air"]))
                    and math.hypot(u["x"] - d["ax"], u["y"] - d["ay"]) <= d["patrol_r"]
                ]
                if not vis:
                    d["locked_id"] = None
                    continue
                vis.sort(key=lambda u: (0 if u["is_decoy"] else 1, math.hypot(u["x"] - d["x"], u["y"] - d["y"])))
                tgt = vis[0]
                d["locked_id"] = tgt["id"]

            gd = math.hypot(tgt["x"] - d["x"], tgt["y"] - d["y"])
            if gd > d["range"]:
                sd = min(gd - d["range"] + 0.05, d["speed"] * spd_m * dt)
                d["x"] += (tgt["x"] - d["x"]) / gd * sd
                d["y"] += (tgt["y"] - d["y"]) / gd * sd
            else:
                d["cd"] -= dt * atk_m
                if d["cd"] <= 0:
                    d["cd"] = d["atk_spd"]
                    dmg = d["dps"] * d["atk_spd"]
                    if d.get("hero_mult", 1.0) > 1.0 and tgt["is_hero"]:
                        dmg *= d["hero_mult"]
                    if d["splash"] > 0:
                        for u in self.units:
                            if u["alive"] and math.hypot(u["x"] - tgt["x"], u["y"] - tgt["y"]) <= d["splash"]:
                                self._damage_unit(u, dmg, warden)
                    else:
                        self._damage_unit(tgt, dmg, warden)
                    self.frame_visual_proj.append({"sx": d["x"], "sy": d["y"], "sz": d["z"] + 1.0, "tx": tgt["x"], "ty": tgt["y"], "tz": tgt["z"] + 0.5, "color": d["color"], "kind": "defender"})

        # 4. Defenses Update (Target Locking + ALL Special TH19 Mechanics!)
        revenge_mult = 1.0 + 0.80 * (cur_pct / 100.0)
        for b in self.buildings:
            if b["hp"] <= 0 or not b["is_defense"] or b["is_hidden_now"]:
                continue
            if b["freeze_t"] > 0:
                b["freeze_t"] -= dt
                b["ramp_t"] = 0.0
                continue
            if self._is_in_spell("Overgrowth", b["cx"], b["cy"]):
                b["ramp_t"] = 0.0
                continue

            # Builder's Hut Passive Repair of nearest damaged building within 7.0 tiles!
            if b["special"] == "repair":
                damaged_b = [
                    ob for ob in self.buildings
                    if ob["hp"] > 0 and ob["hp"] < ob["max_hp"] and ob["id"] != b["id"]
                    and math.hypot(ob["cx"] - b["cx"], ob["cy"] - b["cy"]) <= b["repair_range"]
                ]
                if damaged_b:
                    damaged_b.sort(key=lambda ob: math.hypot(ob["cx"] - b["cx"], ob["cy"] - b["cy"]))
                    damaged_b[0]["hp"] = min(damaged_b[0]["max_hp"], damaged_b[0]["hp"] + b["repair_hps"] * dt)

            # Spell Tower (Rage Tower) Trigger!
            if b["special"] == "rage_tower":
                b["rage_cd"] = max(0.0, b["rage_cd"] - dt)
                if b["rage_cd"] <= 0:
                    near_atk = any(
                        u["alive"] and not u["is_decoy"] and not self._is_in_spell("Invisibility", u["x"], u["y"])
                        and math.hypot(u["x"] - b["cx"], u["y"] - b["cy"]) <= b["range"]
                        for u in self.units
                    )
                    if near_atk:
                        b["rage_cd"] = 50.0
                        self.def_rage_zones.append({"x": b["cx"], "y": b["cy"], "radius": 5.0, "t_left": 18.0})
                        self.active_spells.append({"type": "DefRage", "x": b["cx"], "y": b["cy"], "radius": 5.0, "t_left": 18.0, "color": "#F59E0B"})
                        self.rage_towers_triggered += 1
                        self.events_log.append(f"t={self.time:.1f}s Rage Spell Tower triggered!")
                continue

            # Air Sweeper Cone Pushback!
            if b["special"] == "push_air":
                b["cd"] -= dt
                if b["cd"] <= 0:
                    half_cone = math.radians(b["cone_deg"] * 0.5)
                    pushed = []
                    for u in self.units:
                        if u["alive"] and u["air"] and not self._is_in_spell("Invisibility", u["x"], u["y"]):
                            d = math.hypot(u["x"] - b["cx"], u["y"] - b["cy"])
                            if 0.5 <= d <= b["range"]:
                                ang = math.atan2(u["y"] - b["cy"], u["x"] - b["cx"])
                                if _angle_diff(ang, b["facing"]) <= half_cone:
                                    pushed.append((u, ang))
                    if pushed:
                        b["cd"] = b["atk_spd"]
                        for u, ang in pushed:
                            u["x"] = max(-1.5, min(PLAYFIELD_SIZE + 1.5, u["x"] + math.cos(ang) * b["push_tiles"]))
                            u["y"] = max(-1.5, min(PLAYFIELD_SIZE + 1.5, u["y"] + math.sin(ang) * b["push_tiles"]))
                            self.frame_visual_proj.append({"sx": b["cx"], "sy": b["cy"], "sz": 1.4, "tx": u["x"], "ty": u["y"], "tz": 2.6, "color": "#38BDF8", "kind": "sweep"})
                continue

            if b["dps"] <= 0:
                continue

            # Gather eligible targets (respecting min_range blind spot & Invisibility!)
            elig = []
            for u in self.units:
                if not u["alive"] or self._is_in_spell("Invisibility", u["x"], u["y"]):
                    continue
                if not (b["targets"] == "both" or (b["targets"] == "air" and u["air"]) or (b["targets"] == "ground" and not u["air"])):
                    continue
                d = math.hypot(u["x"] - b["cx"], u["y"] - b["cy"])
                if b["min_range"] <= d <= b["range"]:
                    if b["special"] == "cone_fire":
                        ang = math.atan2(u["y"] - b["cy"], u["x"] - b["cx"])
                        if _angle_diff(ang, b["facing"]) > math.radians(b["cone_deg"] * 0.5):
                            continue
                    elig.append((d, u))

            if not elig:
                b["locked_ids"] = []
                b["ramp_t"] = 0.0
                continue

            # Maintain Target Locking (real CoC defenses do NOT drop tank to shoot closer troop!)
            elig_ids = {u["id"]: u for _, u in elig}
            num_targets = 5 if b["special"] == "multi_5" else (3 if b["special"] == "multi_3" else 1)
            kept = [uid for uid in b["locked_ids"] if uid in elig_ids]
            if len(kept) < num_targets:
                elig.sort(key=lambda item: (0 if item[1]["is_decoy"] else 1, item[0]))
                for _, u in elig:
                    if u["id"] not in kept:
                        kept.append(u["id"])
                        if len(kept) >= num_targets:
                            break
            if b["special"] == "single_ramp":
                if not b["locked_ids"] or (kept and kept[0] != b["locked_ids"][0]):
                    b["ramp_t"] = 0.0
                else:
                    b["ramp_t"] += dt
            b["locked_ids"] = kept

            # Fire on attack cooldown!
            def_rage_m = 1.60 if self._is_in_def_rage(b["cx"], b["cy"]) else 1.0
            b["cd"] -= dt
            if b["cd"] > 0:
                continue
            b["cd"] = b["atk_spd"]

            base_shot = b["dps"] * b["atk_spd"] * self.mod["defense_dps_mult"] * def_rage_m
            if b["special"] == "revenge_scale":
                base_shot *= revenge_mult

            for uid in kept:
                tgt = elig_ids[uid]
                shot_dmg = base_shot
                if b["special"] == "pct_max_hp_14":
                    shot_dmg += tgt["max_hp"] * 0.14 * self.mod["defense_dps_mult"]
                elif b["special"] == "single_ramp":
                    # Authentic Single-Target Inferno ramp: 1x -> 3x -> 15x over 5 seconds!
                    ramp_m = 1.0 if b["ramp_t"] < 1.5 else (3.5 if b["ramp_t"] < 3.75 else 14.0)
                    shot_dmg = 120.0 * b["atk_spd"] * ramp_m * self.mod["defense_dps_mult"] * def_rage_m

                if b["special"] == "ricochet_2":
                    self._damage_unit(tgt, shot_dmg, warden)
                    # Bounce to 2nd ground target within 3.5 tiles!
                    bounces = [u for u in self.units if u["alive"] and not u["air"] and u["id"] != tgt["id"] and math.hypot(u["x"] - tgt["x"], u["y"] - tgt["y"]) <= b["ricochet_range"]]
                    if bounces:
                        bounces.sort(key=lambda u: math.hypot(u["x"] - tgt["x"], u["y"] - tgt["y"]))
                        self._damage_unit(bounces[0], shot_dmg * 0.85, warden)
                        self.frame_visual_proj.append({"sx": tgt["x"], "sy": tgt["y"], "sz": 0.5, "tx": bounces[0]["x"], "ty": bounces[0]["y"], "tz": 0.5, "color": "#94A3B8", "kind": "ricochet"})
                elif b["special"] == "chain_splash":
                    # Super Wizard Tower chain lightning across up to 10 units!
                    hit_set = {tgt["id"]}
                    cur_u = tgt
                    self._damage_unit(cur_u, shot_dmg, warden)
                    for _ in range(b["chain_max"] - 1):
                        nxt_pool = [u for u in self.units if u["alive"] and u["id"] not in hit_set and math.hypot(u["x"] - cur_u["x"], u["y"] - cur_u["y"]) <= b["chain_range"]]
                        if not nxt_pool:
                            break
                        nxt_pool.sort(key=lambda u: math.hypot(u["x"] - cur_u["x"], u["y"] - cur_u["y"]))
                        nxt_u = nxt_pool[0]
                        hit_set.add(nxt_u["id"])
                        self._damage_unit(nxt_u, shot_dmg * 0.45, warden)
                        self.frame_visual_proj.append({"sx": cur_u["x"], "sy": cur_u["y"], "sz": cur_u["z"] + 0.5, "tx": nxt_u["x"], "ty": nxt_u["y"], "tz": nxt_u["z"] + 0.5, "color": "#60A5FA", "kind": "chain"})
                        cur_u = nxt_u
                elif b["special"] in ("cone_90", "cone_fire"):
                    # Directional splash cone hitting all units inside cone around target!
                    aim = math.atan2(tgt["y"] - b["cy"], tgt["x"] - b["cx"])
                    half_c = math.radians(b["cone_deg"] * 0.5)
                    for _, cu in elig:
                        ca = math.atan2(cu["y"] - b["cy"], cu["x"] - b["cx"])
                        if _angle_diff(ca, aim) <= half_c:
                            self._damage_unit(cu, shot_dmg * (1.0 if cu["id"] == tgt["id"] else 0.7), warden)
                elif b["type"] == "Mortar":
                    # Delayed Mortar shell flight (troops moving fast can dodge it, just like real CoC!)
                    d_m = math.hypot(tgt["x"] - b["cx"], tgt["y"] - b["cy"])
                    self.in_flight_projectiles.append({
                        "side": "def", "t_left": d_m / b["proj_spd"],
                        "tx": tgt["x"], "ty": tgt["y"], "dmg": shot_dmg,
                        "splash": b["splash"], "targets": "ground",
                    })
                elif b["splash"] > 0:
                    for u in self.units:
                        if u["alive"] and (b["targets"] == "both" or (b["targets"] == "ground" and not u["air"])):
                            if math.hypot(u["x"] - tgt["x"], u["y"] - tgt["y"]) <= b["splash"]:
                                self._damage_unit(u, shot_dmg, warden)
                else:
                    self._damage_unit(tgt, shot_dmg, warden)

                self.frame_visual_proj.append({
                    "sx": b["cx"], "sy": b["cy"], "sz": b["h3d"],
                    "tx": tgt["x"], "ty": tgt["y"], "tz": tgt["z"] + 0.4,
                    "color": "#FB923C" if b["special"] == "single_ramp" else ("#EF4444" if b["type"] == "Firecracker Tower" else "#F87171"),
                    "kind": "def"
                })

        self.time += dt
        if record_frame:
            u_list = [
                [u["type"], round(u["x"], 2), round(u["y"], 2), round(u["z"], 2), round(max(0.0, u["hp"]) / max(1.0, u["max_hp"]), 2), u["color"], 1 if u["tome_t"] > 0 else 0]
                for u in self.units if u["alive"]
            ]
            for d in self.defenders:
                if d["alive"]:
                    u_list.append([d["type"], round(d["x"], 2), round(d["y"], 2), round(d["z"], 2), round(max(0.0, d["hp"]) / max(1.0, d["max_hp"]), 2), d["color"], 2])
            self.replay_frames.append({
                "t": round(self.time, 2),
                "pct": round(self.destruction_pct(), 1),
                "stars": self.stars(),
                "torch": self.torch_t > 0,
                "warden_xy": [round(warden["x"], 1), round(warden["y"], 1)] if warden else None,
                "alive_buildings": [[b["id"], round(b["hp"]), 1 if b["is_hidden_now"] else 0, 1 if b["freeze_t"] > 0 else 0] for b in self.buildings if b["hp"] > 0],
                "alive_walls": [[w["x"], w["y"]] for w in self.walls if w["hp"] > 0],
                "units": u_list,
                "spells": [[sp["type"], round(sp["x"], 1), round(sp["y"], 1), sp["radius"], sp["color"]] for sp in self.active_spells],
                "proj": [[round(p["sx"], 1), round(p["sy"], 1), round(p["sz"], 1), round(p["tx"], 1), round(p["ty"], 1), round(p["tz"], 1), p["color"]] for p in self.frame_visual_proj[:70]],
            })

    def destruction_pct(self) -> float:
        destroyed = sum(1 for b in self.buildings if b["hp"] <= 0)
        return (destroyed / self.total_buildings) * 100.0 if self.total_buildings else 0.0

    def stars(self) -> int:
        pct = self.destruction_pct()
        th_dead = any(b["type"] == "Town Hall 19" and b["hp"] <= 0 for b in self.buildings)
        return int(pct >= 50.0) + int(th_dead) + int(pct >= 100.0)

    def run_qc_recall_super_bowler(
        self,
        qc_angle_deg: float = 135.0,
        push_angle_deg: float = 225.0,
        funnel_offset_rad: float = 0.55,
        recall_t: float = 30.0,
        tome_t: float = 43.0,
        record_replay: bool = True,
    ) -> Dict[str, Any]:
        """Execute full TH19 Meta: QC (Angry Jelly + Monolith Arrow) -> Recall -> Funnel -> Super Bowler Smash + Heroic Torch + Overgrowth + Totem + Poison."""
        qc_r = math.radians(qc_angle_deg)
        qx, qy = 22.0 + math.cos(qc_r) * 22.5, 22.0 + math.sin(qc_r) * 22.5

        p_r = math.radians(push_angle_deg)
        px, py = 22.0 + math.cos(p_r) * 22.5, 22.0 + math.sin(p_r) * 22.5
        opp_r = p_r + funnel_offset_rad
        ox, oy = 22.0 + math.cos(opp_r) * 22.5, 22.0 + math.sin(opp_r) * 22.5

        siege_choice = self.choose_best_siege(px, py)
        schedule = sorted([
            # Phase 1: Opening Queen Charge Slice
            (0.0,  "unit", "Ice Golem", qx, qy),
            (0.5,  "unit", "Archer Queen", qx, qy),
            (0.8,  "unit", "Balloon", qx, qy),
            (1.0,  "unit", "Healer", qx + 0.8, qy),
            (1.0,  "unit", "Healer", qx - 0.8, qy),
            (1.0,  "unit", "Healer", qx, qy + 0.8),
            (1.0,  "unit", "Healer", qx, qy - 0.8),
            (1.0,  "unit", "Healer", qx + 0.6, qy + 0.6),
            (2.0,  "unit", "Super Wall Breaker", qx, qy),
            (10.0, "spell", "Invisibility", 22.0 + math.cos(qc_r) * 14.0, 22.0 + math.sin(qc_r) * 14.0),
            (18.0, "spell", "Invisibility", 22.0 + math.cos(qc_r) * 11.0, 22.0 + math.sin(qc_r) * 11.0),
            # Phase 2: Opposite-side Funnel
            (22.0, "unit", "Dragon Duke", ox, oy),
            (24.0, "unit", "Barbarian King", ox - 1.5, oy - 1.5),
            (25.0, "unit", "Baby Dragon", px - 2.0, py),
            (27.0, "ability", "Dragon Duke", 0, 0),
            # Phase 3: Recall Queen + Healers & Launch Super Bowler Smash
            (recall_t, "recall_queen", "", 0, 0),
            (recall_t + 2.0, "unit", "Ice Golem", px, py),
            (recall_t + 2.3, "unit", "Super Wall Breaker", px, py),
            (recall_t + 2.6, "unit", "Super Wall Breaker", px + 0.8, py - 0.8),
            (recall_t + 3.0, "redeploy_recalled", "", px, py),
            (recall_t + 3.5, "unit", "Grand Warden", px, py),
            (recall_t + 4.0, "unit", "Super Bowler", px + 0.6, py),
            (recall_t + 4.0, "unit", "Super Bowler", px - 0.6, py),
            (recall_t + 4.2, "unit", "Super Bowler", px, py + 0.6),
            (recall_t + 4.2, "unit", "Super Bowler", px, py - 0.6),
            (recall_t + 4.5, "unit", "Super Bowler", px, py),
            (recall_t + 5.0, "unit", siege_choice, px, py),
            (recall_t + 6.0, "unit", "Ruin Witch", px + 1.0, py),
            (recall_t + 6.0, "unit", "Ruin Witch", px - 1.0, py),
            (recall_t + 7.0, "unit", "Yeti", px, py),
            (recall_t + 7.0, "unit", "Yeti", ox, oy),
            # Phase 4: Core Smash — Rage + Delayed Eternal Tome & Heroic Torch + Overgrowth + Totem + Poison!
            (recall_t + 10.0, "spell", "Rage", 22.0 + math.cos(p_r) * 11.0, 22.0 + math.sin(p_r) * 11.0),
            (tome_t,          "ability", "Grand Warden", 0, 0),
            (recall_t + 15.0, "ability", "Barbarian King", 0, 0),
            (recall_t + 16.0, "spell", "Overgrowth", 22.0 - math.cos(p_r) * 9.0, 22.0 - math.sin(p_r) * 9.0),
            (recall_t + 17.0, "spell", "Poison", 22.0, 22.0),
            (recall_t + 18.0, "spell", "Totem", 23.0, 23.0),
            (recall_t + 20.0, "spell", "Rage", 22.0, 22.0),
            (recall_t + 22.0, "ability", "Archer Queen", 0, 0),
            (recall_t + 25.0, "spell", "Freeze", 22.0, 22.0),
            (recall_t + 32.0, "spell", "Freeze", 22.0 - math.cos(p_r) * 5.0, 22.0 - math.sin(p_r) * 5.0),
        ], key=lambda item: item[0])

        sched_idx = 0
        steps = 0
        invis_left = 2
        poison_used = False
        recalled_done = False
        record_every = max(1, int(round(0.4 / self.dt)))  # ~2.5 FPS replay frames (compact & smooth!)
        while self.time < self.max_time:
            # Reactive Pro-Level QC survival: auto-Invisibility if AQ dips < 55% HP, emergency Recall if < 32% HP!
            if not recalled_done and self.time > 3.0 and self.time < recall_t:
                aq_live = next((u for u in self.units if u["alive"] and u["type"] == "Archer Queen"), None)
                if aq_live:
                    hp_r = aq_live["hp"] / max(1.0, aq_live["max_hp"])
                    if hp_r < 0.55 and invis_left > 0 and not self._is_in_spell("Invisibility", aq_live["x"], aq_live["y"]):
                        self.cast_spell("Invisibility", aq_live["x"], aq_live["y"])
                        invis_left -= 1
                    elif hp_r < 0.32 and invis_left == 0:
                        self.cast_spell("Recall", aq_live["x"], aq_live["y"])
                        recalled_done = True

            # Reactive Poison on lured CC troops or Guardian!
            if not poison_used and self.cc_lured:
                cc_alive = [d for d in self.defenders if d["alive"] and d["kind"] in ("cc", "hero", "guardian") and any(u["alive"] and math.hypot(u["x"] - d["x"], u["y"] - d["y"]) <= 7.0 for u in self.units)]
                if cc_alive:
                    self.cast_spell("Poison", cc_alive[0]["x"], cc_alive[0]["y"])
                    poison_used = True

            while sched_idx < len(schedule) and schedule[sched_idx][0] <= self.time:
                _, kind, name, sx, sy = schedule[sched_idx]
                if kind == "unit":
                    self.spawn_unit(name, sx, sy)
                elif kind == "spell":
                    if name == "Invisibility":
                        if invis_left > 0:
                            aq_live = next((u for u in self.units if u["alive"] and u["type"] == "Archer Queen"), None)
                            if aq_live:
                                self.cast_spell("Invisibility", aq_live["x"], aq_live["y"])
                                invis_left -= 1
                    elif name == "Poison":
                        if not poison_used:
                            self.cast_spell("Poison", sx, sy)
                            poison_used = True
                    elif name == "Rage":
                        sbs = [u for u in self.units if u["alive"] and u["type"] == "Super Bowler"]
                        if sbs:
                            rx = sum(u["x"] for u in sbs) / len(sbs)
                            ry = sum(u["y"] for u in sbs) / len(sbs)
                            self.cast_spell("Rage", rx, ry)
                        else:
                            self.cast_spell("Rage", sx, sy)
                    elif name == "Freeze":
                        # Freeze highest-threat active defense near Super Bowlers!
                        sbs = [u for u in self.units if u["alive"] and u["type"] in ("Super Bowler", "Archer Queen")]
                        if sbs:
                            cx = sum(u["x"] for u in sbs) / len(sbs)
                            cy = sum(u["y"] for u in sbs) / len(sbs)
                            threats = [b for b in self.buildings if b["hp"] > 0 and b["is_defense"] and not b["is_hidden_now"] and b["freeze_t"] <= 0 and b["type"] in ("Monolith", "Inferno Tower", "Firecracker Tower", "Firespitter", "Revenge Tower", "Spell Tower")]
                            if threats:
                                threats.sort(key=lambda b: math.hypot(b["cx"] - cx, b["cy"] - cy))
                                self.cast_spell("Freeze", threats[0]["cx"], threats[0]["cy"])
                            else:
                                self.cast_spell("Freeze", sx, sy)
                        else:
                            self.cast_spell("Freeze", sx, sy)
                    else:
                        self.cast_spell(name, sx, sy)
                elif kind == "ability":
                    self.activate_hero_ability(name)
                elif kind == "recall_queen":
                    if not recalled_done:
                        aq = next((u for u in self.units if u["alive"] and u["type"] == "Archer Queen"), None)
                        if aq:
                            self.cast_spell("Recall", aq["x"], aq["y"])
                            recalled_done = True
                elif kind == "redeploy_recalled":
                    self.redeploy_recalled(sx, sy)
                sched_idx += 1

            self.step(record_frame=(record_replay and steps % record_every == 0))
            steps += 1
            if self.destruction_pct() >= 100.0 or (sched_idx >= len(schedule) and not any(u["alive"] and not u["is_decoy"] for u in self.units)):
                if record_replay:
                    self.step(record_frame=True)
                break

        heroes_alive = sum(1 for u in self.units if u["alive"] and u["is_hero"])
        return {
            "difficulty": self.mod["name"],
            "army": self.army["name"],
            "siege_selected": siege_choice,
            "guardian": self.guardian_type,
            "base": self.base_data["name"],
            "time_sec": round(self.time, 1),
            "destruction_pct": round(self.destruction_pct(), 1),
            "stars": self.stars(),
            "walls_broken": self.walls_broken,
            "cc_lured": self.cc_lured,
            "teslas_popped": self.teslas_popped,
            "rage_towers_triggered": self.rage_towers_triggered,
            "heroes_alive": heroes_alive,
            "frames_recorded": len(self.replay_frames),
            "events_count": len(self.events_log),
            "events_sample": self.events_log[:12],
        }

    def export_replay(self, path: str) -> Dict[str, Any]:
        payload = {
            "meta": {
                "engine_version": "v3.0-TrueCoC",
                "base": self.base_data["name"],
                "style": self.base_data["style"],
                "difficulty": self.mod["name"],
                "army": self.army["name"],
                "guardian": self.guardian_type,
                "playfield": PLAYFIELD_SIZE,
                "final_pct": round(self.destruction_pct(), 1),
                "final_stars": self.stars(),
                "walls_broken": self.walls_broken,
                "events": self.events_log,
            },
            "buildings": [
                {k: b[k] for k in ("id", "type", "x", "y", "w", "h", "cx", "cy", "max_hp", "h3d", "color", "is_defense", "range", "special")}
                for b in self.buildings
            ],
            "walls": [[w["x"], w["y"]] for w in self.walls],
            "frames": self.replay_frames,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return payload
