"""
Exact 44x44 TH19 Village Layout & Procedural Base Generator — v3.0.
Enforces strict zero-overlap footprints, genuine distinct base styles (diamond, anti_3, box, ring),
closed wall compartments, directional Firespitters & Air Sweepers, Inferno modes,
4 Defending Hero Altars, and 48 TH19 traps.
"""
import json
import math
import random
from typing import List, Dict, Any
from sim_core.th19_specs import (
    PLAYFIELD_SIZE, BUILDING_SPECS, WALL_SPEC, TRAP_SPECS, DEFENDING_HERO_SPECS
)


class VillageLayout:
    def __init__(self, name: str = "TH19_Base", style: str = "diamond", seed: int = 42):
        self.name = name
        self.style = style
        self.seed = seed
        self.grid = [[None for _ in range(PLAYFIELD_SIZE)] for _ in range(PLAYFIELD_SIZE)]
        self.buildings: List[Dict[str, Any]] = []
        self.walls: List[Dict[str, Any]] = []
        self.traps: List[Dict[str, Any]] = []
        self.defending_heroes: List[Dict[str, Any]] = []

    def can_place(self, x: int, y: int, w: int, h: int) -> bool:
        if x < 0 or y < 0 or x + w > PLAYFIELD_SIZE or y + h > PLAYFIELD_SIZE:
            return False
        for dy in range(h):
            for dx in range(w):
                if self.grid[y + dy][x + dx] is not None:
                    return False
        return True

    def place_building(self, btype: str, x: int, y: int, extra: Dict[str, Any] = None) -> bool:
        spec = BUILDING_SPECS[btype]
        w, h = spec["size"]
        if not self.can_place(x, y, w, h):
            return False
        bid = f"b_{len(self.buildings)}"
        for dy in range(h):
            for dx in range(w):
                self.grid[y + dy][x + dx] = bid
        cx, cy = x + w / 2.0, y + h / 2.0
        # Default outward facing angle from village center (important for Firespitter & Air Sweeper cones!)
        facing = math.atan2(cy - 22.0, cx - 22.0)
        entry = {
            "id": bid,
            "type": btype,
            "x": x, "y": y, "w": w, "h": h,
            "cx": cx, "cy": cy,
            "hp": spec["hp"], "max_hp": spec["hp"],
            "dps": spec["dps"], "atk_spd": spec.get("atk_spd", 1.0),
            "range": spec["range"], "min_range": spec.get("min_range", 0.0),
            "targets": spec["targets"],
            "is_defense": spec["is_defense"],
            "h3d": spec["h3d"], "color": spec["color"],
            "special": spec.get("special", ""),
            "hidden": spec.get("hidden", False),
            "is_hidden_now": spec.get("hidden", False),
            "reveal_range": spec.get("reveal_range", 6.0),
            "splash": spec.get("splash", 0.0),
            "cone_deg": spec.get("cone_deg", 0.0),
            "facing": facing,
            "push_tiles": spec.get("push_tiles", 0.0),
            "chain_max": spec.get("chain_max", 0),
            "chain_range": spec.get("chain_range", 0.0),
            "ricochet_range": spec.get("ricochet_range", 0.0),
            "death_dmg": spec.get("death_dmg", 0.0),
            "death_radius": spec.get("death_radius", 0.0),
            "repair_hps": spec.get("repair_hps", 0.0),
            "repair_range": spec.get("repair_range", 0.0),
            "proj_spd": spec.get("proj_spd", 20.0),
        }
        if extra:
            entry.update(extra)
        self.buildings.append(entry)
        return True

    def place_wall(self, x: int, y: int) -> bool:
        if not self.can_place(x, y, 1, 1):
            return False
        wid = f"w_{len(self.walls)}"
        self.grid[y][x] = wid
        self.walls.append({
            "id": wid, "x": x, "y": y, "cx": x + 0.5, "cy": y + 0.5,
            "hp": WALL_SPEC["hp"], "max_hp": WALL_SPEC["hp"]
        })
        return True

    def place_trap(self, ttype: str, x: int, y: int) -> bool:
        spec = TRAP_SPECS[ttype]
        w, h = spec["size"]
        if not self.can_place(x, y, w, h):
            return False
        tid = f"t_{len(self.traps)}"
        for dy in range(h):
            for dx in range(w):
                self.grid[y + dy][x + dx] = tid
        self.traps.append({
            "id": tid, "type": ttype, "x": x, "y": y, "w": w, "h": h,
            "cx": x + w / 2.0, "cy": y + h / 2.0,
            **{k: v for k, v in spec.items() if k not in ("size", "count")}
        })
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name, "style": self.style, "seed": self.seed,
            "playfield_size": PLAYFIELD_SIZE,
            "buildings_count": len(self.buildings),
            "walls_count": len(self.walls),
            "traps_count": len(self.traps),
            "buildings": self.buildings,
            "walls": self.walls,
            "traps": self.traps,
            "defending_heroes": self.defending_heroes,
        }

    def save_json(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


def _find_ring_spot(
    layout: VillageLayout, btype: str, r_min: float, r_max: float,
    rng: random.Random, cx: float = 22.0, cy: float = 22.0, extra: Dict[str, Any] = None
) -> bool:
    w, h = BUILDING_SPECS[btype]["size"]
    for _ in range(180):
        ang = rng.uniform(0, 2 * math.pi)
        rad = rng.uniform(r_min, r_max)
        x = int(round(cx + math.cos(ang) * rad - w / 2.0))
        y = int(round(cy + math.sin(ang) * rad - h / 2.0))
        if layout.place_building(btype, x, y, extra=extra):
            return True
    for r in range(int(r_min), int(r_max) + 5):
        for x in range(1, PLAYFIELD_SIZE - w):
            for y in range(1, PLAYFIELD_SIZE - h):
                d = math.hypot((x + w / 2.0) - cx, (y + h / 2.0) - cy)
                if r_min - 1 <= d <= r + 1 and layout.place_building(btype, x, y, extra=extra):
                    return True
    return False


def generate_th19_base(seed: int = 42, style: str = "diamond") -> VillageLayout:
    """Procedurally generate a legal, non-overlapping 44x44 TH19 layout with closed compartments, walls, traps & defending heroes."""
    rng = random.Random(seed)
    layout = VillageLayout(name=f"TH19_{style}_{seed}", style=style, seed=seed)

    # 1. Core placement based on base style
    if style == "anti_3":
        th_x, th_y = rng.choice([(10, 10), (30, 10), (10, 30), (30, 30)])
        layout.place_building("Town Hall 19", th_x, th_y)
        layout.place_building("Clan Castle", 20, 20)
    elif style == "box":
        layout.place_building("Town Hall 19", 15, 15)
        layout.place_building("Clan Castle", 25, 25)
    else:  # diamond / ring
        layout.place_building("Town Hall 19", 20, 20)
        _find_ring_spot(layout, "Clan Castle", 4.5, 7.0, rng)

    # 2. Build Wall Compartments FIRST (so buildings nest cleanly inside closed compartments!)
    wall_coords = set()
    if style == "ring":
        # Classic Anti-2 Ring base: tight core box + wide outer moat ring
        for i in range(15, 29):
            wall_coords.add((i, 15)); wall_coords.add((i, 28))
            wall_coords.add((15, i)); wall_coords.add((28, i))
        for i in range(6, 38):
            wall_coords.add((i, 6)); wall_coords.add((i, 37))
            wall_coords.add((6, i)); wall_coords.add((37, i))
    elif style == "box":
        # 4-compartment Symmetrical Box base
        for i in range(8, 36):
            wall_coords.add((i, 8)); wall_coords.add((i, 35))
            wall_coords.add((8, i)); wall_coords.add((35, i))
            wall_coords.add((22, i)); wall_coords.add((i, 22))
    else:
        # Diamond / Anti-3: Core box + Outer perimeter + 4 quadrant ribs
        for i in range(15, 29):
            wall_coords.add((i, 15)); wall_coords.add((i, 28))
            wall_coords.add((15, i)); wall_coords.add((28, i))
        for i in range(7, 37):
            wall_coords.add((i, 7)); wall_coords.add((i, 36))
            wall_coords.add((7, i)); wall_coords.add((36, i))
        for i in range(8, 15):
            wall_coords.add((22, i)); wall_coords.add((i, 22))
        for i in range(29, 36):
            wall_coords.add((22, i)); wall_coords.add((i, 22))

    for wx, wy in sorted(wall_coords):
        if len(layout.walls) >= 350:
            break
        layout.place_wall(wx, wy)

    # 3. Inner Core High-Value Defenses (2 Multi-Infernos + 1 Single-Inferno for realism!)
    core_defs = [
        ("Monolith", 1), ("Firecracker Tower", 2), ("Spiky Tower", 2),
        ("Spell Tower", 2), ("Firespitter", 2), ("Revenge Tower", 1),
    ]
    for btype, cnt in core_defs:
        for _ in range(cnt):
            _find_ring_spot(layout, btype, 4.5, 11.5, rng)

    # 3 Inferno Towers: 2 Multi-Target + 1 Single-Target (realistic TH19 meta!)
    _find_ring_spot(layout, "Inferno Tower", 4.5, 11.5, rng, extra={"special": "single_ramp"})
    _find_ring_spot(layout, "Inferno Tower", 4.5, 11.5, rng, extra={"special": "multi_5"})
    _find_ring_spot(layout, "Inferno Tower", 5.5, 12.5, rng, extra={"special": "multi_5"})

    # 4. Mid-Ring Defenses & Storages
    mid_defs = [
        ("X-Bow", 4), ("Multi-Archer Tower", 3), ("Ricochet Cannon", 3),
        ("Multi-Gear Tower", 1), ("Super Wizard Tower", 2), ("Air Defense", 5),
        ("Crafting Station", 1), ("Bomb Tower", 2), ("Wizard Tower", 2),
        ("Air Sweeper", 2), ("Builder's Hut", 5), ("Hidden Tesla", 5),
        ("Dark Elixir Storage", 1), ("Gold Storage", 4), ("Elixir Storage", 4),
    ]
    for btype, cnt in mid_defs:
        for _ in range(cnt):
            _find_ring_spot(layout, btype, 8.0, 15.5, rng)

    # 5. Outer Trash Ring (essential for realistic Super Bowler & Queen Charge funneling!)
    outer_bldgs = [
        ("Mortar", 4), ("Army Camp", 4), ("Hero Hall", 1), ("Workshop", 1),
        ("Laboratory", 1), ("Spell Factory", 1), ("Dark Spell Factory", 1),
        ("Pet House", 1), ("Blacksmith", 1), ("Squad Barracks", 1),
        ("Barracks", 1), ("Dark Barracks", 1), ("Helper Hut", 1), ("B.O.B's Hut", 1),
        ("Gold Mine", 7), ("Elixir Collector", 7), ("Dark Elixir Drill", 3),
    ]
    for btype, cnt in outer_bldgs:
        for _ in range(cnt):
            _find_ring_spot(layout, btype, 15.0, 21.0, rng)

    # 6. Place 4 Defending Heroes on Mid-Core Patrol Altars
    hero_angles = [0.4, 2.0, 3.6, 5.2]
    rng.shuffle(hero_angles)
    for (hname, hspec), ang in zip(DEFENDING_HERO_SPECS.items(), hero_angles):
        rad = rng.uniform(7.0, 12.5)
        hx = max(5.0, min(39.0, 22.0 + math.cos(ang) * rad))
        hy = max(5.0, min(39.0, 22.0 + math.sin(ang) * rad))
        layout.defending_heroes.append({
            "type": hname,
            "ax": round(hx, 2), "ay": round(hy, 2),
            "x": round(hx, 2), "y": round(hy, 2),
            **hspec,
        })

    # 7. Place Traps
    for ttype, spec in TRAP_SPECS.items():
        for _ in range(spec["count"]):
            rmin, rmax = (4.0, 12.0) if ttype in ("Giga Bomb", "Tornado Trap", "Giant Bomb") else (6.0, 17.5)
            w, h = spec["size"]
            for _try in range(60):
                ang = rng.uniform(0, 2 * math.pi)
                rad = rng.uniform(rmin, rmax)
                tx = int(round(22 + math.cos(ang) * rad - w / 2.0))
                ty = int(round(22 + math.sin(ang) * rad - h / 2.0))
                if layout.place_trap(ttype, tx, ty):
                    break

    return layout
