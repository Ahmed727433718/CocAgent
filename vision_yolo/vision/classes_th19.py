"""Exact 25 TH19 Home Village YOLO Detection Classes mapped 1-to-1 to coc_th19_sim_v3 BUILDING_SPECS."""

CLASSES_TH19 = [
    "Town Hall 19",        # 0  (4x4)
    "Clan Castle",         # 1  (3x3)
    "Firecracker Tower",   # 2  (3x3)
    "Spiky Tower",         # 3  (3x3)
    "Monolith",            # 4  (3x3)
    "Multi-Archer Tower",  # 5  (3x3)
    "Ricochet Cannon",     # 6  (3x3)
    "Multi-Gear Tower",    # 7  (3x3)
    "Firespitter",         # 8  (3x3)
    "Super Wizard Tower",  # 9  (3x3)
    "Revenge Tower",       # 10 (3x3)
    "Inferno Tower",       # 11 (2x2)
    "X-Bow",               # 12 (3x3)
    "Air Defense",         # 13 (3x3)
    "Spell Tower",         # 14 (2x2)
    "Bomb Tower",          # 15 (3x3)
    "Wizard Tower",        # 16 (3x3)
    "Mortar",              # 17 (3x3)
    "Air Sweeper",         # 18 (2x2)
    "Builder's Hut",       # 19 (2x2)
    "Crafting Station",    # 20 (3x3)
    "Giga Bomb",           # 21 (2x2 visible trap!)
    "Army Camp",           # 22 (4x4)
    "Gold Storage",        # 23 (3x3 - represents Gold/Elixir/DE storages)
    "Gold Mine",           # 24 (3x3 - represents Mines/Collectors/Drills/Trash)
]

CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES_TH19)}

FOOTPRINTS = {
    "Town Hall 19": (4, 4), "Army Camp": (4, 4),
    "Inferno Tower": (2, 2), "Spell Tower": (2, 2), "Air Sweeper": (2, 2),
    "Builder's Hut": (2, 2), "Giga Bomb": (2, 2),
}

def get_footprint(name: str):
    return FOOTPRINTS.get(name, (3, 3))
