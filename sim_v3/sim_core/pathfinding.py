"""
True Clash of Clans Pathfinding & Targeting Engine (Rule of 3 + Wall-Weighted A* + Hitbox Geometry).
Implements:
  - Exact inner-hitbox edge-to-edge distance (0.5-tile building margin)
  - CoC Rule of 3: pick 3 closest Euclidean targets, then choose lowest wall-weighted A* path cost
  - Wall-breaking vs open-compartment detour trade-off
  - Super Wall Breaker compartment-enclosing wall targeting
  - Jump Spell & Heroic Torch free wall-traversal overrides
"""
import heapq
import math
from typing import Dict, List, Any, Optional, Tuple, Set
from sim_core.th19_specs import PLAYFIELD_SIZE

_NEIGHBORS_8 = (
    (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
    (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414),
)


def point_to_building_hitbox(ux: float, uy: float, b: Dict[str, Any]) -> Tuple[float, float, float]:
    """
    Exact CoC building inner hitbox: footprint shrunk by 0.5 tiles on each side.
    Returns (distance_to_edge, nearest_x, nearest_y).
    """
    margin = 0.5 if b["w"] >= 2 else 0.15
    x0 = b["x"] + margin
    y0 = b["y"] + margin
    x1 = b["x"] + b["w"] - margin
    y1 = b["y"] + b["h"] - margin
    nx = min(max(ux, x0), x1)
    ny = min(max(uy, y0), y1)
    return math.hypot(ux - nx, uy - ny), nx, ny


class CoCPathfinder:
    def __init__(self, buildings: List[Dict[str, Any]], walls: List[Dict[str, Any]]):
        self.size = PLAYFIELD_SIZE
        # Fast lookup: (tx, ty) -> wall dict
        self.wall_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for w in walls:
            if w["hp"] > 0:
                self.wall_map[(w["x"], w["y"])] = w

        # Building tile occupancy (soft penalty so troops prefer alleys/margins)
        self.bldg_tiles: Set[Tuple[int, int]] = set()
        self.rebuild_building_tiles(buildings)
        self.grid_version = 0
        self._cache: Dict[Tuple[int, int, int, int, int, int], Tuple[float, List[Tuple[float, float]], Optional[Dict[str, Any]]]] = {}

    def rebuild_building_tiles(self, buildings: List[Dict[str, Any]]):
        self.bldg_tiles.clear()
        for b in buildings:
            if b["hp"] > 0 and not b.get("is_hidden_now", False):
                # Inner tiles of 3x3 or 4x4 buildings slightly penalize walking straight through
                for dy in range(b["h"]):
                    for dx in range(b["w"]):
                        self.bldg_tiles.add((b["x"] + dx, b["y"] + dy))

    def remove_wall(self, wx: int, wy: int):
        if (wx, wy) in self.wall_map:
            del self.wall_map[(wx, wy)]
            self.grid_version += 1
            self._cache.clear()

    def invalidate_cache(self):
        self.grid_version += 1
        self._cache.clear()

    def _tile_is_jumpable(self, tx: int, ty: int, jump_spells: List[Dict[str, Any]]) -> bool:
        cx, cy = tx + 0.5, ty + 0.5
        for sp in jump_spells:
            if (cx - sp["x"]) ** 2 + (cy - sp["y"]) ** 2 <= sp["radius"] ** 2:
                return True
        return False

    def find_path(
        self,
        sx: float,
        sy: float,
        gx: float,
        gy: float,
        wall_cost: float,
        jump_spells: List[Dict[str, Any]],
        max_expansions: int = 420,
    ) -> Tuple[float, List[Tuple[float, float]], Optional[Dict[str, Any]]]:
        """
        Wall-weighted A* from (sx, sy) to (gx, gy).
        Returns (total_cost, waypoints_list, first_wall_dict_on_path).
        """
        stx = max(-2, min(self.size + 1, int(math.floor(sx))))
        sty = max(-2, min(self.size + 1, int(math.floor(sy))))
        gtx = max(0, min(self.size - 1, int(math.floor(gx))))
        gty = max(0, min(self.size - 1, int(math.floor(gy))))

        if stx == gtx and sty == gty:
            return 0.0, [(gx, gy)], None

        # Fast-path straight line check if no walls intersect Bresenham line
        if self._line_clear_of_walls(stx, sty, gtx, gty, jump_spells):
            return math.hypot(gx - sx, gy - sy), [(gx, gy)], None

        jump_sig = len(jump_spells)
        wc_bucket = int(round(wall_cost))
        ckey = (stx, sty, gtx, gty, wc_bucket, jump_sig)
        if ckey in self._cache:
            return self._cache[ckey]

        start = (stx, sty)
        goal = (gtx, gty)
        open_heap: List[Tuple[float, float, Tuple[int, int]]] = []
        heapq.heappush(open_heap, (math.hypot(gtx - stx, gty - sty), 0.0, start))
        g_score: Dict[Tuple[int, int], float] = {start: 0.0}
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        closed: Set[Tuple[int, int]] = set()

        best_node = start
        best_h = math.hypot(gtx - stx, gty - sty)
        expansions = 0
        found = False

        while open_heap and expansions < max_expansions:
            _, cur_g, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            closed.add(cur)
            expansions += 1

            if cur == goal:
                found = True
                best_node = cur
                break

            cx, cy = cur
            h_cur = math.hypot(gtx - cx, gty - cy)
            if h_cur < best_h:
                best_h = h_cur
                best_node = cur

            for dx, dy, step_c in _NEIGHBORS_8:
                nx, ny = cx + dx, cy + dy
                if nx < -2 or ny < -2 or nx > self.size + 1 or ny > self.size + 1:
                    continue
                nxt = (nx, ny)
                if nxt in closed:
                    continue

                # Prevent diagonal corner-cutting between two walls
                if dx != 0 and dy != 0:
                    if (cx + dx, cy) in self.wall_map and (cx, cy + dy) in self.wall_map:
                        if not jump_spells or not (self._tile_is_jumpable(cx + dx, cy, jump_spells) or self._tile_is_jumpable(cx, cy + dy, jump_spells)):
                            continue

                tile_cost = step_c
                if nxt in self.wall_map:
                    if not (jump_spells and self._tile_is_jumpable(nx, ny, jump_spells)):
                        tile_cost += wall_cost
                elif nxt in self.bldg_tiles and nxt != goal:
                    tile_cost += 0.25

                ng = cur_g + tile_cost
                if ng < g_score.get(nxt, 1e9):
                    g_score[nxt] = ng
                    came_from[nxt] = cur
                    h = math.hypot(gtx - nx, gty - ny)
                    heapq.heappush(open_heap, (ng + h * 1.05, ng, nxt))

        # Reconstruct path
        node = goal if found else best_node
        raw_path: List[Tuple[int, int]] = []
        while node in came_from:
            raw_path.append(node)
            node = came_from[node]
        raw_path.reverse()

        first_wall: Optional[Dict[str, Any]] = None
        waypoints: List[Tuple[float, float]] = []
        for pt in raw_path:
            if pt in self.wall_map and not (jump_spells and self._tile_is_jumpable(pt[0], pt[1], jump_spells)):
                first_wall = self.wall_map[pt]
                waypoints.append((pt[0] + 0.5, pt[1] + 0.5))
                break
            waypoints.append((pt[0] + 0.5, pt[1] + 0.5))

        if not waypoints:
            waypoints = [(gx, gy)]

        total_cost = g_score.get(goal, g_score.get(best_node, 0.0) + best_h * 1.5)
        # Keep cache bounded
        if len(self._cache) > 4000:
            self._cache.clear()
        res = (total_cost, waypoints, first_wall)
        self._cache[ckey] = res
        return res

    def _line_clear_of_walls(
        self, x0: int, y0: int, x1: int, y1: int, jump_spells: List[Dict[str, Any]]
    ) -> bool:
        steps = max(abs(x1 - x0), abs(y1 - y0))
        if steps == 0:
            return True
        for i in range(1, steps + 1):
            tx = int(round(x0 + (x1 - x0) * (i / steps)))
            ty = int(round(y0 + (y1 - y0) * (i / steps)))
            if (tx, ty) in self.wall_map:
                if not (jump_spells and self._tile_is_jumpable(tx, ty, jump_spells)):
                    return False
        return True

    def pick_rule_of_3_target(
        self,
        u: Dict[str, Any],
        candidates: List[Dict[str, Any]],
        jump_spells: List[Dict[str, Any]],
        torch_active: bool,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], List[Tuple[float, float]]]:
        """
        True Clash of Clans Rule of 3:
          1) Rank all valid buildings by straight-line Euclidean distance to inner hitbox.
          2) Take top 3 closest buildings.
          3) If unit is air / wall-jumper / Heroic Torch active -> pick closest directly.
          4) Otherwise evaluate wall-weighted A* path cost for each of the 3 and pick the lowest-cost path!
        Returns: (chosen_building, blocking_wall_or_None, waypoints)
        """
        if not candidates:
            return None, None, []

        scored = []
        ux, uy = u["x"], u["y"]
        for b in candidates:
            d, nx, ny = point_to_building_hitbox(ux, uy, b)
            scored.append((d, b, nx, ny))
        scored.sort(key=lambda item: item[0])
        top3 = scored[:3]

        can_ignore_walls = (
            u["air"]
            or u.get("jump_walls", False)
            or u.get("wall_crush", False)
            or torch_active
        )
        if can_ignore_walls:
            _, best_b, nx, ny = top3[0]
            return best_b, None, [(nx, ny)]

        # Dynamic wall-break cost: units with low DPS strongly prefer going around walls;
        # ranged units that can shoot OVER a wall without breaking it get discounted if close!
        eff_dps = max(80.0, u.get("dps", 150.0))
        wall_cost = max(12.0, min(28.0, 15500.0 / (eff_dps * 4.5)))

        best_choice = None
        best_cost = 1e9
        for euclid_d, b, nx, ny in top3:
            # Ranged units (e.g. Archer Queen range 5.0, Super Bowler range 3.0) can shoot OVER walls
            # if there is a clear spot within weapon range without crossing a wall!
            if u["range"] >= 2.5 and euclid_d <= u["range"] + 0.15:
                return b, None, [(nx, ny)]
            cost, wps, wall_hit = self.find_path(ux, uy, nx, ny, wall_cost, jump_spells)
            if cost < best_cost:
                best_cost = cost
                best_choice = (b, wall_hit, wps)

        return best_choice if best_choice else (top3[0][1], None, [(top3[0][2], top3[0][3])])

    def pick_wall_breaker_target(
        self, u: Dict[str, Any], buildings: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """
        Real Super Wall Breaker AI: targets the nearest intact wall that encloses/protects
        an alive building (within 4.5 tiles of a building, ignoring isolated stray wall stubs).
        """
        if not self.wall_map:
            return None
        ux, uy = u["x"], u["y"]
        alive_b = [b for b in buildings if b["hp"] > 0 and not b.get("is_hidden_now", False)]
        if not alive_b:
            return None

        best_w = None
        best_d = 1e9
        for (wx, wy), w in self.wall_map.items():
            d = math.hypot(wx + 0.5 - ux, wy + 0.5 - uy)
            if d >= best_d or d > 18.0:
                continue
            # Check if wall protects a nearby alive building
            protects_bldg = any(
                math.hypot(b["cx"] - (wx + 0.5), b["cy"] - (wy + 0.5)) <= 5.0
                for b in alive_b
            )
            if protects_bldg:
                best_d = d
                best_w = w
        return best_w
