"""
Gym-style Reinforcement Learning Environment for TH19 AI Attack Agent — v3.0 (PyTorch / PPO / Colab Pro Ready).
Provides:
  1) Backward-compatible evaluate_plan(qc_angle_deg, push_angle_deg)
  2) Rich Continuous Macro-Action evaluation (qc_angle, push_angle, funnel_offset, recall_t, tome_t)
  3) Spatial 10-channel (10, 44, 44) float32 tensor observation for PyTorch CNN/ResNet policies!
  4) Shaped reward function (stars + destruction % + TH kill + time bonus + hero survival)
"""
from typing import Dict, Any, Tuple, Optional
import math
from sim_core.base_layout import generate_th19_base
from sim_core.army_builder import PRESET_ARMIES
from sim_core.sim_engine_3d import BattleSim3D
from sim_core.th19_specs import PLAYFIELD_SIZE

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


class TH19AttackEnv:
    def __init__(
        self,
        army_name: str = "super_bowler_qc_recall",
        difficulty: str = "no_modifiers",
        guardian: str = "Smasher",
        cc_preset: str = "meta_ice_golem_sm",
        dt: float = 0.1,
    ):
        self.army = PRESET_ARMIES[army_name]
        self.difficulty = difficulty
        self.guardian = guardian
        self.cc_preset = cc_preset
        self.dt = dt
        self.base = None
        self.sim: Optional[BattleSim3D] = None

    def reset(
        self,
        seed: int = 0,
        style: str = "diamond",
        difficulty: Optional[str] = None,
        guardian: Optional[str] = None,
    ) -> Dict[str, Any]:
        if difficulty:
            self.difficulty = difficulty
        if guardian:
            self.guardian = guardian
        self.base = generate_th19_base(seed=seed, style=style)
        self.sim = BattleSim3D(
            self.base, self.army, difficulty=self.difficulty,
            guardian_type=self.guardian, cc_preset=self.cc_preset, dt=self.dt
        )
        return self.get_observation()

    def get_observation(self) -> Dict[str, Any]:
        return {
            "playfield": PLAYFIELD_SIZE,
            "difficulty": self.difficulty,
            "guardian": self.guardian,
            "buildings": [
                (b["type"], b["cx"], b["cy"], b["hp"] / b["max_hp"], b["is_defense"])
                for b in self.sim.buildings if b["hp"] > 0 and not b["is_hidden_now"]
            ],
            "walls_alive": sum(1 for w in self.sim.walls if w["hp"] > 0),
            "destruction_pct": self.sim.destruction_pct(),
            "stars": self.sim.stars(),
        }

    def get_spatial_tensor(self):
        """
        Returns a (10, 44, 44) float32 tensor ready for PyTorch CNN/ResNet policies:
          Ch0: Defense DPS density (normalized)
          Ch1: Building HP density (normalized)
          Ch2: Intact Wall mask
          Ch3: Air Defense threat map
          Ch4: Town Hall / Core high-value mask (Monolith, Spiky, Firecracker, Spell Tower)
          Ch5: Defending Heroes & Guardian positions
          Ch6: Attacking Ground Units density
          Ch7: Attacking Air Units density
          Ch8: Active Spells mask
          Ch9: Destroyed Rubble mask
        """
        if not HAS_NUMPY:
            raise RuntimeError("NumPy is required for get_spatial_tensor()")
        grid = np.zeros((10, PLAYFIELD_SIZE, PLAYFIELD_SIZE), dtype=np.float32)
        high_val = {"Town Hall 19", "Monolith", "Spiky Tower", "Firecracker Tower", "Spell Tower", "Revenge Tower", "Firespitter"}
        for b in self.sim.buildings:
            if b["is_hidden_now"]:
                continue
            x0, y0 = max(0, b["x"]), max(0, b["y"])
            x1, y1 = min(PLAYFIELD_SIZE, b["x"] + b["w"]), min(PLAYFIELD_SIZE, b["y"] + b["h"])
            if b["hp"] <= 0:
                grid[9, y0:y1, x0:x1] = 1.0
                continue
            grid[1, y0:y1, x0:x1] = min(1.0, b["hp"] / 11200.0)
            if b["is_defense"]:
                grid[0, y0:y1, x0:x1] = min(1.0, b["dps"] / 670.0)
            if b["type"] == "Air Defense":
                grid[3, y0:y1, x0:x1] = 1.0
            if b["type"] in high_val:
                grid[4, y0:y1, x0:x1] = 1.0
        for w in self.sim.walls:
            if w["hp"] > 0:
                grid[2, w["y"], w["x"]] = w["hp"] / w["max_hp"]
        for d in self.sim.defenders:
            if d["alive"]:
                gx, gy = int(min(PLAYFIELD_SIZE - 1, max(0, d["x"]))), int(min(PLAYFIELD_SIZE - 1, max(0, d["y"])))
                grid[5, gy, gx] = min(1.0, grid[5, gy, gx] + 0.5)
        for u in self.sim.units:
            if u["alive"]:
                gx, gy = int(min(PLAYFIELD_SIZE - 1, max(0, u["x"]))), int(min(PLAYFIELD_SIZE - 1, max(0, u["y"])))
                ch = 7 if u["air"] else 6
                grid[ch, gy, gx] = min(1.0, grid[ch, gy, gx] + 0.25)
        for sp in self.sim.active_spells:
            gx, gy = int(min(PLAYFIELD_SIZE - 1, max(0, sp["x"]))), int(min(PLAYFIELD_SIZE - 1, max(0, sp["y"])))
            grid[8, gy, gx] = 1.0
        return grid

    def _compute_shaped_reward(self, info: Dict[str, Any]) -> float:
        """Shaped RL reward: Stars + Destruction + Time Efficiency (if 3-star) + Hero Survival."""
        stars = info["stars"]
        pct = info["destruction_pct"]
        time_bonus = max(0.0, (180.0 - info["time_sec"]) * 0.25) if stars == 3 else 0.0
        hero_bonus = info.get("heroes_alive", 0) * 3.0
        wall_bonus = min(10.0, info.get("walls_broken", 0) * 0.5)
        return round(stars * 50.0 + pct + time_bonus + hero_bonus + wall_bonus, 2)

    def evaluate_plan(
        self,
        qc_angle_deg: float,
        push_angle_deg: float,
        funnel_offset_rad: float = 0.55,
        recall_t: float = 30.0,
        tome_t: float = 43.0,
        record_replay: bool = False,
    ) -> Tuple[float, Dict[str, Any]]:
        """Evaluate parameterized TH19 attack plan and return (shaped_reward, battle_info)."""
        info = self.sim.run_qc_recall_super_bowler(
            qc_angle_deg=qc_angle_deg,
            push_angle_deg=push_angle_deg,
            funnel_offset_rad=funnel_offset_rad,
            recall_t=recall_t,
            tome_t=tome_t,
            record_replay=record_replay,
        )
        return self._compute_shaped_reward(info), info
