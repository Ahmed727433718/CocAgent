# CoC TH19 AI Agent — Section 2 (v3.0: True-CoC Physics & AI Engine)

النسخة المطوّرة بالكامل (**v3.0**) من محاكي قتال **تاون هول 19** ثلاثي الأبعاد (`44×44` + حافة إنزال `2` مربع)، مُعاد بناؤها من الجذور لتطابق **سيكولوجية (ذكاء القوات والدفاعات)** و**فيزيائية** لعبة Clash of Clans الحقيقية، ومجهّزة لتدريب وكلاء التعلم المعزز (PPO / PyTorch CNN-ResNet) على **Google Colab Pro** أو **Termux**.

## What's New in v3.0 (100x Realism Upgrade)
1. **Real Wall Physics & Rule-of-3 + Wall-Weighted A* (`sim_core/pathfinding.py`)**:
   - Ground troops no longer walk through walls; they compute exact **Rule of 3** (top-3 Euclidean inner-hitbox candidates) and pick the lowest wall-weighted A* path cost.
   - **Super Wall Breakers** target compartment-enclosing walls and open `2.0`-tile splash breaches (on contact OR death).
   - **Root Riders** crush walls on contact; **Jump Spell** & **Heroic Torch** grant free wall traversal.
2. **Authentic CoC Psychology (AI State Machine)**:
   - **Target Locking** on both attacking units and defenses (tanking actually works!).
   - **Defensive Aggro**: Non-defense-targeting troops drop buildings to fight nearby **4 Defending Heroes**, **Clan Castle Troops**, **Defending Guardian**, and **Skeleton Traps**.
   - **Grand Warden Follow-the-Pack AI**, **Life Aura (+HP)**, and **Aura-Scoped Eternal Tome (9.5 tiles)**.
   - **Healer Target-Locking + 1.5-Tile Splash Healing** with exact `HEALER_STACK_CURVE` and `0.5x` Hero penalty.
3. **Full TH19 Special Defenses & Physics (`dt = 0.1s`, configurable to `0.064s`)**:
   - **Hidden Teslas** stay underground until `6.0`-tile proximity or `51%` destruction.
   - **Spell Tower (Rage)** triggers `+60%` defense DPS aura; **Single-Target Inferno** ramps `1x → 3.5x → 14x` (reset by Freeze/Invis).
   - **Monolith** (`+14%` max HP/shot), **Spiky Tower** (`9%` max HP retaliation), **Ricochet Cannon** bounce, **Firecracker / Firespitter** directional cones, **Super Wizard Tower** 10-target chain lightning, **Revenge Tower** destruction scaling, **Mortar** blind-spot + shell flight time, **Bomb Tower** death bomb, **Air Sweeper** directional pushback, **Builder's Hut** active repair (`85 HPS`), **Tornado Trap** spinning vortex, **Ice Golem** death freeze nova, **Yeti** Yetimites, **Overgrowth** damage immunity, **Poison** slow + DoT, **Invisibility** hiding both troops & buildings.
4. **PyTorch / PPO Ready RL Environment (`sim_core/rl_env.py`)**:
   - `get_spatial_tensor()` returns a `(10, 44, 44)` `float32` multi-channel grid ready for CNN/ResNet policies.
   - Parameterized macro-actions (`qc_angle_deg`, `push_angle_deg`, `funnel_offset_rad`, `recall_t`, `tome_t`) + shaped reward function.

## Quick Start (Termux & Google Colab)
```bash
unzip coc_th19_sim_v3.zip -d coc_sim_v3
cd coc_sim_v3
python3 tests/test_physics.py
python3 -c "from sim_core.rl_env import TH19AttackEnv; env=TH19AttackEnv('super_bowler_qc_recall','esports'); env.reset(2026,'ring'); print(env.get_spatial_tensor().shape, env.evaluate_plan(135, 225))"
```
