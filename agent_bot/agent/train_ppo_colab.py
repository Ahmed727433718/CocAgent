"""
Stage 2: Clipped PPO Reinforcement Learning Trainer on coc_th19_sim_v3 (Colab Pro GPU + Parallel CPU Workers).
Loads optional BC checkpoint (checkpoints/bc_pretrained.pt), trains across all 4 TH19 base styles
and user-selected difficulty curriculum (no_modifiers -> esports), and optionally uploads to Hugging Face Hub!

Usage on Colab Pro:
  PYTHONPATH=/content/coc_sim_v3:. python3 agent/train_ppo_colab.py \
      --bc-weights checkpoints/bc_pretrained.pt \
      --difficulties no_modifiers,legend_3,legend_1,esports \
      --iterations 200 --batch-battles 32 --workers 4
"""
import argparse, os, random, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import torch.nn as nn
from agent.policy_net import TH19SuperBowlerNet
from agent.action_codec import decode_action, difficulty_to_onehot


def _sim_worker(task):
    """Runs one full TH19 3D battle inside coc_th19_sim_v3 in a separate CPU process."""
    seed, style, difficulty, guardian, raw_action = task
    from sim_core.rl_env import TH19AttackEnv
    env = TH19AttackEnv(army_name="super_bowler_qc_recall", difficulty=difficulty, guardian=guardian, dt=0.2)
    env.reset(seed=seed, style=style, difficulty=difficulty, guardian=guardian)
    params = decode_action(raw_action)
    reward, info = env.evaluate_plan(
        qc_angle_deg=params["qc_angle_deg"],
        push_angle_deg=params["push_angle_deg"],
        funnel_offset_rad=params["funnel_offset_rad"],
        recall_t=params["recall_t"],
        tome_t=params["tome_t"],
        record_replay=False,
    )
    return reward, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc-weights", default="", help="Optional path to checkpoints/bc_pretrained.pt")
    ap.add_argument("--difficulties", default="no_modifiers,legend_3,legend_2,legend_1,esports")
    ap.add_argument("--iterations", type=int, default=150)
    ap.add_argument("--batch-battles", type=int, default=24)
    ap.add_argument("--ppo-epochs", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="checkpoints/agent_best.pt")
    ap.add_argument("--hf-repo", default="", help="Optional Hugging Face Hub repo_id to auto-upload best weights")
    args = ap.parse_args()

    from sim_core.rl_env import TH19AttackEnv

    diffs = [d.strip() for d in args.difficulties.split(",") if d.strip()]
    styles = ["diamond", "anti_3", "box", "ring"]
    guardians = ["Smasher", "Logger", "Longshot"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TH19SuperBowlerNet().to(device)
    if args.bc_weights and os.path.exists(args.bc_weights):
        ckpt = torch.load(args.bc_weights, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print(f"Loaded BC pre-trained weights from {args.bc_weights}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_reward = -1e9
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    obs_env = TH19AttackEnv(dt=0.2)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for it in range(1, args.iterations + 1):
            t0 = time.time()
            grids, d_vecs, tasks = [], [], []
            for b in range(args.batch_battles):
                seed = random.randint(1, 500000)
                style = random.choice(styles)
                diff = random.choice(diffs)
                guard = random.choice(guardians)
                obs_env.reset(seed=seed, style=style, difficulty=diff, guardian=guard)
                grids.append(obs_env.get_spatial_tensor())
                d_vecs.append(difficulty_to_onehot(diff))
                tasks.append((seed, style, diff, guard))

            X_t = torch.from_numpy(np.asarray(grids, dtype=np.float32)).to(device)
            D_t = torch.from_numpy(np.asarray(d_vecs, dtype=np.float32)).to(device)

            model.eval()
            with torch.no_grad():
                actions_t, old_logp_t, values_t = model.sample_action(X_t, D_t, deterministic=False)
            actions_np = actions_t.cpu().numpy()

            # Parallel battle rollout across CPU workers!
            sim_jobs = [(*tasks[i], actions_np[i]) for i in range(args.batch_battles)]
            results = list(pool.map(_sim_worker, sim_jobs))
            rewards = np.array([r[0] for r in results], dtype=np.float32)
            avg_pct = float(np.mean([r[1]["destruction_pct"] for r in results]))
            avg_stars = float(np.mean([r[1]["stars"] for r in results]))

            R_t = torch.from_numpy(rewards).to(device)
            adv_t = R_t - values_t.squeeze(-1).detach()
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

            # Clipped PPO Update
            model.train()
            for _ in range(args.ppo_epochs):
                new_logp, entropy, new_val = model.evaluate_actions(X_t, D_t, actions_t)
                ratio = torch.exp(new_logp - old_logp_t.detach())
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_t
                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = nn.functional.mse_loss(new_val, R_t)
                loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

            mean_r = float(rewards.mean())
            print(f"Iter {it:3d}/{args.iterations} | Reward: {mean_r:6.1f} | Avg Dest: {avg_pct:5.1f}% | Avg Stars: {avg_stars:.2f} | {time.time()-t0:.1f}s")

            if mean_r > best_reward:
                best_reward = mean_r
                torch.save({"model_state": model.state_dict(), "best_reward": best_reward, "iter": it}, args.out)
                if args.hf_repo:
                    try:
                        from huggingface_hub import HfApi
                        HfApi().upload_file(path_or_fileobj=args.out, path_in_repo="agent_best.pt", repo_id=args.hf_repo)
                    except Exception as e:
                        print("  [HF upload skipped]:", e)


if __name__ == "__main__":
    main()
