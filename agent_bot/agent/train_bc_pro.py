"""
Stage 1: Behavioral Cloning Pre-Trainer from 30+ Silent Pro Replays.
Reads extracted episodes (pro_episode.json + detected_base.json), applies 8x Dihedral Symmetry Augmentation
(turning 30 pro attacks into 240 exact training pairs!), and pre-trains TH19SuperBowlerNet on Colab Pro GPU.

Usage on Colab Pro:
  python3 agent/train_bc_pro.py --episodes-dir ./pro_dataset --epochs 80 --out checkpoints/bc_pretrained.pt
"""
import argparse, glob, json, os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from agent.policy_net import TH19SuperBowlerNet
from agent.action_codec import encode_action, difficulty_to_onehot, augment_dihedral_8x

HIGH_VAL = {"Town Hall 19", "Monolith", "Spiky Tower", "Firecracker Tower", "Spell Tower", "Revenge Tower", "Firespitter"}


def layout_json_to_tensor(layout: dict) -> np.ndarray:
    """Convert YOLO-detected 44x44 base JSON into the exact (10, 44, 44) CNN tensor expected by sim_v3."""
    grid = np.zeros((10, 44, 44), dtype=np.float32)
    for b in layout.get("buildings", []):
        x0, y0 = max(0, int(b["x"])), max(0, int(b["y"]))
        x1, y1 = min(44, x0 + int(b.get("w", 3))), min(44, y0 + int(b.get("h", 3)))
        btype = b["type"]
        grid[1, y0:y1, x0:x1] = 1.0 if btype == "Town Hall 19" else 0.5
        if btype not in ("Army Camp", "Gold Storage", "Gold Mine", "Clan Castle", "Town Hall 19"):
            grid[0, y0:y1, x0:x1] = 0.7
        if btype == "Air Defense":
            grid[3, y0:y1, x0:x1] = 1.0
        if btype in HIGH_VAL:
            grid[4, y0:y1, x0:x1] = 1.0
    for w in layout.get("walls", []):
        wx, wy = int(w["x"] if isinstance(w, dict) else w[0]), int(w["y"] if isinstance(w, dict) else w[1])
        if 0 <= wx < 44 and 0 <= wy < 44:
            grid[2, wy, wx] = 1.0
    return grid


def load_pro_dataset(episodes_dir: str):
    grids, diffs, actions = [], [], []
    ep_files = sorted(glob.glob(os.path.join(episodes_dir, "**", "pro_episode.json"), recursive=True))
    for ep_path in ep_files:
        ep = json.load(open(ep_path, encoding="utf-8"))
        qc_a = ep.get("inferred_qc_angle_deg")
        push_a = ep.get("inferred_push_angle_deg")
        if qc_a is None or push_a is None:
            continue
        base_json = os.path.join(os.path.dirname(ep_path), "detected_base.json")
        if not os.path.exists(base_json):
            continue
        layout = json.load(open(base_json, encoding="utf-8"))
        grid = layout_json_to_tensor(layout)
        diff_vec = difficulty_to_onehot(ep.get("difficulty", "no_modifiers"))
        funnel = float(ep.get("funnel_offset_rad", 0.55))
        recall_t = float(ep.get("recall_t", 30.0))
        tome_t = float(ep.get("tome_t", 43.0))

        # 8x Dihedral Symmetry Augmentation (30 pro replays -> 240 exact examples!)
        for aug_grid, aug_qc, aug_push in augment_dihedral_8x(grid, qc_a, push_a):
            grids.append(aug_grid)
            diffs.append(diff_vec)
            actions.append(encode_action(aug_qc, aug_push, funnel, recall_t, tome_t))

    return np.asarray(grids, dtype=np.float32), np.asarray(diffs, dtype=np.float32), np.asarray(actions, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes-dir", required=True, help="Directory containing pro_episode.json + detected_base.json folders")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="checkpoints/bc_pretrained.pt")
    args = ap.parse_args()

    X, D, Y = load_pro_dataset(args.episodes_dir)
    assert len(X) > 0, f"No valid (pro_episode.json + detected_base.json) pairs found in {args.episodes_dir}"
    print(f"Loaded {len(X)} augmented pro training samples ({len(X)//8} unique pro attacks x 8 symmetries)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TH19SuperBowlerNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()

    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(D), torch.from_numpy(Y))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, bd, by in dl:
            bx, bd, by = bx.to(device), bd.to(device), by.to(device)
            mean, _, _ = model(bx, bd)
            loss = loss_fn(mean, by)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item() * len(bx)
        if epoch % 10 == 0 or epoch == 1:
            print(f"BC Epoch {epoch:3d}/{args.epochs} | Loss: {total_loss / len(X):.4f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"model_state": model.state_dict(), "stage": "behavioral_cloning"}, args.out)
    print(f"Saved BC checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
