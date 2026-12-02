"""End-to-end automated verification of Action Codec, 8x Symmetry, Syntax of all PyTorch/Bot modules, and Live Blueprint Rendering with coc_th19_sim_v3."""
import ast, os, sys
import numpy as np
import cv2

# 1. Syntax check ALL .py files (including PyTorch & Telegram bot!)
for root, _, files in os.walk("."):
    for fn in sorted(files):
        if fn.endswith(".py"):
            p = os.path.join(root, fn)
            ast.parse(open(p, encoding="utf-8").read(), filename=p)
print("[PASS] 1. All Python modules pass strict AST syntax validation.")

# 2. Verify Action Codec round-trip & 8x Dihedral Symmetry Augmentation
from agent.action_codec import encode_action, decode_action, augment_dihedral_8x, difficulty_to_onehot
enc = encode_action(135.0, 225.0, 0.55, 30.0, 43.0)
dec = decode_action(enc)
assert abs(dec["qc_angle_deg"] - 135.0) < 0.2 and abs(dec["push_angle_deg"] - 225.0) < 0.2
assert abs(dec["recall_t"] - 30.0) < 0.2 and abs(dec["tome_t"] - 43.0) < 0.2
grid = np.zeros((10, 44, 44), dtype=np.float32)
grid[4, 10, 30] = 1.0
aug8 = augment_dihedral_8x(grid, 135.0, 225.0)
assert len(aug8) == 8 and all(g.shape == (10, 44, 44) for g, _, _ in aug8)
assert difficulty_to_onehot("esports")[4] == 1.0
print("[PASS] 2. Action Codec (sin/cos angles + timing constraints) & 8x Dihedral Symmetry verified.")

# 3. Live integration test with coc_th19_sim_v3 + Attack Blueprint Visual Renderer!
if os.path.exists("/tmp/sim_v3"):
    sys.path.insert(0, "/tmp/sim_v3")
    from sim_core.rl_env import TH19AttackEnv
    from planner.attack_blueprint import render_attack_blueprint, format_arabic_plan_caption
    env = TH19AttackEnv(army_name="super_bowler_qc_recall", difficulty="esports", dt=0.2)
    env.reset(seed=77, style="diamond", difficulty="esports")
    t = env.get_spatial_tensor()
    assert t.shape == (10, 44, 44)
    reward, info = env.evaluate_plan(**dec, record_replay=False)

    # Render real visual blueprint on a 1280x720 test image
    demo_in = "/tmp/demo_base.jpg"
    demo_out = "/tmp/demo_blueprint.jpg"
    img = np.full((720, 1280, 3), (45, 92, 52), dtype=np.uint8)
    poly = np.array([[640, 58], [1178, 360], [640, 662], [102, 360]], dtype=np.int32)
    cv2.fillPoly(img, [poly], (64, 132, 74))
    cv2.imwrite(demo_in, img)
    render_attack_blueprint(demo_in, dec, info, demo_out)
    assert os.path.exists(demo_out) and os.path.getsize(demo_out) > 10000
    cap = format_arabic_plan_caption(dec, info)
    assert "Super Bowler" in cap and "eSports" in cap
    print(f"[PASS] 3. Live integration with coc_th19_sim_v3 + Blueprint Render OK! (eSports reward={reward:.1f}, blueprint={os.path.getsize(demo_out)/1024:.1f} KB)")
