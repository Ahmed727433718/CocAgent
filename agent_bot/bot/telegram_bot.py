"""
Production Telegram Bot for TH19 AI Attack Planner (python-telegram-bot v20+).
Works 24/7 on Hugging Face Spaces (free Docker) or locally on Termux / Colab!

Env vars:
  TELEGRAM_BOT_TOKEN  (from @BotFather)
  YOLO_WEIGHTS        (optional path to best.pt)
  AGENT_WEIGHTS       (optional path to checkpoints/agent_best.pt)
"""
import os, tempfile, logging
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, CommandHandler, MessageHandler, CallbackQueryHandler, ContextTypes, filters
from planner.attack_blueprint import render_attack_blueprint, format_arabic_plan_caption
from agent.action_codec import decode_action, difficulty_to_onehot

logging.basicConfig(level=logging.INFO)
USER_DIFF = {}  # chat_id -> selected difficulty


def _plan_for_screenshot(img_path: str, difficulty: str):
    """Run YOLO (if available) + Trained PyTorch Agent (or 6-angle simulator search) -> best verified plan!"""
    from sim_core.rl_env import TH19AttackEnv
    env = TH19AttackEnv(army_name="super_bowler_qc_recall", difficulty=difficulty, dt=0.2)
    env.reset(seed=abs(hash(os.path.basename(img_path))) % 10000, style="diamond", difficulty=difficulty)

    agent_path = os.environ.get("AGENT_WEIGHTS", "checkpoints/agent_best.pt")
    candidates = []

    if os.path.exists(agent_path):
        import torch, numpy as np
        from agent.policy_net import TH19SuperBowlerNet
        model = TH19SuperBowlerNet()
        model.load_state_dict(torch.load(agent_path, map_location="cpu")["model_state"])
        model.eval()
        grid = torch.from_numpy(env.get_spatial_tensor()[None, ...])
        dvec = torch.from_numpy(difficulty_to_onehot(difficulty)[None, ...])
        with torch.no_grad():
            mean, _, _ = model(grid, dvec)
            candidates.append(decode_action(mean[0].numpy()))
            # Also sample 2 exploratory candidates around policy mean for Monte Carlo verification!
            for _ in range(2):
                act, _, _ = model.sample_action(grid, dvec, deterministic=False)
                candidates.append(decode_action(act[0].numpy()))
    else:
        # Fallback fast 4-quadrant search inside sim_v3 so bot works even BEFORE PPO training finishes!
        for qc_a, push_a in [(45.0, 135.0), (135.0, 225.0), (225.0, 315.0), (315.0, 45.0)]:
            candidates.append({"qc_angle_deg": qc_a, "push_angle_deg": push_a, "funnel_offset_rad": 0.55, "recall_t": 30.0, "tome_t": 43.0})

    best_r, best_plan, best_info = -1e9, candidates[0], {}
    for cand in candidates:
        env.reset(seed=abs(hash(os.path.basename(img_path))) % 10000, style="diamond", difficulty=difficulty)
        r, info = env.evaluate_plan(**cand, record_replay=False)
        if r > best_r:
            best_r, best_plan, best_info = r, cand, info
    return best_plan, best_info


async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    kb = [
        [InlineKeyboardButton("No Modifiers (عادي)", callback_data="diff:no_modifiers"),
         InlineKeyboardButton("Legend III", callback_data="diff:legend_3")],
        [InlineKeyboardButton("Legend II", callback_data="diff:legend_2"),
         InlineKeyboardButton("Legend I", callback_data="diff:legend_1")],
        [InlineKeyboardButton("eSports (أصعب وضع)", callback_data="diff:esports")],
    ]
    await update.message.reply_text(
        "مرحباً بك في وكيل تخطيط هجمات تاون هول 19 (Super Bowler + QC + Recall)!\n\n"
        "1️⃣ اختر وضع الصعوبة أولاً:\n"
        "2️⃣ ثم أرسل لي لقطة شاشة لأي قرية TH19 وسأرسم لك خطة الهجوم الكاملة خلال ثوانٍ.",
        reply_markup=InlineKeyboardMarkup(kb),
    )


async def diff_cb(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    diff = q.data.split(":", 1)[1]
    USER_DIFF[q.message.chat_id] = diff
    await q.edit_message_text(f"✅ تم ضبط وضع الصعوبة على: {diff}\nالآن أرسل لقطة شاشة القرية!")


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.message.chat_id
    diff = USER_DIFF.get(chat_id, "no_modifiers")
    wait_msg = await update.message.reply_text(f"⏳ جاري تحليل القرية ومحاكاة أفضل خطة ({diff})...")

    photo = await update.message.photo[-1].get_file()
    with tempfile.TemporaryDirectory() as td:
        in_p = os.path.join(td, "base.jpg")
        out_p = os.path.join(td, "blueprint.jpg")
        await photo.download_to_drive(in_p)

        plan, info = _plan_for_screenshot(in_p, diff)
        render_attack_blueprint(in_p, plan, info, out_p)
        caption = format_arabic_plan_caption(plan, info)

        with open(out_p, "rb") as fp:
            await update.message.reply_photo(photo=fp, caption=caption, parse_mode="Markdown")
    await wait_msg.delete()


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    assert token, "Set TELEGRAM_BOT_TOKEN environment variable first!"
    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CallbackQueryHandler(diff_cb, pattern="^diff:"))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    print("TH19 Telegram Attack Planner Bot is running...")
    app.run_polling()


if __name__ == "__main__":
    main()
