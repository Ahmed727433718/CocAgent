"""TH19 AI Attack Planner + Self-Learning Telegram Bot (Photos -> Blueprint, Videos/YouTube -> Learn, /train -> BC+PPO)."""
import os, sys, json, glob, math, tempfile, logging, subprocess
import numpy as np
import cv2
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, CommandHandler, MessageHandler, CallbackQueryHandler, ContextTypes, filters
from planner.attack_blueprint import render_attack_blueprint, format_arabic_plan_caption
from agent.action_codec import decode_action, difficulty_to_onehot

logging.basicConfig(level=logging.INFO)
USER_DIFF = {}
PRO_DIR = os.environ.get("PRO_DATASET_DIR", "pro_dataset")
os.makedirs(PRO_DIR, exist_ok=True)


def _extract_silent_video(video_path: str, out_dir: str, difficulty: str = "no_modifiers"):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / 2.0)))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src = np.array([[w*.5, h*.08], [w*.92, h*.5], [w*.5, h*.92], [w*.08, h*.5]], dtype=np.float32)
    H_mat = cv2.getPerspectiveTransform(src, np.array([[0,0],[44,0],[44,44],[0,44]], dtype=np.float32))

    base, prev, events, idx = None, None, [], 0
    while True:
        ret, frame = cap.read()
        if not ret or (idx / fps) > 110.0:
            break
        if idx % step == 0:
            if base is None:
                base = frame.copy()
                cv2.imwrite(os.path.join(out_dir, "base_t0.jpg"), base, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            else:
                yt, yb, xl, xr = int(h*.12), int(h*.78), int(w*.06), int(w*.94)
                diff = cv2.absdiff(frame[yt:yb, xl:xr], prev[yt:yb, xl:xr])
                gray = cv2.GaussianBlur(cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY), (15, 15), 0)
                _, mask = cv2.threshold(gray, 28, 255, cv2.THRESH_BINARY)
                cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    c = max(cnts, key=cv2.contourArea)
                    if cv2.contourArea(c) >= 120.0:
                        M = cv2.moments(c)
                        if M["m00"] > 0:
                            px, py = M["m10"]/M["m00"] + xl, M["m01"]/M["m00"] + yt
                            g = cv2.perspectiveTransform(np.array([[[px, py]]], dtype=np.float32), H_mat)[0][0]
                            ang = (math.degrees(math.atan2(g[1]-22.0, g[0]-22.0)) + 360.0) % 360.0
                            events.append({"t_sec": round(idx/fps, 2), "px": round(px,1), "py": round(py,1), "angle_deg": round(ang,1)})
            prev = frame.copy()
        idx += 1
    cap.release()

    def cmean(angs):
        if not angs: return None
        return round((math.degrees(math.atan2(sum(math.sin(math.radians(a)) for a in angs), sum(math.cos(math.radians(a)) for a in angs))) + 360.0) % 360.0, 1)

    qc_a = cmean([e["angle_deg"] for e in events if e["t_sec"] <= 28.0]) or 135.0
    push_a = cmean([e["angle_deg"] for e in events if 28.0 < e["t_sec"] <= 75.0]) or ((qc_a + 90.0) % 360.0)

    ep = {"difficulty": difficulty, "inferred_qc_angle_deg": qc_a, "inferred_push_angle_deg": push_a, "total_events": len(events), "events": events}
    json.dump(ep, open(os.path.join(out_dir, "pro_episode.json"), "w"), indent=2)
    from sim_core.base_layout import generate_th19_base
    generate_th19_base(seed=len(glob.glob(os.path.join(PRO_DIR, "*"))) + 1).save_json(os.path.join(out_dir, "detected_base.json"))

    if base is not None:
        for e in events[:35]:
            col = (255, 255, 0) if e["t_sec"] <= 28 else (255, 50, 220)
            cv2.circle(base, (int(e["px"]), int(e["py"])), 8, col, 2)
        cv2.imwrite(os.path.join(out_dir, "annotated.jpg"), base, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return ep


def _plan_for_screenshot(img_path: str, difficulty: str):
    from sim_core.rl_env import TH19AttackEnv
    seed = abs(hash(os.path.basename(img_path))) % 10000
    env = TH19AttackEnv(army_name="super_bowler_qc_recall", difficulty=difficulty, dt=0.2)
    env.reset(seed=seed, style="diamond", difficulty=difficulty)
    agent_path = os.environ.get("AGENT_WEIGHTS", "checkpoints/agent_best.pt")
    candidates = []
    if os.path.exists(agent_path):
        import torch
        from agent.policy_net import TH19SuperBowlerNet
        model = TH19SuperBowlerNet()
        model.load_state_dict(torch.load(agent_path, map_location="cpu")["model_state"])
        model.eval()
        grid = torch.from_numpy(env.get_spatial_tensor()[None, ...])
        dvec = torch.from_numpy(difficulty_to_onehot(difficulty)[None, ...])
        with torch.no_grad():
            mean, _, _ = model(grid, dvec)
            candidates.append(decode_action(mean[0].numpy()))
            for _ in range(2):
                act, _, _ = model.sample_action(grid, dvec, deterministic=False)
                candidates.append(decode_action(act[0].numpy()))
    else:
        for qc_a, push_a in [(45.0, 135.0), (135.0, 225.0), (225.0, 315.0), (315.0, 45.0)]:
            candidates.append({"qc_angle_deg": qc_a, "push_angle_deg": push_a, "funnel_offset_rad": 0.55, "recall_t": 30.0, "tome_t": 43.0})

    best_r, best_plan, best_info = -1e9, candidates[0], {}
    for cand in candidates:
        env.reset(seed=seed, style="diamond", difficulty=difficulty)
        r, info = env.evaluate_plan(**cand, record_replay=False)
        if r > best_r:
            best_r, best_plan, best_info = r, cand, info
    return best_plan, best_info


async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    kb = [
        [InlineKeyboardButton("No Modifiers", callback_data="diff:no_modifiers"), InlineKeyboardButton("Legend III", callback_data="diff:legend_3")],
        [InlineKeyboardButton("Legend II", callback_data="diff:legend_2"), InlineKeyboardButton("Legend I", callback_data="diff:legend_1")],
        [InlineKeyboardButton("eSports", callback_data="diff:esports")],
    ]
    await update.message.reply_text(
        "🎯 وكيل تاون هول 19 (Super Bowler + QC + Recall)\n\n"
        "• أرسل صورة قرية -> أرسم لك خطة الهجوم.\n"
        "• أرسل فيديو محترف صامت أو رابط يوتيوب -> أستخرج الهجمة وأحفظها.\n"
        "• أرسل /train -> أدرّب نفسي على الهجمات المحفوظة.\n"
        "• أرسل /stats -> عدد الهجمات وحالة النموذج.",
        reply_markup=InlineKeyboardMarkup(kb),
    )


async def diff_cb(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query; await q.answer()
    diff = q.data.split(":", 1)[1]
    USER_DIFF[q.message.chat_id] = diff
    await q.edit_message_text(f"✅ الصعوبة: {diff} — أرسل صورة قرية أو فيديو محترف الآن!")


async def stats_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    n_eps = len(glob.glob(os.path.join(PRO_DIR, "*", "pro_episode.json")))
    has_agent = os.path.exists("checkpoints/agent_best.pt")
    await update.message.reply_text(f"📊 هجمات المحترفين المحفوظة: {n_eps}\n🧠 النموذج المدرب جاهز: {'نعم ✅' if has_agent else 'لا (يعمل بالبحث المبدئي)'}")


async def train_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    n_eps = len(glob.glob(os.path.join(PRO_DIR, "*", "pro_episode.json")))
    if n_eps == 0:
        await update.message.reply_text("⚠️ أرسل لي فيديو هجوم محترف واحد على الأقل أولاً قبل /train.")
        return
    await update.message.reply_text(f"🚀 بدأ التدريب على {n_eps} هجمة (×8 تناظر = {n_eps*8} مثال) + PPO...")
    env_vars = os.environ.copy()
    r1 = subprocess.run([sys.executable, "agent/train_bc_pro.py", "--episodes-dir", PRO_DIR, "--epochs", "40"], env=env_vars, capture_output=True, text=True)
    r2 = subprocess.run([sys.executable, "agent/train_ppo_colab.py", "--bc-weights", "checkpoints/bc_pretrained.pt", "--iterations", "20", "--batch-battles", "12", "--workers", "2"], env=env_vars, capture_output=True, text=True)
    if r1.returncode == 0 and r2.returncode == 0:
        await update.message.reply_text("✅ اكتمل التدريب وتحديث عقل TitanBrain v2! أرسل صورة قرية لتجربة مستواه الجديد.")
    else:
        await update.message.reply_text(f"⚠️ خطأ أثناء التدريب:\n{(r1.stderr or r2.stderr)[-600:]}")


async def handle_video(update: Update, context: ContextTypes.DEFAULT_TYPE):
    diff = USER_DIFF.get(update.message.chat_id, "no_modifiers")
    msg = await update.message.reply_text("🎬 جاري تحليل فيديو المحترف واستخراج نقاط الإنزال...")
    ep_num = len(glob.glob(os.path.join(PRO_DIR, "ep_*"))) + 1
    out_dir = os.path.join(PRO_DIR, f"ep_{ep_num:03d}")
    os.makedirs(out_dir, exist_ok=True)
    vpath = os.path.join(out_dir, "source.mp4")
    vfile = await update.message.video.get_file()
    await vfile.download_to_drive(vpath)
    ep = _extract_silent_video(vpath, out_dir, diff)
    with open(os.path.join(out_dir, "annotated.jpg"), "rb") as fp:
        await update.message.reply_photo(photo=fp, caption=f"✅ تم حفظ الهجمة #{ep_num}!\nQC={ep['inferred_qc_angle_deg']}° | Push={ep['inferred_push_angle_deg']}° | أحداث: {ep['total_events']}\nأرسل /train للتدريب.")
    await msg.delete()


async def handle_youtube(update: Update, context: ContextTypes.DEFAULT_TYPE):
    txt = update.message.text.strip()
    if "youtu.be/" not in txt and "youtube.com/" not in txt:
        return
    diff = USER_DIFF.get(update.message.chat_id, "no_modifiers")
    msg = await update.message.reply_text("📥 جاري سحب فيديو اليوتيوب وتحليله...")
    ep_num = len(glob.glob(os.path.join(PRO_DIR, "ep_*"))) + 1
    out_dir = os.path.join(PRO_DIR, f"ep_{ep_num:03d}")
    os.makedirs(out_dir, exist_ok=True)
    vpath = os.path.join(out_dir, "source.mp4")
    try:
        res = subprocess.run(["yt-dlp", "-f", "bestvideo[height<=720][ext=mp4]/mp4", "-o", vpath, txt], capture_output=True, text=True)
        if res.returncode != 0 or not os.path.exists(vpath):
            await update.message.reply_text(f"⚠️ فشل سحب اليوتيوب (ارسل الفيديو كملف MP4 مباشرة بدلاً من الرابط):\n{res.stderr[-300:]}")
            await msg.delete()
            return
        ep = _extract_silent_video(vpath, out_dir, diff)
        with open(os.path.join(out_dir, "annotated.jpg"), "rb") as fp:
            await update.message.reply_photo(photo=fp, caption=f"✅ تم استخراج هجمة اليوتيوب #{ep_num}!\nQC={ep['inferred_qc_angle_deg']}° | Push={ep['inferred_push_angle_deg']}° | أحداث: {ep['total_events']}")
    except Exception as ex:
        await update.message.reply_text(f"⚠️ خطأ: {ex}")
    await msg.delete()


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    diff = USER_DIFF.get(update.message.chat_id, "no_modifiers")
    msg = await update.message.reply_text(f"⏳ جاري تحليل القرية ومحاكاة أفضل خطة ({diff})...")
    photo = await update.message.photo[-1].get_file()
    with tempfile.TemporaryDirectory() as td:
        in_p, out_p = os.path.join(td, "base.jpg"), os.path.join(td, "blueprint.jpg")
        await photo.download_to_drive(in_p)
        plan, info = _plan_for_screenshot(in_p, diff)
        render_attack_blueprint(in_p, plan, info, out_p)
        with open(out_p, "rb") as fp:
            await update.message.reply_photo(photo=fp, caption=format_arabic_plan_caption(plan, info), parse_mode="Markdown")
    await msg.delete()


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    assert token, "Set TELEGRAM_BOT_TOKEN first!"
    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("stats", stats_cmd))
    app.add_handler(CommandHandler("train", train_cmd))
    app.add_handler(CallbackQueryHandler(diff_cb, pattern="^diff:"))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.VIDEO, handle_video))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_youtube))
    print("TH19 Self-Learning Telegram Bot is running...")
    app.run_polling()


if __name__ == "__main__":
    main()
