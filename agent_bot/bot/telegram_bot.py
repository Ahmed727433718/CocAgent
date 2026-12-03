"""
SHAM AGENT v5.0 — Production Self-Healing TH19 Tactical AI Telegram Bot.
Combines ALL upgrades:
  - v5.0 Aspect-Ratio-Safe Vision + Fixed YOLO Spell Tower Rage x1.60 + TH19 Core Lock
  - v5.0 Zero-Gap Bilateral Funnel + Strict Inner Heroic Torch Optimizer + Healer Firespitter Physics
  - v5.0 Esports High-Contrast Blueprints + /debug YOLO Bounding-Box Inspector
  - v4.0 /train_pdf (up to 150 bases PDF/ZIP Self-Play Curriculum + 8x D4 Neural Training)
  - v5.0 Video Replay Extractor (saves lightweight JSON replays preserved forever in /export & /save)
  - v5.0 Persistent Difficulty, Debug Mode, and Full Custom Army/Equipment/Pets
"""
import os
import sys
import glob
import json
import time
import asyncio
import tempfile
import logging
import subprocess
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    ContextTypes,
    filters,
)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from bot.army_profile import (
    get_user_army,
    save_user_army,
    set_user_preset,
    set_user_difficulty,
    toggle_user_debug,
    apply_text_army_update,
    format_army_summary_ar,
)
from bot.memory_sync import export_memory_zip, push_memory_to_github
from vision.screenshot_base_analyzer import analyze_screenshot_base, render_yolo_debug_image
from planner.tactical_brain import compute_tactical_plan
from planner.attack_blueprint import render_attack_blueprint, format_arabic_plan_caption
from agent.pdf_selfplay_trainer import run_pdf_curriculum_training
from agent.video_replay_learner import extract_pro_replay_to_json

logging.basicConfig(format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO)
logger = logging.getLogger("TH19BotV5")

AWAITING_ARMY = set()
REPLAY_DIR = os.environ.get("PRO_REPLAY_DIR", "pro_replays")
os.makedirs(REPLAY_DIR, exist_ok=True)


def _army_keyboard(chat_id: int) -> InlineKeyboardMarkup:
    prof = get_user_army(chat_id)
    gw_eq = [e.lower() for e in prof.get("heroes", {}).get("Grand Warden", {}).get("equipment", [])]
    torch_on = any("torch" in e for e in gw_eq)
    torch_lbl = "🔥 Heroic Torch: مفعّل ✅" if torch_on else "🔥 Heroic Torch: متوقف ❌"
    siege = prof.get("siege", "Troop Launcher")

    return InlineKeyboardMarkup([
        [InlineKeyboardButton("⚡ Super Bowler + QC + Recall + Torch", callback_data="preset:sb_qc_recall_torch")],
        [InlineKeyboardButton("⚡ Super Bowler + RC Charge + Torch", callback_data="preset:sb_rc_charge_torch")],
        [InlineKeyboardButton("⚡ Super Bowler + Rage Gem (بدون Torch)", callback_data="preset:sb_classic_rage_gem")],
        [
            InlineKeyboardButton(torch_lbl, callback_data="toggle:torch"),
            InlineKeyboardButton(f"🚜 الحصار: {siege}", callback_data="cycle:siege"),
        ],
        [InlineKeyboardButton("✏️ إدخال جيشي بالكامل يدوياً (القوات/السحر/الملوك/الحيوانات)", callback_data="army:custom_input")],
    ])


async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    kb = [
        [
            InlineKeyboardButton("No Modifiers (عادي)", callback_data="diff:no_modifiers"),
            InlineKeyboardButton("Legend III", callback_data="diff:legend_3"),
        ],
        [
            InlineKeyboardButton("Legend II", callback_data="diff:legend_2"),
            InlineKeyboardButton("Legend I", callback_data="diff:legend_1"),
        ],
        [InlineKeyboardButton("eSports (أصعب وضع)", callback_data="diff:esports")],
        [
            InlineKeyboardButton("⚔️ جيشي (/army)", callback_data="army:open"),
            InlineKeyboardButton("📚 تدريب PDF (/train_pdf)", callback_data="help:pdf"),
        ],
    ]
    await update.message.reply_text(
        "🛡️ *وكيل التخطيط التكتيكي TH19 — الإصدار الاحترافي v5.0*\n\n"
        "• عيون `YOLO TH19` مُعايَرة للشاشات العريضة + كشف وضع برج الغضب (`×1.60`) وقفل التاون هول\n"
        "• هندسة `Funnel` محكمة بدون فجوات + فحص أمان المعالجات ضد الفايرسبيتر\n"
        "• محسّن `Heroic Torch` داخلي صارم (ممنوع على السور الخارجي نهائياً!)\n"
        "• تدريب ذاتي على ملف `PDF` (`/train_pdf`) + حفظ أبدي للذاكرة (`/export` و `/save`)\n"
        "• فحص عيون البوت بصرياً عبر `/debug`\n\n"
        "اختر الصعوبة ثم أرسل صورة قرية أو ملف PDF:",
        reply_markup=InlineKeyboardMarkup(kb),
        parse_mode="Markdown",
    )


async def debug_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    state = toggle_user_debug(update.effective_chat.id)
    await update.message.reply_text(
        f"🔍 وضع التشخيص (`/debug`): *{'مفعّل ✅' if state else 'متوقف ❌'}*\n"
        + ("عند إرسال أي صورة قرية، سأرسل لك أيضاً صورة مربعات `YOLO` الخضراء لترى بعينك كل دفاع قرأه البوت!" if state else "تم العودة لوضع التخطيط العادي."),
        parse_mode="Markdown",
    )


async def army_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    prof = get_user_army(chat_id)
    await update.message.reply_text(
        format_army_summary_ar(prof) + "\n\nاختر جيشاً جاهزاً أو عدّل جيشك بالكامل:",
        reply_markup=_army_keyboard(chat_id),
        parse_mode="Markdown",
    )


async def myarmy_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(format_army_summary_ar(get_user_army(update.effective_chat.id)), parse_mode="Markdown")


async def train_pdf_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    diff = get_user_army(update.effective_chat.id).get("difficulty", "legend_1")
    await update.message.reply_text(
        f"📚 *وضع التدريب الذاتي على ملفات التصاميم (`PDF` أو `ZIP`)*\n\n"
        f"• الصعوبة الحالية: *{diff}* (تُعدّل من `/start`)\n"
        f"• أرسل الآن ملف **`.pdf`** أو **`.zip`** (أقل من `20 MB`) يحتوي على تصاميم القرى القوية، "
        f"وسأتدرب عليها واحداً تلو الآخر بعيون YOLO وفيزياء v5 وأحدّث العقل العصبي تلقائياً!",
        parse_mode="Markdown",
    )


async def export_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    wait_msg = await update.message.reply_text("📦 جاري تجهيز نسخة الذاكرة الدائمة (`bot_memory.zip`)...")
    try:
        with tempfile.TemporaryDirectory() as td:
            zpath = os.path.join(td, "bot_memory.zip")
            _, cnt, mb = export_memory_zip(ROOT_DIR, zpath)
            if cnt == 0:
                await wait_msg.edit_text("⚠️ لا توجد ملفات تدريب أو جيش محفوظ بعد.")
                return
            with open(zpath, "rb") as fp:
                await update.message.reply_document(
                    document=fp,
                    filename="bot_memory.zip",
                    caption=(
                        f"✅ *نسخة الذاكرة الدائمة جاهزة ({mb} MB — {cnt} ملفات)!*\n"
                        f"لحفظها للأبد في GitHub من Termux:\n"
                        f"`cd ~/CocAgent && unzip -o /sdcard/Download/bot_memory.zip -d agent_bot/ && git add -f agent_bot/checkpoints/ agent_bot/data/ agent_bot/pro_replays/ && git commit -m 'Save memory' && git push`"
                    ),
                    parse_mode="Markdown",
                )
        await wait_msg.delete()
    except Exception as e:
        await wait_msg.edit_text(f"⚠️ تعذر التصدير: `{e}`", parse_mode="Markdown")


async def save_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    repo_root = os.path.dirname(ROOT_DIR)
    ok, msg = push_memory_to_github(repo_root, bot_subdir=os.path.basename(ROOT_DIR))
    if ok:
        await update.message.reply_text(msg)
    elif msg == "NO_TOKEN":
        await update.message.reply_text("ℹ️ `GITHUB_TOKEN` غير مضبوط — سأرسل لك `bot_memory.zip` عبر `/export`!")
        await export_cmd(update, context)
    else:
        await update.message.reply_text(f"⚠️ {msg}")


async def stats_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    prof = get_user_army(update.effective_chat.id)
    replays_json = [p for p in glob.glob(os.path.join(REPLAY_DIR, "*.json")) if not p.endswith("pdf_curriculum_summary.json")]
    pdf_meta = os.path.join(REPLAY_DIR, "pdf_curriculum_summary.json")
    pdf_bases = 0
    if os.path.exists(pdf_meta):
        try:
            pdf_bases = len(json.load(open(pdf_meta, encoding="utf-8")))
        except Exception:
            pass
    agent_path = os.environ.get("AGENT_WEIGHTS", "checkpoints/agent_best.pt")
    yolo_path = os.environ.get("YOLO_WEIGHTS", "checkpoints/yolo_th19_best.pt")
    agent_str = f"موجود ✅ ({os.path.getsize(agent_path)//1024} KB)" if os.path.exists(agent_path) else "تكتيكي فيزيائي ⚙️"
    await update.message.reply_text(
        f"📊 *حالة البوت والذاكرة (v5.0):*\n"
        f"• هجمات المحترفين المستخرجة: `{len(replays_json)}`\n"
        f"• تصاميم PDF المدرّب عليها: `{pdf_bases}`\n"
        f"• العقل العصبي (`agent_best.pt`): `{agent_str}`\n"
        f"• عيون الرؤية (`YOLO TH19`): `{'موجود ✅' if os.path.exists(yolo_path) else 'OpenCV v5 ⚙️'}`\n"
        f"• الصعوبة الحالية: `{prof.get('difficulty', 'legend_1')}` | `/debug`: `{'مفعّل' if prof.get('debug_mode') else 'متوقف'}`\n"
        f"• الجيش المعتمد: `{prof.get('name', 'Custom')}`",
        parse_mode="Markdown",
    )


async def train_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    script = os.path.join(ROOT_DIR, "agent", "train_bc_pro.py")
    if not os.path.exists(script):
        await update.message.reply_text("⚠️ استخدم `/train_pdf` للتدريب الذاتي على ملف تصاميم PDF مباشرة!")
        return
    msg = await update.message.reply_text("🧠 جاري تحديث العقل العصبي على هجمات المحترفين...")
    try:
        proc = subprocess.run([sys.executable, script], capture_output=True, text=True, timeout=240)
        if proc.returncode == 0:
            await msg.edit_text("✅ تم تحديث أوزان العقل العصبي! أرسل `/export` لحفظها للأبد.")
        else:
            await msg.edit_text(f"⚠️ تعذر إكمال التدريب:\n`{(proc.stderr or proc.stdout)[-300:]}`", parse_mode="Markdown")
    except Exception as e:
        await msg.edit_text(f"⚠️ خطأ أثناء التدريب: `{e}`", parse_mode="Markdown")


async def callback_router(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    chat_id = q.message.chat_id
    data = q.data

    if data.startswith("diff:"):
        diff = set_user_difficulty(chat_id, data.split(":", 1)[1])
        await q.edit_message_text(f"✅ تم حفظ وضع الصعوبة على: *{diff}*\nالآن أرسل لقطة شاشة القرية أو ملف PDF.", parse_mode="Markdown")
    elif data == "help:pdf":
        await q.message.reply_text("📚 أرسل أي ملف `.pdf` أو `.zip` (أقل من 20 MB) يحتوي على تصاميم TH19 وسأبدأ التدريب فوراً!")
    elif data == "army:open":
        prof = get_user_army(chat_id)
        await q.edit_message_text(format_army_summary_ar(prof) + "\n\nاختر إعداداً أو عدّل يدوياً:", reply_markup=_army_keyboard(chat_id), parse_mode="Markdown")
    elif data.startswith("preset:"):
        prof = set_user_preset(chat_id, data.split(":", 1)[1])
        AWAITING_ARMY.discard(chat_id)
        await q.edit_message_text("✅ تم حفظ الجيش!\n\n" + format_army_summary_ar(prof), reply_markup=_army_keyboard(chat_id), parse_mode="Markdown")
    elif data == "toggle:torch":
        prof = get_user_army(chat_id)
        gw = prof["heroes"].setdefault("Grand Warden", {"active": True, "equipment": ["Eternal Tome", "Heroic Torch"], "pet": "Phoenix"})
        eqs = gw.get("equipment", [])
        gw["equipment"] = ([e for e in eqs if "torch" not in e.lower()] + ["Rage Gem"])[:2] if any("torch" in e.lower() for e in eqs) else ["Eternal Tome", "Heroic Torch"]
        save_user_army(chat_id, prof)
        await q.edit_message_text("✅ تم تحديث معدات الآمر!\n\n" + format_army_summary_ar(prof), reply_markup=_army_keyboard(chat_id), parse_mode="Markdown")
    elif data == "cycle:siege":
        sieges = ["Troop Launcher", "Sky Wagon", "Flame Flinger", "Siege Barracks", "Log Launcher", "Battle Drill"]
        prof = get_user_army(chat_id)
        cur = prof.get("siege", "Troop Launcher")
        prof["siege"] = sieges[(sieges.index(cur) + 1) % len(sieges)] if cur in sieges else sieges[0]
        save_user_army(chat_id, prof)
        await q.edit_message_text(f"✅ تم تغيير آلة الحصار إلى `{prof['siege']}`!\n\n" + format_army_summary_ar(prof), reply_markup=_army_keyboard(chat_id), parse_mode="Markdown")
    elif data == "army:custom_input":
        AWAITING_ARMY.add(chat_id)
        template = (
            "الجيش: 5 Super Bowler, 5 Healer, 3 Super Wall Breaker, 2 Ice Golem, 1 Apprentice Warden, 2 Valkyrie, 3 Balloon, 1 Baby Dragon, 2 Wizard, 1 Headhunter, 3 Archer\n"
            "التعويذات: 3 Rage, 2 Freeze, 2 Invisibility, 1 Poison\n"
            "الحصار: Troop Launcher\n"
            "الدعم: 1 Super Yeti, 1 Super Valkyrie\n"
            "تعويذات الدعم: 1 Recall, 2 Totem\n"
            "الملك: Spiky Ball + Snake Bracelet | Frosty\n"
            "الملكة: Monolith Arrow + Action Figure | Angry Jelly\n"
            "الآمر: Eternal Tome + Heroic Torch | Phoenix\n"
            "الدوق: Electro Fangs + Stun Blaster | Spirit Fox"
        )
        await q.message.reply_text(f"✏️ *انسخ القالب وعدّله ثم أرسله لي:*\n\n```\n{template}\n```", parse_mode="Markdown")


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    text = (update.message.text or "").strip()
    if not text:
        return
    army_triggers = ("الجيش:", "التعويذات:", "الحصار:", "الدعم:", "الملكة:", "الآمر:", "الامر:", "الملك:", "الدوق:", "البطلة:", "troops:", "spells:", "siege:", "queen:", "warden:")
    if chat_id in AWAITING_ARMY or any(t in text.lower() for t in [x.lower() for x in army_triggers]):
        AWAITING_ARMY.discard(chat_id)
        prof = apply_text_army_update(chat_id, text)
        await update.message.reply_text("✅ *تم حفظ جيشك المخصص!* أرسل `/export` لحفظه للأبد.\n\n" + format_army_summary_ar(prof), parse_mode="Markdown")


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    army_prof = get_user_army(chat_id)
    diff = army_prof.get("difficulty", "legend_1")
    is_debug = bool(army_prof.get("debug_mode", False)) or ("debug" in (update.message.caption or "").lower())
    wait_msg = await update.message.reply_text(f"🔍 جاري تحليل القرية بعيون YOLO + فيزياء v5.0 ({diff})...")

    try:
        photo = await update.message.photo[-1].get_file()
        with tempfile.TemporaryDirectory() as td:
            in_p = os.path.join(td, "base.jpg")
            out_p = os.path.join(td, "blueprint.jpg")
            await photo.download_to_drive(in_p)

            yolo_w = os.environ.get("YOLO_WEIGHTS", "checkpoints/yolo_th19_best.pt")
            base_analysis = analyze_screenshot_base(in_p, yolo_weights=yolo_w)

            if is_debug:
                dbg_p = os.path.join(td, "yolo_debug.jpg")
                render_yolo_debug_image(in_p, base_analysis, dbg_p)
                with open(dbg_p, "rb") as dfp:
                    await update.message.reply_photo(
                        photo=dfp,
                        caption=f"🔍 *تشخيص عيون YOLO v5.0:* رصد `{len(base_analysis['yolo_detections'])}` مبنى | الوضع: `{base_analysis['source_mode']}` | قفل التاون هول: `{'نعم ✅' if base_analysis['th_detected'] else 'لا'}`",
                        parse_mode="Markdown",
                    )

            tactical_plan = compute_tactical_plan(base_analysis, difficulty=diff, army_profile=army_prof)
            render_attack_blueprint(in_p, tactical_plan, out_p)
            full_caption = format_arabic_plan_caption(tactical_plan, army_prof)

            with open(out_p, "rb") as fp:
                if len(full_caption) <= 1000:
                    await update.message.reply_photo(photo=fp, caption=full_caption, parse_mode="Markdown")
                else:
                    short_cap = (
                        f"🎯 *خطة 3 نجوم (v5.0) — {army_prof.get('name', 'Custom TH19')}*\n"
                        f"• الصعوبة: *{diff}* | أمان الملكة: *{int(tactical_plan['survivability']['survival_prob']*100)}%* | "
                        f"إغلاق الجناح: *{int(tactical_plan['opp_funnel']['clear_prob']*100)}%*\n"
                        f"⬇️ التفاصيل الكاملة بالرسالة التالية:"
                    )
                    await update.message.reply_photo(photo=fp, caption=short_cap, parse_mode="Markdown")
                    await update.message.reply_text(full_caption, parse_mode="Markdown")
    except Exception as e:
        logger.exception("Error handling photo")
        await update.message.reply_text(f"⚠️ حدث خطأ أثناء تحليل الصورة: `{e}`", parse_mode="Markdown")
    finally:
        try:
            await wait_msg.delete()
        except Exception:
            pass


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    doc = update.message.document
    if not doc:
        return
    fname = (doc.file_name or "").lower()
    size_mb = (doc.file_size or 0) / (1024 * 1024)

    if fname.endswith((".mp4", ".mkv", ".mov")):
        await handle_video(update, context)
        return
    if not fname.endswith((".pdf", ".zip")):
        return
    if size_mb > 19.8:
        await update.message.reply_text(f"⚠️ حجم الملف `{size_mb:.1f} MB` يتجاوز حد تيليجرام (`20 MB`).")
        return

    chat_id = update.effective_chat.id
    army_prof = get_user_army(chat_id)
    diff = army_prof.get("difficulty", "legend_1")
    yolo_w = os.environ.get("YOLO_WEIGHTS", "checkpoints/yolo_th19_best.pt")

    status_msg = await update.message.reply_text(
        f"🧠 *بدأ التدريب الذاتي v5.0 على `{doc.file_name}` ({size_mb:.1f} MB)*\n• الصعوبة: *{diff}*\n• جاري استخراج التصاميم وتحليلها...",
        parse_mode="Markdown",
    )

    loop = asyncio.get_running_loop()
    last_edit = [0.0]

    def _progress(done: int, total: int, avg_pct: float, stars3: int):
        now = time.time()
        if now - last_edit[0] < 3.0 and done < total:
            return
        last_edit[0] = now
        txt = f"🧠 *التدريب الذاتي جاري (`{doc.file_name}`)*\n• التقدم: *{done} / {total}* تصميم\n• متوسط المسح: *{avg_pct:.1f}%* | خطط 3★: *{stars3}/{done}*"
        asyncio.run_coroutine_threadsafe(status_msg.edit_text(txt, parse_mode="Markdown"), loop)

    try:
        tg_file = await doc.get_file()
        with tempfile.TemporaryDirectory() as td:
            in_file = os.path.join(td, doc.file_name)
            await tg_file.download_to_drive(in_file)
            res = await asyncio.to_thread(
                run_pdf_curriculum_training,
                in_file, diff, army_prof, yolo_w,
                os.environ.get("AGENT_WEIGHTS", "checkpoints/agent_best.pt"),
                REPLAY_DIR, _progress,
            )
        nn = res["nn_info"]
        nn_txt = f"تم تحديث العقل العصبي ✅ (Loss={nn.get('loss')}, عينات={nn.get('samples')})" if nn.get("trained_nn") else f"حُفظت البيانات ({nn.get('reason')})"
        await status_msg.edit_text(
            f"🏆 *اكتمل التدريب الذاتي v5.0 بنجاح!*\n\n"
            f"• عدد التصاميم: *{res['total_bases']}* (تضاعفت إلى *{res['augmented_samples']}* مثال تدريبي)\n"
            f"• الصعوبة: *{res['difficulty']}* | الزمن: *{res['elapsed_sec']}s*\n"
            f"• متوسط المسح: *{res['avg_pct']}%* | خطط 3★: *{res['three_stars']}/{res['total_bases']}*\n"
            f"• الشبكة العصبية: {nn_txt}\n\n"
            f"💾 أرسل **`/export`** الآن لحفظ الذاكرة للأبد!",
            parse_mode="Markdown",
        )
    except Exception as e:
        logger.exception("PDF training failed")
        await status_msg.edit_text(f"⚠️ تعذر إكمال تدريب الملف: `{e}`", parse_mode="Markdown")


async def handle_video(update: Update, context: ContextTypes.DEFAULT_TYPE):
    media = update.message.video or update.message.document
    if not media:
        return
    size_mb = (media.file_size or 0) / (1024 * 1024)
    if size_mb > 19.8:
        await update.message.reply_text(f"⚠️ حجم الفيديو `{size_mb:.1f} MB` يتجاوز حد تيليجرام (`20 MB`).")
        return

    wait_msg = await update.message.reply_text(f"🎬 جاري استخراج زوايا هجمة المحترف ({size_mb:.1f} MB) وحفظها كملف ذاكرة خفيف...")
    try:
        tg_file = await media.get_file()
        fname = getattr(media, "file_name", None) or f"replay_{int(time.time())}.mp4"
        save_path = os.path.join(REPLAY_DIR, fname)
        await tg_file.download_to_drive(save_path)
        json_path = os.path.join(REPLAY_DIR, os.path.splitext(fname)[0] + ".json")
        yolo_w = os.environ.get("YOLO_WEIGHTS", "checkpoints/yolo_th19_best.pt")
        rec = await asyncio.to_thread(extract_pro_replay_to_json, save_path, json_path, yolo_w)
        total = len([p for p in glob.glob(os.path.join(REPLAY_DIR, "*.json")) if not p.endswith("pdf_curriculum_summary.json")])
        await wait_msg.edit_text(
            f"✅ *تم استخراج وحفظ هجمة المحترف (`{fname}`)*\n"
            f"• زاوية الافتتاحية: `{rec['qc_angle_deg']}°` | الدفع الرئيسي: `{rec['push_angle_deg']}°`\n"
            f"• إجمالي هجمات المحترفين المستخرجة: *{total}*\n"
            f"💾 أرسل `/export` لحفظها للأبد بحجم خفيف!",
            parse_mode="Markdown",
        )
    except Exception as e:
        await wait_msg.edit_text(f"⚠️ تعذر تحليل الفيديو: `{e}`", parse_mode="Markdown")


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE):
    logger.error("Unhandled Telegram exception: %s", context.error)


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    assert token, "Set TELEGRAM_BOT_TOKEN environment variable first!"

    app = Application.builder().token(token).read_timeout(30).connect_timeout(30).write_timeout(30).pool_timeout(30).build()
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("debug", debug_cmd))
    app.add_handler(CommandHandler("army", army_cmd))
    app.add_handler(CommandHandler("myarmy", myarmy_cmd))
    app.add_handler(CommandHandler("train_pdf", train_pdf_cmd))
    app.add_handler(CommandHandler("export", export_cmd))
    app.add_handler(CommandHandler("save", save_cmd))
    app.add_handler(CommandHandler("stats", stats_cmd))
    app.add_handler(CommandHandler("train", train_cmd))
    app.add_handler(CallbackQueryHandler(callback_router))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.VIDEO, handle_video))
    app.add_handler(MessageHandler(filters.Document.ALL, handle_document))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_error_handler(error_handler)

    logger.info("SHAM AGENT v5.0 is running...")
    app.run_polling(drop_pending_updates=True, allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
