"""
Self-Healing Production Telegram Bot for TH19 3-Star Tactical AI Planner (v2.0).
Features:
  - Real screenshot defense/wall/killzone analysis (zero random dummy bases!)
  - Queen Charge survivability audit (hard-rejects lethal graveyards)
  - Anti-2-star-rush L-shape 3-star pathing
  - Wall & Heroic Torch anti-split engine
  - Full custom Army / Spells / Siege / CC / Heroes / Equipment / Pets builder (/army, /myarmy)
  - Pro replay learning via MP4 (<20MB) + /stats + /train
  - Robust error handler + Telegram 1024-char caption safety + drop_pending_updates
"""
import os
import sys
import glob
import json
import time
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

# Ensure project root is importable
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from bot.army_profile import (
    get_user_army,
    save_user_army,
    set_user_preset,
    apply_text_army_update,
    format_army_summary_ar,
)
from vision.screenshot_base_analyzer import analyze_screenshot_base
from planner.tactical_brain import compute_tactical_plan
from planner.attack_blueprint import render_attack_blueprint, format_arabic_plan_caption

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("TH19Bot")

USER_DIFF = {}          # chat_id -> difficulty string
AWAITING_ARMY = set()   # chat_id waiting to paste custom army text
REPLAY_DIR = os.environ.get("PRO_REPLAY_DIR", "pro_replays")
os.makedirs(REPLAY_DIR, exist_ok=True)


def _army_keyboard(chat_id: int) -> InlineKeyboardMarkup:
    prof = get_user_army(chat_id)
    gw_eq = [e.lower() for e in prof.get("heroes", {}).get("Grand Warden", {}).get("equipment", [])]
    torch_on = any("torch" in e for e in gw_eq)
    torch_lbl = "🔥 Heroic Torch: مفعّل ✅" if torch_on else "🔥 Heroic Torch: متوقف ❌"
    siege = prof.get("siege", "Sky Wagon")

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
        [InlineKeyboardButton("⚔️ ضبط جيشي ومعدات الملوك (/army)", callback_data="army:open")],
    ]
    await update.message.reply_text(
        "🛡️ *وكيل التخطيط التكتيكي TH19 — الإصدار الاحترافي v2*\n\n"
        "• يحلل الدفاعات والأسوار الحقيقية في الصورة (يمنع دخول الملكة لمقبرة)\n"
        "• يخطط لـ *3 نجوم كاملة* (مسار L-Shape — بدون اندفاع عشوائي للتاون هول)\n"
        "• يحسب قدرة *Heroic Torch* وتأثير تخطي السور لمنع تفرق الجيش\n"
        "• يبني الخطة بناءً على *جيشك ومعداتك وحيواناتك الأليفة بالضبط*\n\n"
        "1️⃣ اختر الصعوبة أو اضبط جيشك من `/army`\n"
        "2️⃣ أرسل لقطة شاشة لأي قرية للحصول على خطة 3 نجوم مصورة.",
        reply_markup=InlineKeyboardMarkup(kb),
        parse_mode="Markdown",
    )


async def army_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    prof = get_user_army(chat_id)
    await update.message.reply_text(
        format_army_summary_ar(prof) + "\n\nاختر جيشاً جاهزاً أو عدّل جيشك بالكامل من الأزرار بالأسفل:",
        reply_markup=_army_keyboard(chat_id),
        parse_mode="Markdown",
    )


async def myarmy_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    prof = get_user_army(chat_id)
    await update.message.reply_text(format_army_summary_ar(prof), parse_mode="Markdown")


async def stats_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    replays = glob.glob(os.path.join(REPLAY_DIR, "*.mp4")) + glob.glob(os.path.join(REPLAY_DIR, "*.json"))
    agent_path = os.environ.get("AGENT_WEIGHTS", "checkpoints/agent_best.pt")
    yolo_path = os.environ.get("YOLO_WEIGHTS", "checkpoints/yolo_th19_best.pt")
    await update.message.reply_text(
        f"📊 *حالة البوت والذاكرة (v2):*\n"
        f"• ملفات الهجمات المحفوظة: `{len(replays)}`\n"
        f"• نموذج الشبكة العصبية (`agent_best.pt`): `{'موجود ✅' if os.path.exists(agent_path) else 'تكتيكي صافي ⚙️'}`\n"
        f"• نموذج الرؤية (`YOLO`): `{'موجود ✅' if os.path.exists(yolo_path) else 'محلل OpenCV الإيزومتري ✅'}`\n"
        f"• الصعوبة الحالية لك: `{USER_DIFF.get(update.effective_chat.id, 'legend_1')}`",
        parse_mode="Markdown",
    )


async def train_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    script = os.path.join(ROOT_DIR, "agent", "train_bc_pro.py")
    if not os.path.exists(script):
        await update.message.reply_text("⚠️ سكربت التدريب غير موجود في المسار الحالي. البوت يعمل الآن بالمحرك التكتيكي الاحترافي v2 مباشرة.")
        return
    msg = await update.message.reply_text("🧠 جاري تشغيل تحديث التدريب على هجمات المحترفين المحفوظة...")
    try:
        proc = subprocess.run([sys.executable, script], capture_output=True, text=True, timeout=180)
        if proc.returncode == 0:
            await msg.edit_text("✅ تم تحديث أوزان النموذج بنجاح! الخطة القادمة ستدمج التعلم الجديد مع المحرك التكتيكي v2.")
        else:
            err_tail = (proc.stderr or proc.stdout)[-300:]
            await msg.edit_text(f"⚠️ تعذر إكمال التدريب:\n`{err_tail}`", parse_mode="Markdown")
    except Exception as e:
        await msg.edit_text(f"⚠️ خطأ أثناء التدريب: `{e}`", parse_mode="Markdown")


async def callback_router(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    chat_id = q.message.chat_id
    data = q.data

    if data.startswith("diff:"):
        diff = data.split(":", 1)[1]
        USER_DIFF[chat_id] = diff
        await q.edit_message_text(f"✅ تم ضبط وضع الصعوبة على: *{diff}*\nالآن أرسل لقطة شاشة القرية، أو اضغط `/army` لضبط جيشك.", parse_mode="Markdown")

    elif data == "army:open":
        prof = get_user_army(chat_id)
        await q.edit_message_text(
            format_army_summary_ar(prof) + "\n\nاختر إعداداً أو عدّل يدوياً:",
            reply_markup=_army_keyboard(chat_id),
            parse_mode="Markdown",
        )

    elif data.startswith("preset:"):
        preset_key = data.split(":", 1)[1]
        prof = set_user_preset(chat_id, preset_key)
        AWAITING_ARMY.discard(chat_id)
        await q.edit_message_text(
            "✅ تم حفظ الجيش الجاهز!\n\n" + format_army_summary_ar(prof),
            reply_markup=_army_keyboard(chat_id),
            parse_mode="Markdown",
        )

    elif data == "toggle:torch":
        prof = get_user_army(chat_id)
        gw = prof["heroes"].setdefault("Grand Warden", {"active": True, "equipment": ["Eternal Tome", "Heroic Torch"], "pet": "Sneezy"})
        eqs = gw.get("equipment", [])
        if any("torch" in e.lower() for e in eqs):
            gw["equipment"] = [e for e in eqs if "torch" not in e.lower()] + ["Rage Gem"]
        else:
            gw["equipment"] = ["Eternal Tome", "Heroic Torch"]
        gw["equipment"] = gw["equipment"][:2]
        save_user_army(chat_id, prof)
        await q.edit_message_text(
            "✅ تم تحديث معدات الآمر (Grand Warden)!\n\n" + format_army_summary_ar(prof),
            reply_markup=_army_keyboard(chat_id),
            parse_mode="Markdown",
        )

    elif data == "cycle:siege":
        sieges = ["Sky Wagon", "Troop Launcher", "Flame Flinger", "Siege Barracks", "Log Launcher", "Battle Drill"]
        prof = get_user_army(chat_id)
        cur = prof.get("siege", "Sky Wagon")
        nxt = sieges[(sieges.index(cur) + 1) % len(sieges)] if cur in sieges else sieges[0]
        prof["siege"] = nxt
        save_user_army(chat_id, prof)
        await q.edit_message_text(
            f"✅ تم تغيير آلة الحصار إلى `{nxt}`!\n\n" + format_army_summary_ar(prof),
            reply_markup=_army_keyboard(chat_id),
            parse_mode="Markdown",
        )

    elif data == "army:custom_input":
        AWAITING_ARMY.add(chat_id)
        template = (
            "الجيش: 5 Super Bowler, 5 Healer, 2 Ruin Witch, 3 Ice Golem, 3 Super Wall Breaker, 2 Yeti\n"
            "التعويذات: 2 Rage, 1 Overgrowth, 1 Recall, 2 Invisibility, 2 Freeze, 1 Totem, 1 Poison\n"
            "الحصار: Sky Wagon\n"
            "الدعم: 2 Yeti, 1 Valkyrie\n"
            "تعويذات الدعم: 1 Rage, 1 Freeze\n"
            "الملكة: Action Figure + Monolith Arrow | Angry Jelly\n"
            "الآمر: Eternal Tome + Heroic Torch | Sneezy\n"
            "الملك: Spiky Ball + Snake Bracelet | Phoenix\n"
            "الدوق: Flame Blower + Rocket Backpack | Frosty"
        )
        await q.message.reply_text(
            "✏️ *انسخ القالب التالي، عدّل فيه جيشك ومعداتك بالضبط ثم أرسله لي في رسالة واحدة:*\n\n"
            f"```\n{template}\n```\n"
            "_(يمكنك تعديل سطر واحد فقط مثل `الآمر:` أو `الحصار:` وسأحفظ التعديل فوراً)_",
            parse_mode="Markdown",
        )


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    text = (update.message.text or "").strip()
    if not text:
        return

    # Accept structured army updates anytime (whether via button or direct paste)
    army_triggers = ("الجيش:", "التعويذات:", "الحصار:", "الدعم:", "الملكة:", "الآمر:", "الامر:", "الملك:", "الدوق:", "البطلة:", "troops:", "spells:", "siege:", "queen:", "warden:")
    if chat_id in AWAITING_ARMY or any(t in text.lower() for t in [x.lower() for x in army_triggers]):
        AWAITING_ARMY.discard(chat_id)
        prof = apply_text_army_update(chat_id, text)
        await update.message.reply_text(
            "✅ *تم حفظ جيشك المخصص بنجاح!* كل خطط الهجوم القادمة ستُبنى على هذا الجيش بالضبط:\n\n"
            + format_army_summary_ar(prof),
            parse_mode="Markdown",
        )


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    diff = USER_DIFF.get(chat_id, "legend_1")
    army_prof = get_user_army(chat_id)
    wait_msg = await update.message.reply_text(
        f"🔍 جاري تحليل الدفاعات والأسوار ونقاط الخطر في القرية ({diff}) بناءً على جيشك..."
    )

    try:
        photo = await update.message.photo[-1].get_file()
        with tempfile.TemporaryDirectory() as td:
            in_p = os.path.join(td, "base.jpg")
            out_p = os.path.join(td, "blueprint.jpg")
            await photo.download_to_drive(in_p)

            yolo_w = os.environ.get("YOLO_WEIGHTS", "checkpoints/yolo_th19_best.pt")
            base_analysis = analyze_screenshot_base(in_p, yolo_weights=yolo_w)
            tactical_plan = compute_tactical_plan(base_analysis, difficulty=diff, army_profile=army_prof)
            render_attack_blueprint(in_p, tactical_plan, out_p)
            full_caption = format_arabic_plan_caption(tactical_plan, army_prof)

            with open(out_p, "rb") as fp:
                if len(full_caption) <= 1000:
                    await update.message.reply_photo(photo=fp, caption=full_caption, parse_mode="Markdown")
                else:
                    short_cap = (
                        f"🎯 *خطة 3 نجوم ذكية — {army_prof.get('name', 'Custom TH19')}*\n"
                        f"• الصعوبة: *{diff}* | أمان الملكة: *{int(tactical_plan['survivability']['survival_prob']*100)}%* | "
                        f"خطر تفرق Torch: *{int(tactical_plan['walls_torch']['torch_split_risk']*100)}%*\n"
                        f"⬇️ تفاصيل الخطة الكاملة في الرسالة التالية:"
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


async def handle_video(update: Update, context: ContextTypes.DEFAULT_TYPE):
    media = update.message.video or update.message.document
    if not media:
        return
    size_mb = (media.file_size or 0) / (1024 * 1024)
    if size_mb > 19.8:
        await update.message.reply_text(
            f"⚠️ حجم الفيديو `{size_mb:.1f} MB` يتجاوز حد تيليجرام (`20 MB`). أرسل ملفاً أصغر من `20 MB`.",
            parse_mode="Markdown",
        )
        return

    wait_msg = await update.message.reply_text(f"📥 جاري حفظ هجمة المحترف ({size_mb:.1f} MB) في مكتبة التدريب...")
    try:
        tg_file = await media.get_file()
        fname = getattr(media, "file_name", None) or f"replay_{int(time.time())}.mp4"
        save_path = os.path.join(REPLAY_DIR, fname)
        await tg_file.download_to_drive(save_path)
        total = len(glob.glob(os.path.join(REPLAY_DIR, "*.mp4")))
        await wait_msg.edit_text(
            f"✅ تم حفظ الهجمة بنجاح (`{fname}`).\n"
            f"📚 إجمالي هجمات المحترفين المحفوظة: *{total}*\n"
            f"أرسل `/train` لتحديث النموذج، أو أرسل صورة قرية للتخطيط فوراً.",
            parse_mode="Markdown",
        )
    except Exception as e:
        logger.exception("Error downloading video")
        await wait_msg.edit_text(f"⚠️ تعذر حفظ الفيديو: `{e}`", parse_mode="Markdown")


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE):
    logger.error("Unhandled Telegram exception: %s", context.error)


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    assert token, "Set TELEGRAM_BOT_TOKEN environment variable first!"

    app = (
        Application.builder()
        .token(token)
        .read_timeout(30)
        .connect_timeout(30)
        .write_timeout(30)
        .pool_timeout(30)
        .build()
    )
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("army", army_cmd))
    app.add_handler(CommandHandler("myarmy", myarmy_cmd))
    app.add_handler(CommandHandler("stats", stats_cmd))
    app.add_handler(CommandHandler("train", train_cmd))
    app.add_handler(CallbackQueryHandler(callback_router))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.VIDEO | filters.Document.VIDEO, handle_video))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_error_handler(error_handler)

    logger.info("TH19 Tactical AI Bot v2.0 is running...")
    app.run_polling(drop_pending_updates=True, allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
