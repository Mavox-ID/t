import os
import json
import asyncio
import logging
import requests
import numpy as np
from datetime import datetime, date
from io import BytesIO
import nest_asyncio
nest_asyncio.apply()

from PIL import Image
import torch
from diffusers import StableDiffusionPipeline, StableDiffusionInpaintPipeline

from telegram import (
    Update, InlineKeyboardButton, InlineKeyboardMarkup, InputFile
)
from telegram.ext import (
    ApplicationBuilder, CommandHandler, MessageHandler, CallbackQueryHandler,
    ContextTypes, filters
)

try:
    from rembg import remove as rembg_remove
    REMBG_AVAILABLE = True
except ImportError:
    REMBG_AVAILABLE = False

import re

try:
    from langdetect import detect as lang_detect
except Exception:
    lang_detect = None

try:
    from googletrans import Translator
    _translator = Translator()
except Exception:
    _translator = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

TOKEN = os.environ.get("FHAI_TOKEN")

if not TOKEN:
    raise RuntimeError("FHAI_TOKEN secret not set")

ADMINS = [5055000882]
USERS_DB = "users.json"
MODEL_NAME = "runwayml/stable-diffusion-v1-5"
DEFAULT_DAILY_LIMIT = 3
active_progress = {}
pipe_txt2img = None
pipe_inpaint = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def make_quick_preview(w=640, h=360):
    arr = (np.random.rand(h, w, 3) * 255).astype("uint8")
    img = Image.fromarray(arr)
    img = img.resize((w//2, h//2)).resize((w, h))
    bio = BytesIO()
    img.save(bio, "PNG")
    bio.seek(0)
    return bio

def steps_choice_keyboard():
    buttons = [
        [InlineKeyboardButton("Very fast (1)", callback_data="steps_1"), InlineKeyboardButton("Fast (5)", callback_data="steps_5")],
        [InlineKeyboardButton("Normal (10)", callback_data="steps_10"), InlineKeyboardButton("Standard (20)", callback_data="steps_20")],
        [InlineKeyboardButton("High (40)", callback_data="steps_40")]
    ]
    return InlineKeyboardMarkup(buttons)

def is_cyrillic(s: str) -> bool:
    return bool(re.search(r'[\u0400-\u04FF]', s))

def detect_and_translate(prompt: str):
    detected = None
    translated = False
    text_for_model = prompt

    try:
        if lang_detect:
            detected = lang_detect(prompt)
    except Exception:
        detected = None

    if not detected:
        if is_cyrillic(prompt):
            detected = "ru"
        else:
            if re.search(r'[a-zA-Z]', prompt) and not re.search(r'[^\x00-\x7F]', prompt):
                detected = "en"
            else:
                detected = "unknown"

    if detected and detected.lower().startswith("en"):
        return text_for_model, prompt, detected, False

    if _translator is not None:
        try:
            trans = _translator.translate(prompt, dest='en')
            if getattr(trans, "text", None):
                text_for_model = trans.text
                translated = True
                detected = getattr(trans, "src", detected)
        except Exception:
            pass

    return text_for_model, prompt, detected, translated

def refund_usage(user_id):
    key = str(user_id)
    if key not in users:
        return
    reset_daily_if_needed(users[key])
    used = users[key].get("used_today", 0)
    if used > 0:
        users[key]["used_today"] = used - 1
        save_users(users)

def load_users():
    if os.path.exists(USERS_DB):
        with open(USERS_DB, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_users(data):
    with open(USERS_DB, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

users = load_users()

def ensure_user_entry(username, user_id):
    key = str(user_id)
    if key not in users:
        users[key] = {
            "username": username or "",
            "banned": False,
            "daily_limit": DEFAULT_DAILY_LIMIT,
            "used_today": 0,
            "last_date": str(date.today())
        }
        save_users(users)
    else:
        if username and users[key].get("username") != username:
            users[key]["username"] = username
            save_users(users)

def reset_daily_if_needed(user_entry):
    today = str(date.today())
    if user_entry.get("last_date") != today:
        user_entry["used_today"] = 0
        user_entry["last_date"] = today

def check_rate_limit(user_id):
    key = str(user_id)
    if key not in users:
        return True, None
    entry = users[key]
    reset_daily_if_needed(entry)
    if entry.get("banned"):
        return False, "banned"
    limit = entry.get("daily_limit")
    used = entry.get("used_today", 0)
    if limit is None:
        return True, None
    if limit == -1:
        return True, None
    if used >= limit:
        return False, "limit_reached"
    return True, None

def increment_usage(user_id):
    key = str(user_id)
    if key not in users:
        ensure_user_entry("", user_id)
    reset_daily_if_needed(users[key])
    users[key]["used_today"] = users[key].get("used_today", 0) + 1
    users[key]["last_date"] = str(date.today())
    save_users(users)

def load_models():
    global pipe_txt2img, pipe_inpaint

    if pipe_txt2img is not None:
        return

    logger.info(f"Loading Stable Diffusion on {DEVICE} ({DTYPE})")

    pipe_txt2img = StableDiffusionPipeline.from_pretrained(
        MODEL_NAME,
        torch_dtype=DTYPE
    ).to(DEVICE)
    pipe_txt2img.enable_attention_slicing()

    pipe_inpaint = StableDiffusionInpaintPipeline.from_pretrained(
        MODEL_NAME,
        torch_dtype=DTYPE
    ).to(DEVICE)
    pipe_inpaint.enable_attention_slicing()

    logger.info("FHome AI Art Model loaded successfully")

def clamp_and_align_size(w, h):
    w = max(50, min(1024, int(w)))
    h = max(50, min(1024, int(h)))
    w = (w // 8) * 8
    h = (h // 8) * 8
    if w < 64: w = 64
    if h < 64: h = 64
    return w, h
    
def is_fully_black_image(img: Image.Image) -> bool:
    try:
        arr = np.array(img)
        return np.all(arr == 0)
    except Exception:
        return False

def main_menu_keyboard():
    buttons = [
        [InlineKeyboardButton("Start", callback_data="start_flow")],
    ]
    return InlineKeyboardMarkup(buttons)

def mode_choice_keyboard():
    buttons = [
        [InlineKeyboardButton("Draw from scratch", callback_data="mode_text2img")],
        [InlineKeyboardButton("Add to photo", callback_data="mode_inpaint")],
        [InlineKeyboardButton("Remove background", callback_data="mode_removebg")],
    ]
    return InlineKeyboardMarkup(buttons)

def size_choice_keyboard():
    buttons = [
        [InlineKeyboardButton("1:1 (512x512)", callback_data="size_512x512")],
        [InlineKeyboardButton("Phone (360x640)", callback_data="size_360x640")],
        [InlineKeyboardButton("Custom", callback_data="size_custom")],
    ]
    return InlineKeyboardMarkup(buttons)

def postgen_keyboard():
    buttons = [
        [InlineKeyboardButton("Repeat", callback_data="repeat")],
        [InlineKeyboardButton("Add style", callback_data="style")],
    ]
    return InlineKeyboardMarkup(buttons)

async def keep_alive_ping():
    while True:
        try:
            requests.get("https://google.com", timeout=10)
        except:
            pass
        await asyncio.sleep(300)

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    ensure_user_entry(user.username if user.username else "", user.id)

    preview = make_quick_preview(640, 360)
    await update.message.reply_photo(
        photo=preview,
        caption="Welcome to Telegram's FHome AI models for drawing, adding elements to photos, and removing backgrounds without channel subscriptions or money (limit 3 requests per day only for stable creation for all users and to avoid overloading the servers). — choose an action:",
        reply_markup=mode_choice_keyboard()
    )

def generation_callback(pipe, step_index, timestep, callback_kwargs, user_id):
    if user_id in active_progress:
        active_progress[user_id]["current"] = step_index + 1
    return callback_kwargs

def run_generation_thread(func, prompt, w, h, user_id, init_img=None, mask_img=None, num_inference_steps=20):
    generator = torch.Generator(device=DEVICE).manual_seed(
        int(datetime.now().timestamp()) % (2**31 - 1)
    )

    def callback_wrapper(pipe, step_index, timestep, callback_kwargs):
        return generation_callback(pipe, step_index, timestep, callback_kwargs, user_id)

    kwargs = dict(
        height=h,
        width=w,
        num_inference_steps=num_inference_steps,
        generator=generator,
        callback_on_step_end=callback_wrapper,
        return_dict=True
    )

    if init_img is not None:
        kwargs["image"] = init_img
        kwargs["mask_image"] = mask_img

    out = func(prompt=prompt, **kwargs)

    img = None
    if hasattr(out, "images"):
        img = out.images[0]
    elif isinstance(out, dict) and "images" in out:
        img = out["images"][0]
    else:
        img = out

    nsfw_flag = False
    nsfw_attr = getattr(out, "nsfw_content_detected", None)
    if nsfw_attr is None and isinstance(out, dict):
        nsfw_attr = out.get("nsfw_content_detected", None)

    if nsfw_attr:
        try:
            flat = []
            for item in nsfw_attr:
                if isinstance(item, (list, tuple)):
                    flat.extend(item)
                else:
                    flat.append(item)
            nsfw_flag = any(flat)
        except Exception:
            try:
                nsfw_flag = any(nsfw_attr)
            except Exception:
                nsfw_flag = bool(nsfw_attr)

    return img, bool(nsfw_flag)

async def update_progress_message(context, chat_id, message_id, user_id):
    last_step = -1
    while user_id in active_progress:
        current = active_progress[user_id]["current"]
        total = active_progress[user_id]["total"]
        if current != last_step:
            try:
                percent = int((current / total) * 100)
                text = f"Generating... {percent}% (Step {current}/{total})"
                await context.bot.edit_message_text(chat_id=chat_id, message_id=message_id, text=text)
                last_step = current
            except Exception:
                pass
        if current >= total:
            break
        await asyncio.sleep(2)

async def perform_generation_and_send(prompt, user, context, loading_message, mode="text2img", size=(512,512), steps=20):
    load_models()
    user_id = user.id

    prompt_for_model, original_prompt, detected_lang, was_translated = detect_and_translate(prompt)

    ok, reason = check_rate_limit(user_id)
    if not ok:
        await loading_message.edit_text("Access denied (limit/ban).")
        return

    increment_usage(user_id)

    w, h = size
    w, h = clamp_and_align_size(w, h)

    active_progress[user_id] = {"current": 0, "total": steps}
    progress_task = asyncio.create_task(update_progress_message(context, user.id, loading_message.message_id, user_id))

    loop = asyncio.get_running_loop()

    inpaint_image_path = context.user_data.get("inpaint_image_path")

    try:
        init_img = None
        mask = None

        if mode == "inpaint":
            if not inpaint_image_path or not os.path.exists(inpaint_image_path):
                active_progress.pop(user_id, None)
                try:
                    await progress_task
                except Exception:
                    pass
                await loading_message.edit_text("Original photo missing. Please restart.")
                return

            init_img = Image.open(inpaint_image_path).convert("RGB").resize((w, h))
            mask = Image.new("L", (w, h), 255)

            img, nsfw_flag = await loop.run_in_executor(
                None, run_generation_thread, pipe_inpaint, prompt_for_model, w, h, user_id, init_img, mask, steps
            )

        else:
            img, nsfw_flag = await loop.run_in_executor(
                None, run_generation_thread, pipe_txt2img, prompt_for_model, w, h, user_id, None, None, steps
            )

        if img is None:
            active_progress.pop(user_id, None)
            try:
                await progress_task
            except Exception:
                pass
            refund_usage(user_id)
            try:
                await loading_message.edit_text("Generation failed (no image produced). Your usage was refunded.")
            except Exception:
                pass
            return

        black_image = is_fully_black_image(img)

        if nsfw_flag or black_image:
            active_progress.pop(user_id, None)
            try:
                await progress_task
            except Exception:
                pass
            refund_usage(user_id)
            try:
                if nsfw_flag:
                    await loading_message.edit_text("❌ Generation blocked — NSFW content detected. Your daily usage was refunded.")
                else:
                    await loading_message.edit_text("❌ Generation blocked — image was fully black (safety filter).\nYour daily usage was refunded.")
            except Exception:
                pass
            return

        active_progress.pop(user_id, None)
        try:
            await progress_task
        except Exception:
            pass

        bio = BytesIO()
        img.save(bio, format="PNG")
        bio.seek(0)

        caption = f"Prompt: {original_prompt}\nSize: {w}x{h}\nSteps: {steps}"
        try:
            await loading_message.delete()
        except Exception:
            pass

        await context.bot.send_photo(chat_id=user.id, photo=InputFile(bio, filename="result.png"), caption=caption, reply_markup=postgen_keyboard())

        context.user_data["last_prompt"] = original_prompt
        context.user_data["last_user_id"] = user_id
        context.user_data["last_steps"] = steps

    except Exception as e:
        active_progress.pop(user_id, None)
        try:
            await progress_task
        except Exception:
            pass
        logger.exception("Generation Error")
        refund_usage(user_id)
        try:
            await loading_message.edit_text(f"Error: {str(e)}")
        except Exception:
            pass

    finally:
        try:
            inpaint_image_path = context.user_data.pop("inpaint_image_path", inpaint_image_path)
        except Exception:
            inpaint_image_path = None

        if inpaint_image_path:
            try:
                if os.path.exists(inpaint_image_path):
                    os.remove(inpaint_image_path)
            except Exception:
                logger.debug(f"Failed to remove temp file: {inpaint_image_path}", exc_info=True)

        try:
            if loading_message:
                try:
                    await loading_message.delete()
                except Exception:
                    try:
                        await loading_message.edit_text("Finished.")
                    except Exception:
                        pass
        except Exception:
            pass

        try:
            if not progress_task.done():
                progress_task.cancel()
                try:
                    await progress_task
                except Exception:
                    pass
        except Exception:
            pass

async def callback_query_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    data = query.data
    user = query.from_user
    ensure_user_entry(user.username if user.username else "", user.id)

    if data == "start_flow":
        context.user_data.clear()
        try:
            await query.message.delete()
        except Exception:
            pass
        await query.message.reply_text("Select mode:", reply_markup=mode_choice_keyboard())
        return

    if data.startswith("steps_"):
        steps = int(data.split("_",1)[1])
        if context.user_data.get("awaiting_steps") and context.user_data.get("pending_prompt"):
            prompt = context.user_data.pop("pending_prompt")
            context.user_data.pop("awaiting_steps", None)
            await query.message.reply_text(f"Starting generation with {steps} steps...")
            loading_message = await query.message.reply_text("Initializing...")
            await perform_generation_and_send(prompt, query.from_user, context, loading_message, mode=context.user_data.get("mode", "text2img"), size=context.user_data.get("size", (512,512)), steps=steps)
        else:
            await query.answer("No prompt pending.", show_alert=True)
        return

    if data == "mode_text2img":
        context.user_data["mode"] = "text2img"
        try:
            await query.message.delete()
        except Exception:
            pass
        await query.message.reply_text("Select size:", reply_markup=size_choice_keyboard())
        return

    if data == "mode_inpaint":
        context.user_data["mode"] = "inpaint"
        try:
            await query.message.delete()
        except Exception:
            pass
        await query.message.reply_text("Select size for output:", reply_markup=size_choice_keyboard())
        return

    if data == "mode_removebg":
        context.user_data["mode"] = "removebg"
        try:
            await query.message.delete()
        except Exception:
            pass
        await query.message.reply_text("Send the photo to remove the background.")
        context.user_data["awaiting_bg_photo"] = True
        return

    if data.startswith("size_"):
        size_part = data.split("_", 1)[1]
        if "x" in size_part:
            w, h = map(int, size_part.split("x"))
        else:
            w, h = None, None
            
        if size_part == "custom":
            await query.message.edit_text("Enter size as WxH (e.g. 512x512). Min 64, Max 1024.")
            context.user_data["awaiting_custom_size"] = True
            return
        else:
            w, h = clamp_and_align_size(w, h)
            context.user_data["size"] = (w, h)
            if context.user_data.get("mode") == "inpaint":
                await query.message.edit_text(f"Size {w}x{h}. Now send the photo.")
                context.user_data["awaiting_photo_for_inpaint"] = True
            else:
                await query.message.edit_text(f"Size {w}x{h}. Describe the image.")
                context.user_data["awaiting_prompt"] = True
            return

    if data in ["repeat", "style"]:
        if "last_prompt" not in context.user_data:
            await query.message.reply_text("No previous prompt found.")
            return
        prompt = context.user_data["last_prompt"]
        steps = context.user_data.get("last_steps", 20)
        if data == "style":
            prompt = "masterpiece, high quality, " + prompt
        
        loading_message = await query.message.reply_text("Initializing...")
        await perform_generation_and_send(prompt, user, context, loading_message, mode="text2img", size=context.user_data.get("size", (512,512)), steps=steps)
        return

async def text_message_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip()
    user = update.effective_user
    ensure_user_entry(user.username, user.id)

    if text.startswith("/"):
        if text.startswith("/ban") and user.id in ADMINS:
            try:
                target = text.split()[1].replace("@","")
                for k, v in users.items():
                    if v.get("username") == target or k == target:
                        v["banned"] = True
                        save_users(users)
                        await update.message.reply_text(f"Banned {target}")
                        return
                await update.message.reply_text("User not found.")
            except:
                await update.message.reply_text("Usage: /ban username")
            return
        if text.startswith("/unban") and user.id in ADMINS:
            try:
                target = text.split()[1].replace("@","")
                for k, v in users.items():
                    if v.get("username") == target or k == target:
                        v["banned"] = False
                        save_users(users)
                        await update.message.reply_text(f"Unbanned {target}")
                        return
                await update.message.reply_text("User not found.")
            except:
                await update.message.reply_text("Usage: /unban username")
            return
        await update.message.reply_text("Unknown command.")
        return

    if context.user_data.get("awaiting_custom_size"):
        try:
            w, h = map(int, text.lower().split("x"))
            w, h = clamp_and_align_size(w, h)
            context.user_data["size"] = (w, h)
            context.user_data.pop("awaiting_custom_size")
            
            if context.user_data.get("mode") == "inpaint":
                await update.message.reply_text(f"Set to {w}x{h}. Send photo.")
                context.user_data["awaiting_photo_for_inpaint"] = True
            else:
                await update.message.reply_text(f"Set to {w}x{h}. Enter prompt.")
                context.user_data["awaiting_prompt"] = True
        except:
            await update.message.reply_text("Invalid format. Use WxH.")
        return

    if context.user_data.get("awaiting_prompt"):
        context.user_data.pop("awaiting_prompt")
        context.user_data["pending_prompt"] = text
        context.user_data["awaiting_steps"] = True
        await update.message.reply_text("Choose number of steps (less = faster, worse):", reply_markup=steps_choice_keyboard())
        return
        
    if context.user_data.get("awaiting_inpaint_prompt"):
        context.user_data.pop("awaiting_inpaint_prompt")
        loading_message = await update.message.reply_text("Initializing...")
        await perform_generation_and_send(text, user, context, loading_message, mode="inpaint", size=context.user_data.get("size", (512,512)))
        return

    await update.message.reply_text("Please use the menu.")

async def photo_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user

    if context.user_data.get("awaiting_bg_photo"):
        if not REMBG_AVAILABLE:
            await update.message.reply_text("Module 'rembg' is not installed.")
            return

        loading = await update.message.reply_text("Removing background...")
        try:
            photo = update.message.photo[-1]
            bio = BytesIO()
            await photo.get_file().download(out=bio)
            bio.seek(0)

            output = rembg_remove(bio.read())

            out_bio = BytesIO(output)
            out_bio.seek(0)

            await loading.delete()
            await update.message.reply_document(
                document=InputFile(out_bio, filename="no_bg.png")
            )

            context.user_data.pop("awaiting_bg_photo", None)

        except Exception as e:
            await loading.edit_text(f"Error: {e}")

        return

    if context.user_data.get("awaiting_photo_for_inpaint"):
        try:
            photo = update.message.photo[-1]
            bio = BytesIO()
            await photo.get_file().download(out=bio)
            bio.seek(0)

            img = Image.open(bio).convert("RGBA")
            path = f"tmp_{user.id}.png"
            img.save(path)

            context.user_data["inpaint_image_path"] = path
            context.user_data.pop("awaiting_photo_for_inpaint", None)
            context.user_data["awaiting_inpaint_prompt"] = True

            await update.message.reply_text(
                "Photo received. Now describe what to add/change."
            )

        except Exception as e:
            await update.message.reply_text(f"Failed to process image: {e}")

        return

    await update.message.reply_text("Unexpected photo. Use the menu.")

async def main():
    app = ApplicationBuilder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CallbackQueryHandler(callback_query_handler))
    app.add_handler(MessageHandler(filters.PHOTO, photo_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, text_message_handler))

    asyncio.create_task(keep_alive_ping())

    print("FHome AI Art bot starting...")
    print("Version: 5.8.4")

    await app.run_polling()

if __name__ == "__main__":
    asyncio.run(main())
