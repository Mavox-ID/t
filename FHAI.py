import os
import json
import asyncio
import logging
import threading
import requests
from datetime import datetime, date
from io import BytesIO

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

TOKEN = os.environ.get("FHAI_TOKEN")
ADMINS = ["mavox_id"]
USERS_DB = "users.json"
MODEL_NAME = "runwayml/stable-diffusion-v1-5"
DEVICE = "cpu"
DEFAULT_DAILY_LIMIT = 3
active_progress = {}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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

pipe_txt2img = StableDiffusionPipeline.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)
pipe_txt2img = pipe_txt2img.to(DEVICE)
pipe_txt2img.enable_attention_slicing()

pipe_inpaint = StableDiffusionInpaintPipeline.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)
pipe_inpaint = pipe_inpaint.to(DEVICE)
pipe_inpaint.enable_attention_slicing()

def clamp_and_align_size(w, h):
    w = max(50, min(1024, int(w)))
    h = max(50, min(1024, int(h)))
    w = (w // 8) * 8
    h = (h // 8) * 8
    if w < 64: w = 64
    if h < 64: h = 64
    return w, h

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
    await update.message.reply_text(
        "Welcome to FHome AI Art.\nSelect an action:",
        reply_markup=main_menu_keyboard()
    )

def generation_callback(pipe, step_index, timestep, callback_kwargs, user_id):
    if user_id in active_progress:
        active_progress[user_id]["current"] = step_index + 1
    return callback_kwargs

def run_generation_thread(func, prompt, w, h, user_id, init_img=None, mask_img=None):
    generator = torch.Generator(device=DEVICE).manual_seed(int(datetime.now().timestamp()) % (2**31-1))
    
    def callback_wrapper(pipe, step_index, timestep, callback_kwargs):
        return generation_callback(pipe, step_index, timestep, callback_kwargs, user_id)

    if init_img:
        output = func(
            prompt=prompt,
            image=init_img,
            mask_image=mask_img,
            height=h,
            width=w,
            num_inference_steps=20,
            generator=generator,
            callback_on_step_end=callback_wrapper
        )
    else:
        output = func(
            prompt=prompt,
            height=h,
            width=w,
            num_inference_steps=20,
            generator=generator,
            callback_on_step_end=callback_wrapper
        )
    return output.images[0]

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

async def perform_generation_and_send(prompt, user, context, loading_message, mode="text2img", size=(512,512)):
    user_id = user.id
    ok, reason = check_rate_limit(user_id)
    if not ok:
        await loading_message.edit_text("Access denied (limit/ban).")
        return
    increment_usage(user_id)

    w, h = size
    w, h = clamp_and_align_size(w, h)
    
    active_progress[user_id] = {"current": 0, "total": 20}
    progress_task = asyncio.create_task(update_progress_message(context, user.id, loading_message.message_id, user_id))

    loop = asyncio.get_running_loop()
    
    try:
        if mode == "inpaint":
            inpaint_image_path = context.user_data.get("inpaint_image_path")
            if not inpaint_image_path or not os.path.exists(inpaint_image_path):
                active_progress.pop(user_id, None)
                await loading_message.edit_text("Original photo missing. Please restart.")
                return
            
            init_img = Image.open(inpaint_image_path).convert("RGB").resize((w, h))
            mask = Image.new("RGB", (w, h), color=(255, 255, 255))
            
            img = await loop.run_in_executor(
                None, run_generation_thread, pipe_inpaint, prompt, w, h, user_id, init_img, mask
            )
        else:
            img = await loop.run_in_executor(
                None, run_generation_thread, pipe_txt2img, prompt, w, h, user_id, None, None
            )

        active_progress.pop(user_id, None)
        await progress_task
        
        bio = BytesIO()
        img.save(bio, format="PNG")
        bio.seek(0)
        
        caption = f"Prompt: {prompt}\nSize: {w}x{h}"
        await loading_message.delete()
        await context.bot.send_photo(chat_id=user.id, photo=InputFile(bio, filename="result.png"), caption=caption, reply_markup=postgen_keyboard())
        
        context.user_data["last_prompt"] = prompt
        context.user_data["last_user_id"] = user_id
        
    except Exception as e:
        active_progress.pop(user_id, None)
        logger.exception("Generation Error")
        try:
            await loading_message.edit_text(f"Error: {str(e)}")
        except:
            pass

async def callback_query_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    data = query.data
    user = query.from_user
    ensure_user_entry(user.username if user.username else "", user.id)

    if data == "start_flow":
        context.user_data.clear()
        await query.message.edit_text("Select mode:", reply_markup=mode_choice_keyboard())
        return

    if data == "mode_text2img":
        context.user_data["mode"] = "text2img"
        await query.message.edit_text("Select size:", reply_markup=size_choice_keyboard())
        return

    if data == "mode_inpaint":
        context.user_data["mode"] = "inpaint"
        await query.message.edit_text("Select size for output:", reply_markup=size_choice_keyboard())
        return

    if data == "mode_removebg":
        context.user_data["mode"] = "removebg"
        await query.message.edit_text("Send the photo to remove the background.")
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
        if data == "style":
            prompt = "masterpiece, high quality, " + prompt
        
        loading_message = await query.message.reply_text("Initializing...")
        await perform_generation_and_send(prompt, user, context, loading_message, mode="text2img", size=context.user_data.get("size", (512,512)))
        return

async def text_message_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip()
    user = update.effective_user
    ensure_user_entry(user.username, user.id)

    if text.startswith("/"):
        if text.startswith("/ban") and str(user.id) in ADMINS:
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
        if text.startswith("/unban") and str(user.id) in ADMINS:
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
        loading_message = await update.message.reply_text("Initializing...")
        await perform_generation_and_send(text, user, context, loading_message, mode=context.user_data.get("mode", "text2img"), size=context.user_data.get("size", (512,512)))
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
            await update.message.reply_document(document=InputFile(out_bio, filename="no_bg.png"))
            context.user_data.pop("awaiting_bg_photo")
        except Exception as e:
            await loading.edit_text(f"Error: {e}")
        return

    if context.user_data.get("awaiting_photo_for_inpaint"):
        photo = update.message.photo[-1]
        bio = BytesIO()
        await photo.get_file().download(out=bio)
        bio.seek(0)
        
        img = Image.open(bio).convert("RGBA")
        path = f"tmp_{user.id}.png"
        img.save(path)
        context.user_data["inpaint_image_path"] = path
        context.user_data.pop("awaiting_photo_for_inpaint")
        context.user_data["awaiting_inpaint_prompt"] = True
        await update.message.reply_text("Photo received. Now describe what to add/change.")
        return

    await update.message.reply_text("Unexpected photo. Use the menu.")

def main():
    app = ApplicationBuilder().token(TOKEN).build()
    
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CallbackQueryHandler(callback_query_handler))
    app.add_handler(MessageHandler(filters.PHOTO, photo_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, text_message_handler))

    loop = asyncio.get_event_loop()
    loop.create_task(keep_alive_ping())

    print("Bot is running...")
    app.run_polling()

if __name__ == "__main__":
    main()
