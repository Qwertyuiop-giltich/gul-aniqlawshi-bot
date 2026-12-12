import base64
import gc
import html
import io
import json
import logging
import os
import re
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer

import requests
import telebot
from telebot import types
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import models, transforms
from openai import OpenAI

torch.set_num_threads(1)
telebot.logger.setLevel(logging.CRITICAL)
telebot.apihelper.CONNECT_TIMEOUT = 15
telebot.apihelper.READ_TIMEOUT = 25

# ================== SAZLAWLAR ==================
BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
API_KEY = os.getenv("API_KEY", "").strip()
RAW_BASE_URL = os.getenv("BASE_URL", "https://api.router.ai/v1").strip().rstrip("/")
if RAW_BASE_URL and not RAW_BASE_URL.endswith("/v1"):
    RAW_BASE_URL += "/v1"
BASE_URL = RAW_BASE_URL

MODEL_URL = os.getenv(
    "MODEL_URL",
    "https://github.com/Qwertyuiop-giltich/gul-aniqlawshi-bot/releases/download/v1.0/flower_convnext_tiny.pth",
).strip()
MODEL_PATH = "flower_convnext_tiny.pth"
CLASSES_PATH = "class_names.json"

LOCAL_CONF_THRESHOLD = 0.88
WORKING_MODEL = None

FALLBACK_MODELS = [
    "google/gemini-2.5-flash",
    "google/gemini-2.5-flash-lite",
    "google/gemini-2.0-flash-001",
    "google/gemini-3-flash-preview",
    "openai/gpt-4o-mini",
    "gpt-4o-mini",
]

if not BOT_TOKEN:
    raise ValueError("BOT_TOKEN tabılmadı! Render Environment Variables bólimine BOT_TOKEN qosıń.")


# ================== 24/7 HEALTH SERVER ==================
class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"Gul aniqlawshi bot 24/7 islep tur!")

    def log_message(self, format, *args):
        pass


def start_health_server():
    port = int(os.getenv("PORT", 10000))
    server = HTTPServer(("0.0.0.0", port), HealthHandler)
    server.serve_forever()


threading.Thread(target=start_health_server, daemon=True).start()

# ================== MODELDI JÚKLEW ==================
if not os.path.exists(MODEL_PATH):
    print("Model faylı GitHub Releasesʼten júklenip atır...")
    with requests.get(MODEL_URL, stream=True, timeout=180) as r:
        r.raise_for_status()
        with open(MODEL_PATH, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                f.write(chunk)
    print("Model tabıslı júklendi!")

bot = telebot.TeleBot(BOT_TOKEN)
ai_client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=25.0) if API_KEY else None
device = torch.device("cpu")

with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    oxford_classes = json.load(f)

checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True, mmap=True)
num_oxford = checkpoint.get("num_classes", len(oxford_classes))

flower_model = models.convnext_tiny(weights=None)
in_features = flower_model.classifier[-1].in_features
flower_model.classifier[-1] = nn.Sequential(
    nn.Dropout(p=0.3),
    nn.Linear(in_features, num_oxford),
)
flower_model.load_state_dict(checkpoint["model_state_dict"], assign=True)
del checkpoint
gc.collect()

flower_model.to(device)
flower_model.eval()

scan_transform = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

infer_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ================== SMARTCROP & ZOOMCROP ==================
def auto_crop_flower(img: Image.Image):
    w, h = img.size
    scan_tensor = scan_transform(img).unsqueeze(0).to(device)

    with torch.inference_mode():
        feat = flower_model.features(scan_tensor)
        norm_feat = flower_model.classifier[0](feat)
        linear_layer = flower_model.classifier[-1][1]

        spatial_logits = F.conv2d(
            norm_feat,
            linear_layer.weight[:, :, None, None],
            linear_layer.bias,
        )[0]

        class_max_scores, _ = torch.max(spatial_logits, dim=0)
        neural_energy = torch.logsumexp(spatial_logits, dim=0)
        neural_heat = (neural_energy - neural_energy.min()) / (
            neural_energy.max() - neural_energy.min() + 1e-8
        )

    small_rgb = transforms.ToTensor()(img.resize((12, 12), Image.Resampling.BILINEAR)).to(device)
    r, g, b = small_rgb[0], small_rgb[1], small_rgb[2]
    max_c = torch.max(small_rgb, dim=0).values
    min_c = torch.min(small_rgb, dim=0).values
    saturation = (max_c - min_c) / (max_c + 1e-6)
    blue_penalty = torch.clamp(b - torch.max(r, g), min=0.0) * 1.5
    color_score = torch.clamp(saturation - blue_penalty, min=0.0)
    color_heat = (color_score - color_score.min()) / (color_score.max() - color_score.min() + 1e-8)

    heat = 0.60 * neural_heat + 0.40 * color_heat
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)

    grid_h, grid_w = heat.shape
    peak_idx = int(torch.argmax(heat).item())
    peak_y, peak_x = divmod(peak_idx, grid_w)

    active = (heat >= 0.46).cpu().tolist()
    visited = set()
    queue = deque([(peak_y, peak_x)])
    visited.add((peak_y, peak_x))

    while queue:
        cy, cx = queue.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < grid_h and 0 <= nx < grid_w and (ny, nx) not in visited:
                    if active[ny][nx]:
                        visited.add((ny, nx))
                        queue.append((ny, nx))

    ys = [p[0] for p in visited]
    xs = [p[1] for p in visited]

    nx1 = max(0.0, (min(xs) - 0.30) / grid_w)
    ny1 = max(0.0, (min(ys) - 0.30) / grid_h)
    nx2 = min(1.0, (max(xs) + 1.20) / grid_w)
    ny2 = min(1.0, (max(ys) + 1.20) / grid_h)

    left, top, right, bottom = int(nx1 * w), int(ny1 * h), int(nx2 * w), int(ny2 * h)
    if (right - left) >= 48 and (bottom - top) >= 48:
        auto_crop = img.crop((left, top, right, bottom))
    else:
        nx1, ny1, nx2, ny2 = 0.0, 0.0, 1.0, 1.0
        auto_crop = img

    c_min, c_max = class_max_scores.min(), class_max_scores.max()
    class_heat = (class_max_scores - c_min) / (c_max - c_min + 1e-8)
    zoom_priority = 0.55 * class_heat + 0.45 * color_heat

    best_cell = max(visited, key=lambda p: float(zoom_priority[p[0], p[1]].item()))
    peak_norm_x = (best_cell[1] + 0.5) / grid_w
    peak_norm_y = (best_cell[0] + 0.5) / grid_h

    rel_cx = min(0.75, max(0.25, (peak_norm_x - nx1) / max(nx2 - nx1, 1e-6)))
    rel_cy = min(0.75, max(0.25, (peak_norm_y - ny1) / max(ny2 - ny1, 1e-6)))

    cw, ch = auto_crop.size
    zoom_span = 0.40
    zx1 = int(max(0.0, rel_cx - zoom_span / 2.0) * cw)
    zy1 = int(max(0.0, rel_cy - zoom_span / 2.0) * ch)
    zx2 = int(min(1.0, rel_cx + zoom_span / 2.0) * cw)
    zy2 = int(min(1.0, rel_cy + zoom_span / 2.0) * ch)
    zoom_crop = auto_crop.crop((zx1, zy1, zx2, zy2)) if (zx2 - zx1 >= 32 and zy2 - zy1 >= 32) else auto_crop

    return auto_crop, zoom_crop


# ================== GEMINI FLASH UNIVERSAL VISION ==================
def get_candidate_models():
    gemini_flash = []
    other_gemini = []
    other_vision = []
    skip_words = (
        "embedding", "tts", "whisper", "dall-e", "wan", "seedance",
        "veo", "kling", "flux", "audio", "realtime", "image-generation",
    )

    if ai_client is not None:
        try:
            for m in ai_client.models.list():
                m_id = m.id
                low = m_id.lower()
                if any(s in low for s in skip_words):
                    continue
                if "gemini" in low and "flash" in low:
                    gemini_flash.append(m_id)
                elif "gemini" in low:
                    other_gemini.append(m_id)
                elif any(v in low for v in ("gpt-4o", "gpt-4.1", "qwen-vl", "claude-3", "claude-sonnet")):
                    other_vision.append(m_id)
        except Exception as e:
            print(f"Models list qáteligi: {e}")

    ordered = []
    if WORKING_MODEL:
        ordered.append(WORKING_MODEL)
    for item in gemini_flash + other_gemini + FALLBACK_MODELS + other_vision:
        if item not in ordered:
            ordered.append(item)
    return ordered


def identify_flower_with_gemini(pil_img: Image.Image):
    global WORKING_MODEL
    if ai_client is None:
        return None, "API_KEY kiritilmegen"

    img_copy = pil_img.copy()
    img_copy.thumbnail((1024, 1024))
    buf = io.BytesIO()
    img_copy.save(buf, format="JPEG", quality=90)
    b64_img = base64.b64encode(buf.getvalue()).decode("utf-8")

    prompt = (
        "Analyze this image carefully. Check if the image depicts any flower, blossom, bouquet, "
        "flowering plant, houseplant, succulent, or ornamental plant (whether in nature, a garden, a pot, "
        "a studio photo, or a bouquet). "
        "If the image does NOT show a flower or plant at all (for example: a car, person, animal, phone, "
        "food, building, or random object without flowers), set is_flower to false. "
        "If it shows a flower or plant, identify its exact species/common name in English AND Uzbek "
        "(formatted like 'Tulip - Lola', 'Orchid - Orxideya', 'Rose - Atirgul'), plus 2 close alternatives. "
        "Respond ONLY with raw JSON (no markdown, no explanation): "
        '{"is_flower": true, "model": "English Name - O\'zbekcha nomi", "confidence": 96.5, '
        '"alternatives": [{"model": "Alt 1 English - O\'zbekcha", "confidence": 2.1}, '
        '{"model": "Alt 2 English - O\'zbekcha", "confidence": 1.0}]}'
    )

    last_err = "Gemini Flash modeli tabılmadı"
    for model_name in get_candidate_models():
        try:
            response = ai_client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                            },
                        ],
                    }
                ],
                temperature=0.1,
                max_tokens=800,
            )
            raw_text = (response.choices[0].message.content or "").strip()
            match = re.search(r"\{.*\}", raw_text, re.DOTALL)
            data = json.loads(match.group(0) if match else raw_text)
            WORKING_MODEL = model_name
            print(f"✅ Islegen model: {model_name}")
            return data, None
        except Exception as e:
            last_err = f"{model_name} -> {e}"
            print(f"❌ [{model_name}] qátelik: {e}")

    return None, last_err


# ================== INTERFEYS HÁM ANALIZ ==================
def main_keyboard():
    markup = types.ReplyKeyboardMarkup(resize_keyboard=True)
    btn_send = types.KeyboardButton("📸 Gúl súwretin jiberiw")
    markup.add(btn_send)
    return markup


def make_bar(percent: float, length: int = 10) -> str:
    filled = int(round((percent / 100.0) * length))
    filled = max(0, min(length, filled))
    return "▓" * filled + "░" * (length - filled)


def analyze_image(image_bytes: bytes, top_k: int = 3):
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    auto_crop, zoom_crop = auto_crop_flower(img)
    views = [auto_crop, zoom_crop, img]

    with torch.inference_mode():
        cx_batch = torch.stack([infer_transform(v) for v in views]).to(device)
        cx_logits = flower_model(cx_batch)
        cx_probs_all = torch.softmax(cx_logits, dim=1)
        cx_max_confs, _ = torch.max(cx_probs_all, dim=1)
        best_view = int(torch.argmax(cx_max_confs).item())
        probs = cx_probs_all[best_view]
        top_conf = cx_max_confs[best_view].item()
        entropy = -(probs * torch.log(probs + 1e-12)).sum().item()

    # 1. Dataset ishindegi 102 gúlden biri joqarı isenim menen tabılsa:
    if top_conf >= LOCAL_CONF_THRESHOLD and entropy < 1.5:
        top_probs, top_indices = torch.topk(probs, top_k)
        results = [
            (oxford_classes[idx.item()], prob.item() * 100.0)
            for prob, idx in zip(top_probs, top_indices)
        ]
        gc.collect()
        return True, results, auto_crop

    # 2. Datasetta joq gúller yamasa gúl emes súwretler ushın Gemini Flash:
    gemini_data, _ = identify_flower_with_gemini(img)
    if gemini_data is not None:
        if not gemini_data.get("is_flower", True):
            gc.collect()
            return False, [], auto_crop

        g_model = str(gemini_data.get("model", "Belgisiz gúl"))
        g_conf = float(gemini_data.get("confidence", 95.0))
        results = [(g_model, g_conf)]
        for alt in gemini_data.get("alternatives", [])[:2]:
            results.append((str(alt.get("model", "")), float(alt.get("confidence", 0.0))))
        gc.collect()
        return True, results, auto_crop

    # 3. Eger API waqtınsha islemese — jergilikli entropiya filtri:
    if top_conf < 0.35 and entropy > 3.2:
        gc.collect()
        return False, [], auto_crop

    top_probs, top_indices = torch.topk(probs, top_k)
    results = [
        (oxford_classes[idx.item()], prob.item() * 100.0)
        for prob, idx in zip(top_probs, top_indices)
    ]
    gc.collect()
    return True, results, auto_crop


@bot.message_handler(commands=["start"])
@bot.message_handler(func=lambda m: m.text == "📸 Gúl súwretin jiberiw")
def cmd_start(message):
    text = (
        "Assalawma aleykum! 🌸\n\n"
        "Men jiberilgen súwretten <b>gúl bólimin avtomat kesip alıp</b>, onıń "
        "<b>gúl yamasa gúl emes ekenin</b> hám dúnya júzindegi qaysı gúl túrine kiretuǵının anıqlayman.\n\n"
        "📸 <b>Iltimas, tekseriw ushın gúl súwretin jiberiń!</b>"
    )
    bot.send_message(message.chat.id, text, parse_mode="HTML", reply_markup=main_keyboard())


@bot.message_handler(content_types=["photo", "document"])
def handle_photo(message):
    if message.content_type == "document":
        if not (message.document.mime_type and message.document.mime_type.startswith("image/")):
            bot.reply_to(message, "📸 Iltimas, tek súwret faylın jiberiń!")
            return
        file_id = message.document.file_id
    else:
        file_id = message.photo[-1].file_id

    wait_msg = bot.reply_to(message, "🔍 Súwret tekserilip atır...")
    try:
        file_info = bot.get_file(file_id)
        img_bytes = bot.download_file(file_info.file_path)

        is_flower, preds, cropped_img = analyze_image(img_bytes, top_k=3)

        if not is_flower:
            text = (
                "❌ <b>Bul súwret GÚL EMES!</b>\n\n"
                "🔎 Súwrette basqa obyekt anıqlandı.\n"
                "📸 Iltimas, anıq <b>gúl súwretin</b> jiberiń!"
            )
            bot.edit_message_text(text, chat_id=message.chat.id, message_id=wait_msg.message_id, parse_mode="HTML")
            return

        best_name, best_conf = preds[0]
        safe_best = html.escape(best_name)
        lines = [
            "✅ <b>Bul súwret GÚL!</b> <i>(Avtomat kesip alındı)</i>",
            f"🌺 <b>Gúl túri:</b> <b>{safe_best}</b>",
            f"🎯 <b>Isenim dárejesi:</b> <code>{best_conf:.1f}%</code>  <code>{make_bar(best_conf)}</code>",
            "\n📊 <b>Eń jaqın 3 túr:</b>",
        ]
        medals = ["🥇", "🥈", "🥉"]
        for i, (name, conf) in enumerate(preds[:3]):
            safe_name = html.escape(name)
            lines.append(f"{medals[i]} <b>{safe_name}</b> — <code>{conf:.1f}%</code>\n<code>{make_bar(conf, 8)}</code>")

        lines.append("\n📸 Jáne basqa gúl súwretin jiberiwińiz múmkin!")

        crop_buffer = io.BytesIO()
        cropped_img.save(crop_buffer, format="JPEG", quality=92)
        crop_buffer.seek(0)

        try:
            bot.delete_message(chat_id=message.chat.id, message_id=wait_msg.message_id)
        except Exception:
            pass

        bot.send_photo(
            message.chat.id,
            crop_buffer,
            caption="\n".join(lines),
            parse_mode="HTML",
            reply_to_message_id=message.message_id,
        )
    except Exception as e:
        safe_err = html.escape(str(e))
        bot.edit_message_text(
            f"❌ Qátelik júz berdi:\n<code>{safe_err}</code>",
            chat_id=message.chat.id,
            message_id=wait_msg.message_id,
            parse_mode="HTML",
        )


@bot.message_handler(func=lambda m: True)
def handle_other_text(message):
    bot.send_message(
        message.chat.id,
        "📸 Iltimas, <b>gúl súwretin</b> jiberiń yamasa tómendegi <b>📸 Gúl súwretin jiberiw</b> túymesin basıń!",
        parse_mode="HTML",
        reply_markup=main_keyboard(),
    )


if __name__ == "__main__":
    print("✅ Gúl anıqlawshı bot (ConvNeXt-Tiny + Gemini Flash) 24/7 iske tústi!")
    bot.infinity_polling(skip_pending=True, timeout=20, long_polling_timeout=20)
