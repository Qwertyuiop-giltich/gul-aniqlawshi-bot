import gc
import html
import io
import json
import os
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"Gul aniqlawshi bot islemekte!")

    def do_HEAD(self):
        self.send_response(200)
        self.end_headers()

    def log_message(self, format, *args):
        return


def start_health_server():
    port = int(os.getenv("PORT", 10000))
    server = ThreadingHTTPServer(("0.0.0.0", port), HealthHandler)
    server.serve_forever()


if __name__ == "__main__":
    threading.Thread(target=start_health_server, daemon=True).start()

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import telebot
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from telebot import types
from torchvision import models, transforms

torch.set_num_threads(1)

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
MODEL_URL = os.getenv("MODEL_URL", "").strip()

if not BOT_TOKEN:
    raise RuntimeError("BOT_TOKEN kiritilmegen! Render Environment ishine BOT_TOKEN qosıń.")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1-Model (102 klass ConvNeXt-Tiny)
MODEL1_PATH = os.path.join(BASE_DIR, "flower_convnext_tiny.pth")
CLASSES1_PATH = os.path.join(BASE_DIR, "class_names.json")

# 2-Model (1001 klass global gúller MobileNetV3-Small)
MODEL2_PATH = os.path.join(BASE_DIR, "global_flower_model.pth")
CLASSES2_PATH = os.path.join(BASE_DIR, "global_class_names.json")

if not os.path.exists(MODEL1_PATH) and MODEL_URL:
    urllib.request.urlretrieve(MODEL_URL, MODEL1_PATH)

bot = telebot.TeleBot(BOT_TOKEN)


def get_main_keyboard():
    markup = types.ReplyKeyboardMarkup(resize_keyboard=True)
    markup.add(types.KeyboardButton("📸 Gúl súwretin jiberiw"))
    return markup


def load_classes(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        return raw
    first_key = next(iter(raw))
    if str(first_key).isdigit():
        return [raw[str(i)] for i in range(len(raw))]
    return [k for k, _ in sorted(raw.items(), key=lambda x: x[1])]


class_names_1 = load_classes(CLASSES1_PATH)
class_names_2 = load_classes(CLASSES2_PATH)
NOT_FLOWER_IDX = class_names_2.index("000_not_a_flower") if "000_not_a_flower" in class_names_2 else -1

# 1-Modeldi júklew (ConvNeXt-Tiny)
cp1 = torch.load(MODEL1_PATH, map_location="cpu", weights_only=False, mmap=True)
sd1 = cp1["model_state_dict"] if isinstance(cp1, dict) and "model_state_dict" in cp1 else cp1
model1 = models.convnext_tiny(weights=None)
if any("classifier.2.1" in k for k in sd1):
    model1.classifier[2] = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(model1.classifier[2].in_features, len(class_names_1)),
    )
else:
    model1.classifier[2] = nn.Linear(model1.classifier[2].in_features, len(class_names_1))
model1.load_state_dict(sd1, assign=True)
model1.eval()
del cp1, sd1

# 2-Modeldi júklew (MobileNetV3-Small)
cp2 = torch.load(MODEL2_PATH, map_location="cpu", weights_only=False, mmap=True)
sd2 = cp2["model_state_dict"] if isinstance(cp2, dict) and "model_state_dict" in cp2 else cp2
model2 = models.mobilenet_v3_small(weights=None)
model2.classifier[3] = nn.Linear(model2.classifier[3].in_features, len(class_names_2))
model2.load_state_dict(sd2, assign=True)
model2.eval()
del cp2, sd2

gc.collect()

img_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def predict_with_model(model, classes, pil_img, not_flower_idx=-1):
    with torch.inference_mode():
        p1 = torch.softmax(model(img_transform(pil_img).unsqueeze(0)), dim=1)[0]
        p2 = torch.softmax(model(img_transform(ImageOps.mirror(pil_img)).unsqueeze(0)), dim=1)[0]
        probs = (p1 + p2) * 0.5
        top_prob, top_idx = torch.max(probs, dim=0)
        nf_pct = probs[not_flower_idx].item() * 100 if not_flower_idx >= 0 else 0.0
    return classes[top_idx.item()], top_prob.item() * 100, nf_pct


@bot.message_handler(commands=["start", "help"])
def send_welcome(message):
    bot.send_message(
        message.chat.id,
        "Assalawma áleykum! Maǵan gúl súwretin jiberiń — men onıń túrin anıqlap beremen.\n\n"
        "Súwret jiberiw ushın tómendegi 📎 (skrepka) belgisin basıp, galereyadan súwret tańlań.",
        reply_markup=get_main_keyboard(),
    )


def process_image_bytes(message, image_bytes):
    wait_msg = bot.reply_to(message, "Súwret tekserilmekte...")
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image).convert("RGB")

        top1_name, top1_pct, _ = predict_with_model(model1, class_names_1, image)
        g_name, g_pct, nf_pct = predict_with_model(model2, class_names_2, image, NOT_FLOWER_IDX)

        if g_name == "000_not_a_flower" or nf_pct >= 10.0 or (top1_pct < 85.0 and g_pct < 20.0):
            reply_text = (
                "❌ <b>Bul súwret gúl emes!</b>\n"
                "Ótinish, tek gúldiń anıq súwretin jiberiń."
            )
        elif top1_pct >= 85.0:
            clean_name = html.escape(top1_name.replace("_", " "))
            reply_text = (
                f"🌺 <b>Gúl túri:</b> {clean_name}\n"
                f"🎯 <b>Isenim dárejesi:</b> {top1_pct:.2f}%"
            )
        else:
            clean_name = html.escape(g_name.replace("_", " "))
            reply_text = (
                f"🌺 <b>Gúl túri:</b> {clean_name}\n"
                f"🎯 <b>Isenim dárejesi:</b> {g_pct:.2f}%"
            )

        bot.edit_message_text(
            chat_id=message.chat.id,
            message_id=wait_msg.message_id,
            text=reply_text,
            parse_mode="HTML",
        )
    except Exception as e:
        bot.edit_message_text(
            chat_id=message.chat.id,
            message_id=wait_msg.message_id,
            text=f"Qátelik júz berdi: {e}",
        )
    finally:
        gc.collect()


@bot.message_handler(content_types=["photo"])
def handle_photo(message):
    file_info = bot.get_file(message.photo[-1].file_id)
    downloaded = bot.download_file(file_info.file_path)
    process_image_bytes(message, downloaded)


@bot.message_handler(content_types=["document"])
def handle_document(message):
    if message.document.mime_type and message.document.mime_type.startswith("image/"):
        file_info = bot.get_file(message.document.file_id)
        downloaded = bot.download_file(file_info.file_path)
        process_image_bytes(message, downloaded)
    else:
        bot.reply_to(
            message,
            "Ótinish, tek súwret faylın jiberiń.",
            reply_markup=get_main_keyboard(),
        )


@bot.message_handler(content_types=["text"])
def handle_text(message):
    if message.text == "📸 Gúl súwretin jiberiw":
        bot.send_message(
            message.chat.id,
            "📎 Tómendegi skrepka (📎) belgisin basıp, galereyadan gúl súwretin tańlap jiberiń!",
            reply_markup=get_main_keyboard(),
        )
    else:
        bot.send_message(
            message.chat.id,
            "Maǵan tekst emes, gúl súwretin jiberiń (tómendegi 📎 belgisi arqalı).",
            reply_markup=get_main_keyboard(),
        )


if __name__ == "__main__":
    print("Eki model de júklendi hám bot iske tústi!")
    bot.infinity_polling(skip_pending=True, timeout=30, long_polling_timeout=30)
