import html
import io
import json
import logging
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
import telebot
from telebot import types

# Tarmoq uzilib-ulanganda konsolga qizil xato chiqarmaslik uchun
telebot.logger.setLevel(logging.CRITICAL)

BOT_TOKEN = os.getenv("BOT_TOKEN", "YOUR_BOT_TOKEN")
MODEL_PATH = "flower_convnext_tiny.pth"
CLASSES_PATH = "class_names.json"

bot = telebot.TeleBot(BOT_TOKEN)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Gul klass nomlarini yuklash
with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

# 2. O'qitilgan gul modelini yuklash
checkpoint = torch.load(MODEL_PATH, map_location=device)
num_classes = checkpoint.get("num_classes", len(class_names))
best_acc = checkpoint.get("best_acc", None)
best_epoch = checkpoint.get("best_epoch", None)
total_epochs = checkpoint.get("epochs", 20)

flower_model = models.convnext_tiny(weights=None)
in_features = flower_model.classifier[-1].in_features
flower_model.classifier[-1] = nn.Sequential(
    nn.Dropout(p=0.3),
    nn.Linear(in_features, num_classes)
)
flower_model.load_state_dict(checkpoint["model_state_dict"])
flower_model.to(device)
flower_model.eval()

# 3. Begona obyektlarni ushlaydigan ImageNet modeli
imagenet_weights = models.ConvNeXt_Tiny_Weights.DEFAULT
general_model = models.convnext_tiny(weights=imagenet_weights).to(device)
general_model.eval()
imagenet_categories = imagenet_weights.meta["categories"]

FLOWER_FRIENDLY_IMAGENET = {
    "daisy", "yellow lady's slipper", "rapeseed", "corn", "acorn", "hip",
    "buckeye", "coral fungus", "agaric", "pot", "vase", "greenhouse",
    "monarch", "admiral", "ringlet", "cabbage butterfly", "sulphur butterfly",
    "lycaenid", "bee", "hummingbird", "cardoon", "artichoke", "head cabbage",
    "broccoli", "cauliflower", "bell pepper", "candle", "handkerchief",
    "velvet", "stole", "kimono", "quilt", "hamper", "shopping basket", "bow"
}

scan_transform = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

infer_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


def get_flower_crops(img: Image.Image):
    """
    1) SmartCrop: Gul hududini to'liq qirqib oladi.
    2) ZoomCrop: Guldasta ichidagi eng faol nuqtani yaqinlashtiradi (101 atirgul kabi rasmlar uchun).
    """
    w, h = img.size
    scan_tensor = scan_transform(img).unsqueeze(0).to(device)

    with torch.inference_mode():
        feat = flower_model.features(scan_tensor)
        norm_feat = flower_model.classifier[0](feat)
        linear_layer = flower_model.classifier[-1][1]

        spatial_logits = F.conv2d(
            norm_feat,
            linear_layer.weight[:, :, None, None],
            linear_layer.bias
        )[0]  # (102, 12, 12)

        cell_scores, _ = torch.max(spatial_logits, dim=0)  # (12, 12)

    s_min = cell_scores.min()
    s_max = cell_scores.max()
    heat = (cell_scores - s_min) / (s_max - s_min + 1e-8)

    # Eng yuqori faollik nuqtasi (ZoomCrop markazi)
    peak_idx = int(torch.argmax(heat).item())
    grid_h, grid_w = heat.shape
    peak_y, peak_x = divmod(peak_idx, grid_w)
    cx = (peak_x + 0.5) / grid_w
    cy = (peak_y + 0.5) / grid_h

    zoom_span = 0.42
    zx1 = int(max(0.0, cx - zoom_span / 2.0) * w)
    zy1 = int(max(0.0, cy - zoom_span / 2.0) * h)
    zx2 = int(min(1.0, cx + zoom_span / 2.0) * w)
    zy2 = int(min(1.0, cy + zoom_span / 2.0) * h)
    zoom_crop = img.crop((zx1, zy1, zx2, zy2)) if (zx2 - zx1 >= 32 and zy2 - zy1 >= 32) else img

    # Umumiy gul hududi (SmartCrop)
    mask = heat >= 0.48
    if mask.sum().item() == 0:
        return img, zoom_crop

    ys, xs = torch.where(mask)
    nx1 = max(0.0, (xs.min().item() - 0.8) / grid_w)
    ny1 = max(0.0, (ys.min().item() - 0.8) / grid_h)
    nx2 = min(1.0, (xs.max().item() + 1.8) / grid_w)
    ny2 = min(1.0, (ys.max().item() + 1.8) / grid_h)

    left, top, right, bottom = int(nx1 * w), int(ny1 * h), int(nx2 * w), int(ny2 * h)
    smart_crop = img.crop((left, top, right, bottom)) if (right - left >= 32 and bottom - top >= 32) else img

    return smart_crop, zoom_crop


def main_keyboard():
    markup = types.ReplyKeyboardMarkup(resize_keyboard=True)
    btn_start = types.KeyboardButton("🌸 Start")
    btn_model = types.KeyboardButton("🧠 Model haqqında")
    btn_help = types.KeyboardButton("ℹ️ Járdem")
    markup.row(btn_start)
    markup.row(btn_model, btn_help)
    return markup


def make_bar(percent: float, length: int = 10) -> str:
    filled = int(round((percent / 100.0) * length))
    filled = max(0, min(length, filled))
    return "▓" * filled + "░" * (length - filled)


def analyze_image(image_bytes: bytes, top_k: int = 3):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    smart_crop, zoom_crop = get_flower_crops(img)

    batch = torch.stack([
        infer_transform(smart_crop),
        infer_transform(zoom_crop),
        infer_transform(img)
    ]).to(device)

    with torch.inference_mode():
        fl_logits = flower_model(batch)
        fl_probs_all = torch.softmax(fl_logits, dim=1)

        max_confs, _ = torch.max(fl_probs_all, dim=1)
        best_view = int(torch.argmax(max_confs).item())
        fl_probs = fl_probs_all[best_view]

        top5_probs, top5_indices = torch.topk(fl_probs, 5)
        entropy = -torch.sum(fl_probs * torch.log(fl_probs + 1e-12)).item()

        gen_logits = general_model(batch[best_view:best_view + 1])
        gen_probs = torch.softmax(gen_logits, dim=1)[0]
        gen_top1_prob, gen_top1_idx = torch.max(gen_probs, dim=0)
        gen_top1_label = imagenet_categories[gen_top1_idx.item()].lower()
        gen_top1_conf = gen_top1_prob.item() * 100.0

    best_conf = top5_probs[0].item() * 100.0
    top5_sum = torch.sum(top5_probs).item() * 100.0
    is_friendly_obj = any(kw in gen_top1_label for kw in FLOWER_FRIENDLY_IMAGENET)

    view_names = ["SmartCrop", "ZoomCrop", "Full"]
    print(
        f"[DEBUG] {view_names[best_view]} | Best:{best_conf:.1f}% | Top5:{top5_sum:.1f}% | "
        f"Entropy:{entropy:.2f} | ImageNet:{gen_top1_label} ({gen_top1_conf:.1f}%)"
    )

    if gen_top1_conf >= 75.0 and not is_friendly_obj and best_conf < 45.0:
        is_flower = False
    elif best_conf >= 24.0 and entropy < 3.90:
        is_flower = True
    elif top5_sum >= 42.0 and entropy < 3.95 and (is_friendly_obj or gen_top1_conf < 60.0):
        is_flower = True
    else:
        is_flower = False

    results = [
        (class_names[idx.item()], prob.item() * 100.0)
        for prob, idx in zip(top5_probs[:top_k], top5_indices[:top_k])
    ]
    return is_flower, results


@bot.message_handler(commands=["start"])
@bot.message_handler(func=lambda m: m.text == "🌸 Start")
def cmd_start(message):
    text = (
        "Assalawma aleykum! 🌸\n\n"
        "Men jiberilgen súwrettiń <b>gúl yamasa gúl emes ekenin</b> anıqlayman hám "
        "eger gúl bolsa, <b>Oxford Flowers 102</b> tiykarında onıń túrin tabaman.\n\n"
        "📸 <b>Iltimas, tekseriw ushın gúl súwretin jiberiń!</b>"
    )
    bot.send_message(
        message.chat.id,
        text,
        parse_mode="HTML",
        reply_markup=main_keyboard()
    )


@bot.message_handler(commands=["help"])
@bot.message_handler(func=lambda m: m.text == "ℹ️ Járdem")
def cmd_help(message):
    text = (
        "ℹ️ <b>Qollanıw tártibi:</b>\n"
        "1. Tómendegi <b>🌸 Start</b> túymesin basıń.\n"
        "2. Botqa qálegen súwretti (yamasa súwret faylın) jiberiń.\n"
        "3. Bot dáslep súwrettiń <b>gúl ekenin yamasa gúl emes ekenin</b> tekseredi, "
        "gúl bolsa onıń túrin hám isenim dárejesin kórsetedi."
    )
    bot.send_message(message.chat.id, text, parse_mode="HTML", reply_markup=main_keyboard())


@bot.message_handler(commands=["model"])
@bot.message_handler(func=lambda m: m.text == "🧠 Model haqqında")
def cmd_model(message):
    acc_str = f"{best_acc * 100:.2f}%" if isinstance(best_acc, (int, float)) else "N/A"
    epoch_str = f"{best_epoch}/{total_epochs}" if best_epoch is not None else "N/A"
    safe_device = html.escape(str(device))
    text = (
        "🧠 <b>Model kórsetkishleri:</b>\n"
        "• Dataset: <b>Oxford Flowers 102</b> (102 klass)\n"
        "• Arxitektura: <b>ConvNeXt-Tiny</b>\n"
        f"• Eń jaqsı Val Accuracy: <b>{acc_str}</b>\n"
        f"• Eń jaqsı Epoch: <b>{epoch_str}</b>\n"
        f"• Qurılma: <b>{safe_device}</b>"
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

        is_flower, preds = analyze_image(img_bytes, top_k=3)

        if not is_flower:
            text = (
                "❌ <b>Bul súwret GÚL EMES!</b>\n\n"
                "🔎 Súwrette basqa obyekt anıqlandı.\n"
                "📸 Iltimas, anıq <b>gúl súwretin</b> jiberiń!"
            )
            bot.edit_message_text(
                text,
                chat_id=message.chat.id,
                message_id=wait_msg.message_id,
                parse_mode="HTML"
            )
            return

        best_name, best_conf = preds[0]
        safe_best = html.escape(best_name)
        lines = [
            "✅ <b>Bul súwret GÚL!</b>",
            f"🌺 <b>Gúl túri:</b> <b>{safe_best}</b>",
            f"🎯 <b>Isenim dárejesi:</b> <code>{best_conf:.1f}%</code>  <code>{make_bar(best_conf)}</code>",
            "\n📊 <b>Eń jaqın 3 túr:</b>"
        ]
        medals = ["🥇", "🥈", "🥉"]
        for i, (name, conf) in enumerate(preds):
            safe_name = html.escape(name)
            lines.append(f"{medals[i]} <b>{safe_name}</b> — <code>{conf:.1f}%</code>\n<code>{make_bar(conf, 8)}</code>")

        lines.append("\n📸 Jáne basqa gúl súwretin jiberiwińiz múmkin!")

        bot.edit_message_text(
            "\n".join(lines),
            chat_id=message.chat.id,
            message_id=wait_msg.message_id,
            parse_mode="HTML"
        )
    except Exception as e:
        safe_err = html.escape(str(e))
        bot.edit_message_text(
            f"❌ Qátelik júz berdi:\n<code>{safe_err}</code>",
            chat_id=message.chat.id,
            message_id=wait_msg.message_id,
            parse_mode="HTML"
        )


@bot.message_handler(func=lambda m: True)
def handle_other_text(message):
    bot.send_message(
        message.chat.id,
        "📸 Iltimas, <b>gúl súwretin</b> jiberiń yamasa <b>🌸 Start</b> túymesin basıń!",
        parse_mode="HTML",
        reply_markup=main_keyboard()
    )


if __name__ == "__main__":
    print("Bot iske tústi...")
    bot.infinity_polling(skip_pending=True, timeout=20, long_polling_timeout=20)