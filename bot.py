import html
import io
import json
import logging
import os
from collections import deque
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
from transformers import CLIPProcessor, CLIPModel
import telebot
from telebot import types

# Tarmoq uzilib-ulanganda konsolga qizil xato chiqarmaslik uchun
telebot.logger.setLevel(logging.CRITICAL)

BOT_TOKEN = os.getenv("BOT_TOKEN", "9020513245:AAGfSj11PI9eq4Kgx4y28CrfXZQrX7JUSgU")
MODEL_PATH = "flower_convnext_tiny.pth"
CLASSES_PATH = "class_names.json"

bot = telebot.TeleBot(BOT_TOKEN)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Oxford Flowers 102 klass nomlarini yuklash
with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    oxford_classes = json.load(f)

# 2. Siz o'qitgan ConvNeXt-Tiny (99.27%) modelini yuklash
checkpoint = torch.load(MODEL_PATH, map_location=device)
num_oxford = checkpoint.get("num_classes", len(oxford_classes))

flower_model = models.convnext_tiny(weights=None)
in_features = flower_model.classifier[-1].in_features
flower_model.classifier[-1] = nn.Sequential(
    nn.Dropout(p=0.3),
    nn.Linear(in_features, num_oxford)
)
flower_model.load_state_dict(checkpoint["model_state_dict"])
flower_model.to(device)
flower_model.eval()

# 3. Universal OpenAI CLIP modelini yuklash
print("AI modelleri tayarlanıp atır...")
CLIP_ID = "openai/clip-vit-base-patch32"
clip_processor = CLIPProcessor.from_pretrained(CLIP_ID)
clip_model = CLIPModel.from_pretrained(CLIP_ID).to(device)
clip_model.eval()

# Oxford 102 ishindegi tiykarǵı gúller ushın anıq vizual sıpatlamalar
OXFORD_VISUAL_HINTS = {
    "rose": "classic garden rose with spiral petals",
    "carnation": "small carnation flower with fringed petals",
    "camellia": "camellia flower with glossy green leaves",
    "hibiscus": "tropical five-petal hibiscus flower",
    "sunflower": "yellow sunflower with dark brown center",
    "lotus": "aquatic lotus flower",
    "water lily": "floating pond water lily",
    "orchid": "exotic phalaenopsis orchid flower",
    "daffodil": "yellow trumpet daffodil spring flower",
    "daisy": "white daisy flower with yellow center",
    "dandelion": "yellow dandelion wildflower",
    "poppy": "delicate poppy flower with papery petals",
    "geranium": "garden geranium flower cluster",
    "petunia": "trumpet-shaped garden petunia",
    "marigold": "bright orange or yellow marigold flower",
}

# Oxford 102 bazasında joq dúnyadaǵı hám brauzerdegi eń belgili gúller dizimi
EXTRA_WORLD_FLOWERS = [
    ("peony", "pink or red peonies", "lush round peony flower with many layered ruffled petals", "Peony — Piyon (Sallagul)"),
    ("tulip", "tulips", "smooth cup-shaped spring tulip flower", "Tulip — Lala (Lola)"),
    ("lilac", "lilacs", "fragrant purple or white lilac flower cluster", "Lilac — Siren (Nastarin)"),
    ("hydrangea", "hydrangeas", "large round cluster of hydrangea blossoms", "Hydrangea — Gortenziya"),
    ("chrysanthemum", "chrysanthemums", "autumn multi-petaled chrysanthemum flower", "Chrysanthemum — Xrizantema"),
    ("lily of the valley", "lilies of the valley", "tiny white bell-shaped lily of the valley", "Lily of the Valley — Marvaridgúl"),
    ("jasmine", "jasmine flowers", "small white fragrant star-shaped jasmine", "Jasmine — Jasmin (Yasmin)"),
    ("lavender", "lavender", "purple aromatic lavender flower spikes", "Lavender — Lavanda"),
    ("cherry blossom", "cherry blossoms", "pink spring cherry blossom sakura tree flowers", "Cherry Blossom — Sakura"),
    ("violet", "violets", "small purple five-petaled violet flower", "Violet — Binafsha"),
    ("snowdrop", "snowdrops", "drooping white spring snowdrop flower", "Snowdrop — Boychechak"),
    ("eustoma", "eustoma lisianthus", "rose-like smooth layered eustoma flower", "Eustoma — Eustoma"),
    ("alstroemeria", "alstroemeria", "streaked Peruvian lily alstroemeria flower", "Alstroemeria — Alstromeriya"),
    ("gypsophila", "baby's breath", "tiny airy white gypsophila flowers", "Gypsophila — Gipsofila"),
    ("freesia", "freesias", "fragrant funnel-shaped freesia flowers", "Freesia — Freziya"),
    ("ranunculus", "ranunculus", "tightly packed paper-thin ranunculus petals", "Ranunculus — Ranunkulyus"),
    ("gladiolus", "gladiolus", "tall sword lily gladiolus flower spike", "Gladiolus — Gladiolus"),
    ("aster", "asters", "star-shaped autumn aster flower", "Aster — Astra"),
    ("begonia", "begonias", "waxy ornamental garden begonia flower", "Begonia — Begoniya"),
    ("zinnia", "zinnias", "bright layered garden zinnia flower", "Zinnia — Sinniya"),
    ("mimosa", "mimosa flowers", "fluffy yellow ball mimosa acacia flowers", "Mimosa — Mimoza"),
    ("wisteria", "wisteria", "cascading drooping purple wisteria clusters", "Wisteria — Glitsiniya"),
    ("edelweiss", "edelweiss", "fuzzy white alpine star edelweiss flower", "Edelweiss — Edelveys"),
    ("gardenia", "gardenias", "creamy white waxy fragrant gardenia flower", "Gardenia — Gardeniya"),
    ("oleander", "oleanders", "shrub oleander flower with green leaves", "Oleander — Oleandr"),
    ("bougainvillea", "bougainvillea", "bright papery magenta bougainvillea vine", "Bougainvillea — Bugenvilliya"),
    ("plumeria", "plumeria", "tropical five-petal pinwheel plumeria flower", "Plumeria — Plumeriya"),
    ("jacaranda", "jacaranda", "tubular violet-blue jacaranda tree blossoms", "Jacaranda — Jakaranda"),
    ("bluebell", "bluebells", "nodding blue bell-shaped bluebell flower", "Bluebell — Qońırawgúl"),
    ("chamomile", "chamomile", "small white daisy-like chamomile herb flower", "Chamomile — Moychechak (Romashka)"),
    ("cornflower", "cornflowers", "blue fringed cornflower wildflower", "Cornflower — Kókgúl (Vasilyok)"),
    ("peace lily", "peace lilies", "white spathe indoor peace lily houseplant", "Peace Lily — Tınıshlıq liliyası"),
    ("anthurium", "anthuriums", "glossy heart-shaped red anthurium flower", "Anthurium — Anturium"),
    ("poinsettia", "poinsettias", "Christmas red star leaf poinsettia plant", "Poinsettia — Puansettiya"),
    ("kalanchoe", "kalanchoe", "succulent cluster of tiny kalanchoe flowers", "Kalanchoe — Kalanxoe"),
    ("delphinium", "delphiniums", "tall blue or purple delphinium flower spike", "Delphinium — Delfinium"),
    ("lupine", "lupines", "tall colorful lupine flower spire", "Lupine — Lyupin"),
    ("cosmos", "cosmos flowers", "delicate bowl-shaped cosmos garden flower", "Cosmos — Kosmeya"),
    ("amaranthus", "amaranthus", "hanging red tassel rope amaranthus flower", "Amaranthus — Amarant"),
    ("celosia", "cockscomb celosia", "velvety brain-shaped cockscomb celosia", "Celosia — Seloziya"),
    ("gerbera", "gerberas", "large bright colorful gerbera daisy flower", "Gerbera — Gerbera"),
    ("hyacinth", "hyacinths", "dense fragrant hyacinth spring flower spike", "Hyacinth — Giatsint"),
    ("crocus", "crocuses", "small purple or yellow early spring crocus", "Crocus — Krokus (Zafaran)"),
    ("magnolia", "magnolias", "large white or pink magnolia tree flower", "Magnolia — Magnoliya"),
    ("calendula", "calendula", "bright orange pot marigold calendula flower", "Calendula — Kalendula (Tirnoqgul)"),
]

# Barlıq gúllerdi birlestiriw (Oxford 102 + Qosımsha dúnya gúlleri)
all_flower_labels = list(oxford_classes)
prompts_single = []
prompts_bouquet = []
prompts_desc = []
existing_en = set()

for label in oxford_classes:
    en_part = label.split("—")[0].split("-")[0].strip().lower()
    existing_en.add(en_part)
    desc = OXFORD_VISUAL_HINTS.get(en_part, f"{en_part} flower")
    prompts_single.append(f"a photo of a {en_part} flower")
    prompts_bouquet.append(f"a bouquet of {en_part} flowers")
    prompts_desc.append(f"a close-up photo of {desc}")

oxford_to_global = list(range(len(oxford_classes)))

for singular, plural, visual_desc, display_name in EXTRA_WORLD_FLOWERS:
    if singular.lower() not in existing_en:
        all_flower_labels.append(display_name)
        prompts_single.append(f"a photo of a {singular} flower")
        prompts_bouquet.append(f"a bouquet of {plural}")
        prompts_desc.append(f"a close-up photo of {visual_desc}")

NUM_FLOWERS = len(all_flower_labels)

# 1-basqısh: Gúl / gúldáste yamasa gúl emes ekenin ajıratıwshı tekseriw
SCENE_FLOWER_PROMPTS = [
    "a photo of a flower",
    "a photo of a bouquet of flowers",
    "a photo of blooming flowers held in hands",
    "a close-up photo of flower petals and blossoms",
    "a photo of garden flowers or flowering plant"
]
SCENE_NON_FLOWER_PROMPTS = [
    "a photo of a car, automobile, truck, or motorcycle",
    "a photo of a smartphone, computer screen, or text screenshot",
    "a portrait of a person without any flowers",
    "a photo of an animal, cat, dog, or bird",
    "a photo of food, dish, or meal",
    "a photo of a building, street, or room without flowers"
]
ALL_SCENE_PROMPTS = SCENE_FLOWER_PROMPTS + SCENE_NON_FLOWER_PROMPTS
NUM_SCENE_FLOWER = len(SCENE_FLOWER_PROMPTS)
NUM_SCENE = len(ALL_SCENE_PROMPTS)

# Barlıq text tokenlerdi bir márte tayarlap qoyıw
ALL_TEXTS = ALL_SCENE_PROMPTS + prompts_single + prompts_bouquet + prompts_desc
text_inputs = clip_processor(text=ALL_TEXTS, return_tensors="pt", padding=True, truncation=True).to(device)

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


def auto_crop_flower(img: Image.Image):
    """
    Súwrettegi adam, kiyim (jeń) hám artıqsha fondı alıp taslap,
    tek gúl / gúldáste bólimin avtomat kesip aladı.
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
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    auto_crop, zoom_crop = auto_crop_flower(img)
    views = [auto_crop, zoom_crop, img]

    img_inputs = clip_processor(images=views, return_tensors="pt").to(device)

    with torch.inference_mode():
        # 1. Universal CLIP forward (transformers 5.x ushın tolıq sáykes)
        clip_out = clip_model(
            input_ids=text_inputs["input_ids"],
            attention_mask=text_inputs["attention_mask"],
            pixel_values=img_inputs["pixel_values"]
        )
        logits_per_image = clip_out.logits_per_image  # (3, len(ALL_TEXTS))

        # 2. ConvNeXt-Tiny (Oxford 102) nátiyjesi
        cx_batch = torch.stack([infer_transform(v) for v in views]).to(device)
        cx_logits = flower_model(cx_batch)
        cx_probs_all = torch.softmax(cx_logits, dim=1)
        cx_max_confs, _ = torch.max(cx_probs_all, dim=1)
        best_cx_view = int(torch.argmax(cx_max_confs).item())
        cx_probs = cx_probs_all[best_cx_view]
        cx_top_conf = cx_max_confs[best_cx_view].item()

    # 1-basqısh: Gúl yamasa begona zat ekenin tekseriw
    scene_logits = logits_per_image[:, :NUM_SCENE]
    scene_probs = torch.softmax(scene_logits, dim=-1)
    flower_scene_scores = scene_probs[:, :NUM_SCENE_FLOWER].sum(dim=-1)

    best_flower_score = torch.max(flower_scene_scores).item()
    full_flower_score = flower_scene_scores[2].item()

    if best_flower_score < 0.50 and full_flower_score < 0.45:
        return False, [], auto_crop

    # 2-basqısh: Gúl túrin anıqlaw
    s1 = NUM_SCENE
    s2 = s1 + NUM_FLOWERS
    s3 = s2 + NUM_FLOWERS
    s4 = s3 + NUM_FLOWERS

    sp_1 = 0.45 * logits_per_image[0, s1:s2] + 0.55 * logits_per_image[1, s1:s2]
    sp_2 = 0.45 * logits_per_image[0, s2:s3] + 0.55 * logits_per_image[1, s2:s3]
    sp_3 = 0.45 * logits_per_image[0, s3:s4] + 0.55 * logits_per_image[1, s3:s4]

    combined_sp_logits = (sp_1 + sp_2 + sp_3) / 3.0
    clip_flower_probs = torch.softmax(combined_sp_logits, dim=-1)
    clip_top1_prob, clip_top1_idx = torch.max(clip_flower_probs, dim=0)

    cx_mapped = torch.zeros(NUM_FLOWERS, device=device)
    for ox_i, gl_i in enumerate(oxford_to_global):
        cx_mapped[gl_i] = cx_probs[ox_i]

    # Bazada joq dúnya gúlleri (Piyon, Lala, Siren, Gortenziya hám t.b.) ushın CLIP ústinlik aladı
    if clip_top1_idx.item() >= num_oxford and clip_top1_prob.item() >= 0.12:
        final_probs = 0.92 * clip_flower_probs + 0.08 * cx_mapped
    elif cx_top_conf >= 0.72:
        final_probs = 0.65 * cx_mapped + 0.35 * clip_flower_probs
    else:
        final_probs = 0.40 * cx_mapped + 0.60 * clip_flower_probs

    final_probs = final_probs / (final_probs.sum() + 1e-12)
    top_probs, top_indices = torch.topk(final_probs, top_k)

    results = [
        (all_flower_labels[idx.item()], prob.item() * 100.0)
        for prob, idx in zip(top_probs, top_indices)
    ]
    return True, results, auto_crop


@bot.message_handler(commands=["start"])
@bot.message_handler(func=lambda m: m.text == "📸 Gúl súwretin jiberiw")
def cmd_start(message):
    text = (
        "Assalawma aleykum! 🌸\n\n"
        "Men jiberilgen súwretten <b>gúl bólimin avtomat kesip alıp</b>, onıń "
        "<b>gúl yamasa gúl emes ekenin</b> hám qaysı gúl túrine kiretuǵının anıqlayman.\n\n"
        "📸 <b>Iltimas, tekseriw ushın gúl súwretin jiberiń!</b>"
    )
    bot.send_message(
        message.chat.id,
        text,
        parse_mode="HTML",
        reply_markup=main_keyboard()
    )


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
            "✅ <b>Bul súwret GÚL!</b> <i>(Avtomat kesip alındı)</i>",
            f"🌺 <b>Gúl túri:</b> <b>{safe_best}</b>",
            f"🎯 <b>Isenim dárejesi:</b> <code>{best_conf:.1f}%</code>  <code>{make_bar(best_conf)}</code>",
            "\n📊 <b>Eń jaqın 3 túr:</b>"
        ]
        medals = ["🥇", "🥈", "🥉"]
        for i, (name, conf) in enumerate(preds):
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
            reply_to_message_id=message.message_id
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
        "📸 Iltimas, <b>gúl súwretin</b> jiberiń yamasa tómendegi <b>📸 Gúl súwretin jiberiw</b> túymesin basıń!",
        parse_mode="HTML",
        reply_markup=main_keyboard()
    )


if __name__ == "__main__":
    print("✅ Bot tayar! Súwret jiberiwińiz múmkin...")
    bot.infinity_polling(skip_pending=True, timeout=20, long_polling_timeout=20)
