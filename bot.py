import gc
import html
import io
import json
import os
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import gc
import html
import io
import json
import os
import re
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
from deep_translator import GoogleTranslator
from PIL import Image, ImageOps
from telebot import types
from torchvision import models, transforms

torch.set_num_threads(1)

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
MODEL_URL = os.getenv("MODEL_URL", "").strip()

if not BOT_TOKEN:
    raise RuntimeError("BOT_TOKEN kiritilmegen! Render Environment ishine BOT_TOKEN qosıń.")

# Aniqlash chegaralari
MODEL1_MIN_CONF = 70.0   # 102-klass modeli uchun minimal % (buketlarda ham ishlashi uchun)
MODEL2_MIN_CONF = 38.0   # 1001-klass modeli uchun minimal %
MODEL2_MIN_GAP = 8.0     # 1- va 2-variant orasidagi minimal farq %
NOT_FLOWER_LIMIT = 8.0   # 000_not_a_flower klassi chegarasi %

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1-Model (102 klass ConvNeXt-Tiny)
MODEL1_PATH = os.path.join(BASE_DIR, "flower_convnext_tiny.pth")
CLASSES1_PATH = os.path.join(BASE_DIR, "class_names.json")

# 2-Model (1001 klass global gullar MobileNetV3-Small)
MODEL2_PATH = os.path.join(BASE_DIR, "global_flower_model.pth")
CLASSES2_PATH = os.path.join(BASE_DIR, "global_class_names.json")

if not os.path.exists(MODEL1_PATH) and MODEL_URL:
    urllib.request.urlretrieve(MODEL_URL, MODEL1_PATH)

bot = telebot.TeleBot(BOT_TOKEN)

# 102 ta asosiy gul uchun aniq o'zbekcha lug'at
UZBEK_FLOWERS = {
    "pink primrose": "Pushti navro‘zgul",
    "hard-leaved pocket orchid": "Qattiq bargli orxideya",
    "canterbury bells": "Qo‘ng‘iroqgul",
    "sweet pea": "Xushbo‘y no‘xatgul",
    "english marigold": "Tirnoqgul (Kalendula)",
    "tiger lily": "Yo‘lbars liliya",
    "moon orchid": "Oy orxideyasi",
    "bird of paradise": "Jannat qushi guli (Strelitsiya)",
    "monkshood": "Parpi (Akonit)",
    "globe thistle": "Sharsimon tikanakgul",
    "snapdragon": "Arslonog‘iz",
    "colt's foot": "Oqqushbarg (Tussilago)",
    "king protea": "Qirollik proteyasi",
    "spear thistle": "Nayzabarg tikanakgul",
    "yellow iris": "Sariq gulsapsar",
    "globe-flower": "Sariq shar gul (Trollius)",
    "purple coneflower": "Binafsharang exinatseya",
    "peruvian lily": "Peru liliyasi (Alstromeriya)",
    "balloon flower": "Pufakgul (Platikodon)",
    "giant white arum lily": "Oq kalla guli",
    "fire lily": "Olovli liliya",
    "pincushion flower": "Yostiqchagul (Skabioza)",
    "fritillary": "Shaxmatgul (Ryabchik)",
    "red ginger": "Qizil zanjabil guli",
    "grape hyacinth": "Muskari (Uzum giasint)",
    "corn poppy": "Qizg‘aldoq (Lolaqizg‘aldoq)",
    "prince of wales feathers": "Tojixo‘roz (Amarant)",
    "stemless gentian": "Poyasiz gazako‘t",
    "artichoke": "Artishok guli",
    "sweet william": "Turk chinniguli",
    "carnation": "Chinnigul",
    "garden phlox": "Bog‘ floksi",
    "love in the mist": "Sedana guli (Nigella)",
    "mexican aster": "Meksika astrasi (Kosmeya)",
    "alpine sea holly": "Tog‘ ko‘ktikani",
    "ruby-lipped cattleya": "Yoqut labli kattleya (Orxideya)",
    "cape flower": "Kap guli",
    "great masterwort": "Katta astrantsiya",
    "siam tulip": "Siam lolasi (Kurkuma)",
    "lenten rose": "Qishki atirgul (Gelleborus)",
    "barbeton daisy": "Gerbera",
    "daffodil": "Nargis guli",
    "sword lily": "Gladiolus (Qilichgul)",
    "poinsettia": "Puansettiya (Rojdestvo yulduzi)",
    "bolero deep blue": "Ko‘k eustoma (Liziantus)",
    "wallflower": "Sariq xeyrantus",
    "marigold": "Maxmalgul (Barxatgul)",
    "buttercup": "Ayiqtovon (Sariq gul)",
    "oxeye daisy": "Moychechak (Romashka)",
    "common dandelion": "Qoqio‘t",
    "petunia": "Petuniya",
    "wild pansy": "Yovvoyi binafsha",
    "primula": "Navro‘zgul (Primula)",
    "sunflower": "Kungaboqar",
    "pelargonium": "Yorongul (Pelargoniya)",
    "bishop of llandaff": "Qizil georgin",
    "gaura": "Gaura guli",
    "geranium": "Geran (Yorongul)",
    "orange dahlia": "Zarg‘aldoq georgin",
    "pink-yellow dahlia": "Pushti-sariq georgin",
    "cautleya spicata": "Kautleya",
    "japanese anemone": "Yapon anemoni",
    "black-eyed susan": "Qorako‘z rudbekiya",
    "silverbush": "Kumushbuta",
    "californian poppy": "Kaliforniya qizg‘aldog‘i (Eshsholtsiya)",
    "osteospermum": "Afrika romashkasi (Osteospermum)",
    "spring crocus": "Boychechak (Krokus)",
    "bearded iris": "Gulsapsar (Iris)",
    "windflower": "Anemon (Shabada guli)",
    "tree poppy": "Daraxtsimon qizg‘aldoq",
    "gazania": "Gazaniya",
    "azalea": "Azaliya",
    "water lily": "Nilufar (Suv liliyasi)",
    "rose": "Atirgul",
    "thorn apple": "Bangidevona (Datura)",
    "morning glory": "Pechakgul (Ipomeya)",
    "passion flower": "Passiflora (Marakuya guli)",
    "lotus": "Nilufar (Lotos)",
    "toad lily": "Dog‘li liliya (Tritsirtis)",
    "anthurium": "Anturium (Erkaklar baxti)",
    "frangipani": "Plumeriya (Franjipani)",
    "clematis": "Klematis",
    "hibiscus": "Xitoy atirguli (Gibiskus)",
    "columbine": "Suvyig‘ar (Akvilegiya)",
    "desert-rose": "Sahro atirguli (Adenium)",
    "tree mallow": "Daraxtsimon gulxayri",
    "magnolia": "Magnoliya",
    "cyclamen": "Siklamen",
    "watercress": "Suv qalampiri guli",
    "canna lily": "Kanna guli",
    "hippeastrum": "Gippeastrum (Amarillis)",
    "bee balm": "Monarda",
    "ball moss": "Sharsimon mox",
    "foxglove": "Angishvonagul (Digitalis)",
    "bougainvillea": "Bugenvilliya",
    "camellia": "Kameliya",
    "mallow": "Gulxayri (Malva)",
    "mexican petunia": "Meksika petuniyasi",
    "bromelia": "Bromeliya",
    "blanket flower": "Gaylardiya",
    "trumpet creeper": "Kampsis (Karnaygul)",
    "blackberry lily": "Belamkanda",
    "tulip": "Lola",
    "orchid": "Orxideya",
    "red clover": "Qizil sebarga",
    "white clover": "Oq sebarga",
    "mophead hydrangea": "Gortenziya",
    "hydrangea": "Gortenziya",
    "lavender": "Lavanda",
    "peony": "Pion (Sallagul)",
    "lilac": "Siren (Nastarin)",
    "jasmine": "Yasmin",
    "chrysanthemum": "Xrizantema",
}

TRANSLATION_CACHE = {}


def format_bilingual_name(raw_name):
    # Lotincha qavs ichidagi nomni ajratish: masalan "red clover (Trifolium pratense)"
    latin_part = ""
    match = re.match(r"^(.*?)\s*\(([^)]+)\)$", raw_name.strip())
    if match:
        en_base = match.group(1).strip()
        latin_part = match.group(2).strip()
    else:
        en_base = raw_name.replace("_", " ").strip()

    key = en_base.lower()

    if key in UZBEK_FLOWERS:
        uz_name = UZBEK_FLOWERS[key]
    elif key in TRANSLATION_CACHE:
        uz_name = TRANSLATION_CACHE[key]
    else:
        try:
            translated = GoogleTranslator(source="en", target="uz").translate(en_base)
            uz_name = translated.capitalize() if translated else en_base.capitalize()
        except Exception:
            uz_name = en_base.capitalize()
        TRANSLATION_CACHE[key] = uz_name

    en_display = en_base.capitalize()
    if latin_part:
        return f"{uz_name} ({en_display} / <i>{latin_part}</i>)"
    return f"{uz_name} ({en_display})"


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

# 1-Modelni yuklash (ConvNeXt-Tiny)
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

# 2-Modelni yuklash (MobileNetV3-Small)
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
        top_probs, top_indices = torch.topk(probs, k=2)
        nf_pct = probs[not_flower_idx].item() * 100 if not_flower_idx >= 0 else 0.0

    top1_name = classes[top_indices[0].item()]
    top1_pct = top_probs[0].item() * 100
    top2_pct = top_probs[1].item() * 100
    return top1_name, top1_pct, top2_pct, nf_pct


@bot.message_handler(commands=["start", "help"])
def send_welcome(message):
    bot.send_message(
        message.chat.id,
        "Assalomu alaykum! Menga gul suratini yuboring — men uning nomini o‘zbek va ingliz tillarida aniqlab beraman.\n\n"
        "Surat yuborish uchun pastdagi 📎 (skrepka) belgisini bosib, galereyadan gul suratini tanlang.",
        reply_markup=get_main_keyboard(),
    )


def process_image_bytes(message, image_bytes):
    wait_msg = bot.reply_to(message, "Surat tekshirilmoqda...")
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image).convert("RGB")

        m1_name, m1_pct, _, _ = predict_with_model(model1, class_names_1, image)
        m2_name, m2_pct, m2_second_pct, nf_pct = predict_with_model(
            model2, class_names_2, image, NOT_FLOWER_IDX
        )

        # 1. Gul emas suratlarni rad etish
        if m2_name == "000_not_a_flower" or nf_pct >= NOT_FLOWER_LIMIT:
            reply_text = (
                "❌ <b>Bu surat gul emas!</b> (Not a flower)\n"
                "Iltimos, faqat bazada mavjud gulning aniq fotosuratini yuboring."
            )
        # 2. 1-modeldagi 102 guldan biri bo'lsa
        elif m1_pct >= MODEL1_MIN_CONF:
            bilingual_name = format_bilingual_name(m1_name)
            reply_text = (
                f"🌺 <b>Gul turi:</b> {bilingual_name}\n"
                f"🎯 <b>Ishonch darajasi:</b> {m1_pct:.2f}%"
            )
        # 3. 2-modeldagi 1000 guldan biri bo'lsa
        elif m2_pct >= MODEL2_MIN_CONF and (m2_pct - m2_second_pct) >= MODEL2_MIN_GAP:
            bilingual_name = format_bilingual_name(m2_name)
            reply_text = (
                f"🌺 <b>Gul turi:</b> {bilingual_name}\n"
                f"🎯 <b>Ishonch darajasi:</b> {m2_pct:.2f}%"
            )
        # 4. Ikkala datasetda ham yo'q gul (yoki gul emas) bo'lsa
        else:
            reply_text = (
                "❌ <b>Bu surat gul emas!</b> (Not a flower)\n"
                "Iltimos, faqat bazada mavjud gulning aniq fotosuratini yuboring."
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
            text=f"Xatolik yuz berdi: {html.escape(str(e))}",
            parse_mode="HTML",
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
            "Iltimos, faqat rasm faylini yuboring.",
            reply_markup=get_main_keyboard(),
        )


@bot.message_handler(content_types=["text"])
def handle_text(message):
    if message.text == "📸 Gúl súwretin jiberiw":
        bot.send_message(
            message.chat.id,
            "📎 Pastdagi skrepka (📎) belgisini bosib, galereyadan gul suratini tanlab yuboring!",
            reply_markup=get_main_keyboard(),
        )
    else:
        bot.send_message(
            message.chat.id,
            "Menga matn emas, gul suratini yuboring (pastdagi 📎 belgisi orqali).",
            reply_markup=get_main_keyboard(),
        )


if __name__ == "__main__":
    print("Eki model de júklendi hám bot iske tústi!")
    bot.infinity_polling(skip_pending=True, timeout=30, long_polling_timeout=30)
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
