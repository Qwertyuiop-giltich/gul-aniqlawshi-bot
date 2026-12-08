# 🌸 Gúl Anıqlawshı AI — Telegram Bot

**Oxford Flowers 102** dataseti asosida **ConvNeXt-Tiny** arxitekturasi yordamida oʻqitilgan (99.27% aniqlik) gullarni aniqlovchi Telegram bot.

## Asosiy imkoniyatlari
- Rasmning **gul yoki gul emasligini** avtomatik ajratish (ImageNet + Entropiya filtri)
- **SmartCrop & ZoomCrop** orqali guldasta va murakkab rakursdagi gullarni fokusga olish
- 102 xil gul turini aniqlash va Top-3 ehtimollik natijasini koʻrsatish
- Qoraqalpoq tilidagi qulay interfeys

## Ishga tushirish
1. Kutubxonalarni oʻrnating:
   `pip install -r requirements.txt`
2. `bot.py` faylidagi `YOUR_BOT_TOKEN` oʻrniga BotFather tokenini kiriting.
3. Botni ishga tushiring:
   `python bot.py`

![Training Results](training_results.png)