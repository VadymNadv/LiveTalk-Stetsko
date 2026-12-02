#!/bin/bash
# ═══════════════════════════════════════════════════
# 🏛️ Жива Історія — Швидкий старт
# ═══════════════════════════════════════════════════

set -e

echo ""
echo "🏛️  Жива Istorія — Встановлення"
echo "═══════════════════════════════"

# Перевірка Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 не знайдено. Встанови Python 3.10+"
    exit 1
fi

# Перевірка Node
if ! command -v node &> /dev/null; then
    echo "❌ Node.js не знайдено. Встанови Node.js 18+"
    exit 1
fi

# Перевірка GPU
python3 -c "import torch; print('✅ GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '⚠️  GPU недоступний — буде повільніше')" 2>/dev/null || echo "⚠️  PyTorch ще не встановлено"

echo ""
echo "📦 Встановлюю Python залежності..."
cd backend
pip install -r requirements.txt -q

echo ""
echo "🔧 Налаштовую .env..."
if [ ! -f .env ]; then
    cp .env.example .env
    echo "⚠️  Відкрий backend/.env і встав свій ANTHROPIC_API_KEY!"
    echo "   Отримай ключ на: https://console.anthropic.com"
fi

echo ""
echo "📦 Встановлюю Node.js залежності..."
cd ../frontend
npm install -q

echo ""
echo "🔧 Клонуємо SadTalker (для lip sync)..."
cd ..
if [ ! -d "sadtalker" ]; then
    git clone https://github.com/OpenTalker/SadTalker.git sadtalker --quiet
    cd sadtalker
    pip install -r requirements.txt -q
    echo "📥 Завантажуємо ваги SadTalker..."
    bash scripts/download_models.sh
    cd ..
    echo "✅ SadTalker встановлено"
else
    echo "✅ SadTalker вже є"
fi

echo ""
echo "═══════════════════════════════"
echo "✅ Встановлення завершено!"
echo ""
echo "Для запуску відкрий 2 термінали:"
echo ""
echo "  Terminal 1 (backend):"
echo "    cd backend && python main.py"
echo ""
echo "  Terminal 2 (frontend):"
echo "    cd frontend && npm run dev"
echo ""
echo "  Потім відкрий: http://localhost:3000"
echo ""
echo "💡 Перед запуском:"
echo "  1. Встав API ключ в backend/.env"
echo "  2. Завантаж фото Шевченка через інтерфейс"
echo "  3. (Опціонально) Завантаж зразок голосу (.wav, 30-60 сек)"
echo ""
