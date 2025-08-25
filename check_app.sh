#!/bin/bash
echo "🎯 Статус LatentSync (исправленная версия):"
echo ""

# Проверка процесса
if pgrep -f "run_gradio_fixed.py" > /dev/null; then
    PID=$(pgrep -f "run_gradio_fixed.py")
    echo "✅ Приложение запущено (PID: $PID)"
else
    echo "❌ Приложение не запущено"
    exit 1
fi

# Проверка порта
if lsof -i :7860 > /dev/null 2>&1; then
    echo "✅ Порт 7860 открыт"
else
    echo "❌ Порт 7860 недоступен"
fi

# Проверка локального доступа
if curl -s http://127.0.0.1:7860 > /dev/null; then
    echo "✅ Локальный доступ работает"
    echo "🌐 Локальный адрес: http://78.24.181.88:7860"
else
    echo "❌ Локальный доступ недоступен"
fi

# Поиск публичной ссылки
if grep -q "public URL" gradio_final.log; then
    PUBLIC_URL=$(grep "public URL" gradio_final.log | cut -d' ' -f5)
    echo "✅ Публичная ссылка: $PUBLIC_URL"
else
    echo "⏳ Публичная ссылка создается..."
fi

echo ""
echo "🚀 Готово к обработке видео с lip sync!"
