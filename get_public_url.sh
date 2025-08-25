#!/bin/bash
echo "🔗 Поиск публичной ссылки Gradio..."
for i in {1..30}; do
    if grep -q "public URL" final_app.log; then
        URL=$(grep "public URL" final_app.log | tail -1 | grep -o 'https://[^[:space:]]*')
        echo "✅ Найдена публичная ссылка: $URL"
        echo "$URL" > public_url.txt
        break
    else
        echo "⏳ Попытка $i/30... ждем ссылку"
        sleep 10
    fi
done

if [ ! -f public_url.txt ]; then
    echo "❌ Публичная ссылка не найдена за 5 минут"
    echo "🌐 Используйте локальный доступ: http://78.24.181.88:7860"
fi
