#!/bin/bash
echo "Ждем публичную ссылку Gradio..."
tail -f app_final.log | while read line; do
    if echo "$line" | grep -q "public URL"; then
        echo "$line"
        break
    elif echo "$line" | grep -q "Running on local URL"; then
        echo "$line"
    fi
done
