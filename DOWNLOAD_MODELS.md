# 📥 Скачивание моделей для LatentSync

Модели не включены в репозиторий из-за большого размера. Скачайте их отдельно:

## 🎯 Основные модели

### 1. LatentSync UNet (4.8GB)
```bash
# Скачайте с оригинального репозитория или HuggingFace
wget -O checkpoints/latentsync_unet.pt [ССЫЛКА_НА_МОДЕЛЬ]
```

### 2. Whisper Tiny (73MB)  
```bash
wget -O checkpoints/whisper/tiny.pt [ССЫЛКА_НА_WHISPER]
```

### 3. Face Detection Models
```bash
cd checkpoints/auxiliary/models/buffalo_l/
wget [ССЫЛКА_НА_BUFFALO_L_МОДЕЛИ]
# Или распакуйте buffalo_l.zip если он есть
unzip buffalo_l.zip
```

## 🔄 Автоматическое скачивание

Запустите скрипт автоматической загрузки:
```bash
chmod +x download_models.sh
./download_models.sh
```

## ✅ Проверка

После скачивания у вас должны быть файлы:
```
checkpoints/
├── latentsync_unet.pt          # 4.8GB
├── whisper/
│   └── tiny.pt                 # 73MB  
└── auxiliary/
    └── models/
        └── buffalo_l/
            ├── 1k3d68.onnx
            ├── 2d106det.onnx  
            ├── det_10g.onnx
            ├── genderage.onnx
            └── w600k_r50.onnx
```

## 🌐 Источники моделей

- **LatentSync UNet**: [ByteDance LatentSync](https://github.com/bytedance/LatentSync)
- **Whisper**: [OpenAI Whisper](https://github.com/openai/whisper)
- **Buffalo L**: [InsightFace](https://github.com/deepinsight/insightface)
