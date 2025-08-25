# 🎭 LatentSync - AI Lip Sync Project

Проект для синхронизации губ с помощью искусственного интеллекта, основанный на диффузионных моделях.

## 🚀 Быстрый старт

### Системные требования
- Ubuntu 22.04+ 
- NVIDIA GPU с 17+ GB VRAM
- CUDA 12.1+
- 32+ GB RAM
- Python 3.10

### Установка

1. **Клонирование репозитория**
```bash
git clone https://github.com/YOUR_USERNAME/LatentSync.git
cd LatentSync
```

2. **Настройка окружения**
```bash
# Установка Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b
source ~/miniconda3/bin/activate

# Создание окружения
conda env create -f environment.yml
conda activate latentsync
```

3. **Установка системных зависимостей**
```bash
sudo apt update
sudo apt install -y ffmpeg libx264-dev x264 nvidia-driver-550
```

4. **Настройка FFmpeg в conda окружении**
```bash
mv ~/miniconda3/envs/latentsync/bin/ffmpeg ~/miniconda3/envs/latentsync/bin/ffmpeg.backup
ln -s /usr/bin/ffmpeg ~/miniconda3/envs/latentsync/bin/ffmpeg
```

5. **Настройка CUDA библиотек**
```bash
export LD_LIBRARY_PATH=/root/miniconda3/envs/latentsync/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:/root/miniconda3/envs/latentsync/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib:/root/miniconda3/envs/latentsync/lib/python3.10/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH
```

### Загрузка моделей

Скачайте предобученные модели:
```bash
# Основная модель UNet (4.8GB)
wget -O checkpoints/latentsync_unet.pt [ССЫЛКА_НА_МОДЕЛЬ]

# Вспомогательные модели
cd checkpoints/auxiliary && wget [ССЫЛКА_НА_AUXILIARY_МОДЕЛИ]
```

## 🎯 Запуск

### Flask веб-приложение
```bash
python flask_app.py
```
Приложение будет доступно по адресу: `http://localhost:5000`

### Gradio интерфейс
```bash
python gradio_app.py
```

## ⚙️ Конфигурация

### Настройки производительности

**Высокое качество (требует 17+ GB VRAM):**
```python
CONFIG_PATH = Path("configs/unet/stage2_512.yaml")  # 512x512
```

**Оптимизированная версия (требует 6-8 GB VRAM):**
```python
CONFIG_PATH = Path("configs/unet/stage2_efficient.yaml")  # 256x256
```

### Файлы конфигурации
- `configs/unet/stage2_512.yaml` - Полное качество 512x512
- `configs/unet/stage2_efficient.yaml` - Оптимизированная версия 256x256
- `configs/audio.yaml` - Настройки аудио обработки

## 🔧 Оптимизация для слабых GPU

Для GPU с памятью менее 20GB:

1. Отредактируйте `flask_app.py`:
```python
CONFIG_PATH = Path("configs/unet/stage2_efficient.yaml")
```

2. В конфиге `configs/unet/stage2_efficient.yaml`:
```yaml
data:
  resolution: 256  # Уменьшить с 512
  num_frames: 8    # Уменьшить с 16
  batch_size: 1
```

## 📊 Производительность

| Конфигурация | VRAM | Время обработки | Качество |
|-------------|------|----------------|----------|
| stage2_512  | 17GB | ~6 минут       | Высокое  |
| stage2_256  | 6GB  | ~3 минуты      | Среднее  |

## 🐛 Решение проблем

### Ошибка CUDA
```bash
# Проверка CUDA
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
```

### Ошибка FFmpeg x264
```bash
# Проверка кодека
ffmpeg -encoders | grep x264
```

### Проблемы с памятью
- Уменьшите разрешение в конфиге
- Используйте `stage2_efficient.yaml`
- Закройте другие GPU процессы

## 📁 Структура проекта

```
LatentSync/
├── checkpoints/           # Модели (4.8GB+)
├── configs/              # Конфигурации
├── latentsync/           # Основной код
├── scripts/              # Скрипты для обучения
├── flask_app.py          # Flask веб-приложение  
├── gradio_app.py         # Gradio интерфейс
└── requirements.txt      # Python зависимости
```

## 🤝 Вклад в проект

1. Сделайте форк проекта
2. Создайте feature branch
3. Сделайте коммит изменений  
4. Создайте Pull Request

## 📄 Лицензия

[MIT License](LICENSE)

## 🙏 Благодарности

- Основано на архитектуре AnimateDiff
- Использует модели Stable Diffusion
- CUDA оптимизации от NVIDIA

---

**⚠️ Внимание:** Для работы требуются мощные GPU. Рекомендуется RTX 4090 или лучше.

## Large Files Download

Due to GitHub's file size limitations, the following large files need to be downloaded separately:

### Model Files
- `checkpoints/latentsync_unet.pt` - Main LatentSync UNet model
- `checkpoints/auxiliary/models/buffalo_l.zip` - Buffalo L face recognition model (275MB)
- `checkpoints/auxiliary/models/buffalo_l/1k3d68.onnx` - 3D face model
- `checkpoints/auxiliary/models/buffalo_l/w600k_r50.onnx` - Face recognition model

### Installation Files
- `miniconda.sh` - Miniconda installer (152MB)

**Note**: These files should be placed in their respective directories as shown in the project structure. The application will not function without these model files.

Download links and instructions will be provided separately or you can obtain them from the original LatentSync repository.

