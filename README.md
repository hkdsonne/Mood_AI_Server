# Mood Prediction Server

Сервер для предсказания настроения музыки на основе модели CatBoost.

## Установка

1. Клонируйте репозиторий.
2. Установите зависимости: `pip install -r requirements.txt`
3. Запустите сервер: `python mood_server.py`

## Использование

Отправьте POST-запрос с аудиофайлом на `/predict`:

curl -X POST -F "file=@путь_к_файлу.mp3" http://@ваш_ip/predict
