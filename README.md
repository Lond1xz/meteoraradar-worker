# meteoraradar-worker · IR+VIS Super HD

Фоновый воркер для отдельного публичного репозитория `meteoraradar-worker`. Он получает MSG/SEVIRI L1.5 из коллекции `EO:EUM:DAT:MSG:HRSEVIRI`, формирует прозрачный PNG в EPSG:3857 и публикует кадры вместе с `irvis/manifest.json` в Supabase Storage через S3 API.

## Что делает воркер

- Авторизуется через `eumdac.AccessToken((EUMETSAT_USER, EUMETSAT_PASS))`.
- Ищет самый свежий продукт за последние 3 часа, скачивает запись `.nat` и читает её через Satpy `seviri_l1b_native`.
- Загружает `IR_108` (brightness temperature) и, когда регион освещён, `HRV` (reflectance).
- Обрезает сцену по 21–55° в.д. и 43–62° с.ш., затем перепроецирует её в EPSG:3857 с шагом около 1.5 км.
- Днём строит Sandwich: текстура HRV + собственная IR LUT; ночью оставляет только холодные IR-вершины облаков на прозрачном фоне.
- Загружает PNG в `irvis/frames/`, удаляет кадры старше 75 минут и обновляет манифест последнего часа.

## GitHub Secrets

В `Settings → Secrets and variables → Actions` репозитория должны быть заданы все семь секретов:

| Secret | Назначение |
|---|---|
| `EUMETSAT_USER` | Consumer key / имя доступа EUMETSAT Data Store |
| `EUMETSAT_PASS` | Consumer secret / пароль доступа EUMETSAT Data Store |
| `S3_ENDPOINT` | S3 endpoint Supabase, например `https://PROJECT_REF.storage.supabase.co/storage/v1/s3` |
| `S3_REGION` | Регион Supabase из раздела Storage → S3 Configuration |
| `S3_ACCESS_KEY` | Supabase S3 Access Key ID |
| `S3_SECRET_KEY` | Supabase S3 Secret Access Key |
| `S3_BUCKET` | Название заранее созданного bucket |

`S3_REGION` передаётся непосредственно в `boto3.client(..., region_name=S3_REGION)`. S3-ключи используются только в GitHub Actions и не попадают в браузер.

## Настройка Supabase

1. Создайте bucket с именем из `S3_BUCKET`.
2. Для загрузки браузером без авторизации bucket должен быть **Public**. Если bucket остаётся private, основной сайт не сможет читать `manifest.json` и PNG по публичным URL.
3. Разрешите браузерные GET-запросы к Storage с домена основного сайта (CORS, если политика проекта ограничивает origins).
4. Скопируйте публичный URL проекта и bucket. В основном сайте один раз указывается полный URL `irvis/manifest.json`.

Ожидаемая структура объектов:

```text
irvis/
  manifest.json
  frames/
    irvis_YYYYMMDDTHHMMZ.png
```

## Запуск

GitHub Actions запускает workflow каждые 15 минут и вручную через `workflow_dispatch`. Первый ручной запуск удобен для проверки секретов и разрешений EUMETSAT/Supabase.

## Ограничения, важные для эксплуатации

- Cron раз в 15 минут — это расписание проверки, а не гарантия нового спутникового продукта каждые 15 минут. Реальная частота зависит от доступного типа публикации и лицензии аккаунта EUMETSAT. Near-real-time доступ к live feed MSG требует соответствующей NRT-лицензии.
- Воркер отказывается публиковать продукт старше 75 минут, чтобы сайт не выдавал старый кадр за текущий.
- HRV сам по себе не является научным cloud mask. В `process.py` используется визуальная эвристика по отражательной способности, текстуре HRV и температуре IR; яркий снег/лёд или отдельные светлые поверхности иногда могут попасть в маску облачности. Для строгого выделения всех облаков/ясного неба нужен отдельный спутниковый продукт cloud mask, которого нет в семи переданных настройках.
- Цветовые точки в `config/irvis_palette.yaml` повторяют описанные в ТЗ диапазоны оттенков. Это независимая LUT, а не извлечённая закрытая таблица Meteologix; побитовое совпадение исходной палитры без эталонной легенды не заявляется.

## Файлы

- `process.py` — скачивание, калибровка, композиция, проекция, загрузка и retention.
- `config/irvis_palette.yaml` — единый список температурных stop-цветов.
- `.github/workflows/satellite.yml` — автоматизация каждые 15 минут.


## Режим GitHub (без Supabase)

Если домены `*.supabase.co` недоступны серверу сайта, воркер публикует кадры в ветку `frames` этого же репозитория:
`OUTPUT_DIR=out` включает режим «папка» (S3-секреты не нужны), workflow забирает прошлые кадры из ветки, дописывает новый и
force-пушит ветку одним коммитом (история не растёт). Структура ветки: `manifest.json` и `frames/irvis_YYYYMMDDTHHMMZ.png`.

Сайт читает их через свой прокси `/irvis/...`; на сервере сайта задаётся переменная
`IRVIS_UPSTREAM=https://raw.githubusercontent.com/<ПОЛЬЗОВАТЕЛЬ>/meteoraradar-worker/frames`.
Репозиторий должен быть публичным. raw.githubusercontent.com кеширует файлы до ~5 минут.
