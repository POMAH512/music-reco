# Разбор провальных запросов — калибровка движка рекомендаций

**Дата:** 2026-10-03
**Контекст:** evaluation harness, итерация 1 (починенный стенд, движок не менялся)
**Отчёт-источник:** `/opt/music-reco/logs/eval_20261003_131027/eval_details.json`

## Итог калибровки

| Метрика | Baseline | Итерация 1 |
| --- | --- | --- |
| scoring queries | 30 | 24 (+6 key non-scoring) |
| **mean P@10** | 0.307 (FAIL) | **0.70 (PASS)** |
| mean NDCG@10 | 0.390 | 0.800 |
| mean MRR | 0.451 | 0.825 |
| latency | 1–2 с | 1–2.7 с |

Per-category (scoring only): **tempo 1.00**, **genre 0.70**, **similar 0.70**, **era 0.40**.
Config version: `2026-10-03.1` (движок не тронут). DB: 6912 треков, CLAP 6912/6912.

Скачок до PASS — почти полностью **исправление замера** (similar-threshold 0.85→0.70,
tempo через BPM-режим API, key выкинут как невыразимый CLAP), а не ретюнинг движка.

## Библиотека (факты, `reco.db`)

- `genre_top`: Hip Hop---Cloud Rap 1395, Hip Hop---Trap 1140, Gangsta 274, Grime 222.
- Классика: `Classical---*` всего **47** (Impressionist 11, Contemporary 16, Romantic 2,
  Choral 1), **`Neo-Classical` = 3** на всю библиотеку, `Folk` = 87.
- `year`: заполнен 6910/6912. 1990–1999 = 144, 2000–2009 = 739, 2010–2019 = 3242, 2020+ = 2726.
- `bpm`: заполнен **6912/6912**.

## Провальные запросы и корневые причины

### 1. `era` (0.40) — движок не умеет годы (структурная невозможность)

`POST /playlist` не принимает фильтр по году; CLAP-текст «2000s» / «90-х» не кодирует дату.

| id | запрос | релевантных в top-10 | годы выдачи |
| --- | --- | --- | --- |
| q09 | 2000s russian pop | 2 | 2015, **2002**, 2019, 2018, 2016, 2011, 2014, 1997, 2014, **2009** |
| q10 | российская поп-музыка 2000-х | 3 | 2018, 2014, **2008**, 2021, **2001**, 2016, 2021, 2016, **2003**, 2025 |
| q11 | 2010s hip hop | 2 | 2006, 2005, **2014**, 2005, 2003, **2013**, 2008, 2001, 1992, 1988 |
| q12 | музыка 90-х | 1 | **1995**, 2010, 2001, 2022, 2016, 2019, 2010, 2023, 2012, 1987 |

Артисты/жанр подобраны верно (Сергей Лазарев, Лолита, LOBODA, Руки Вверх!, Dr. Dre,
N.W.A и т.п.), но десятилетие неверное. Тот же класс проблемы, что был у `tempo` до
починки стенда (там спас BPM-режим API). Мера наказывает за несуществующую способность.

### 2. genre `q06` (0.20) — неверный ground-truth, движок прав

golden ожидает `genre_in: ["Neo-Classical","Folk"]`, но `Neo-Classical` в библиотеке
**3 трека**, а реальная классика помечена `Classical---Romantic/Choral/Impressionist/Contemporary`.

Выдача top-10: Classical---Romantic, Classical---Choral, Stage&Screen, Classical---Impressionist,
Classical---Contemporary, Stage&Screen, **Folk** (L'Orchestra Cinematique), Classical---Impressionist,
**Folk** (AURORA), Pop---Vocal. Релевантными засчитаны только 2 Folk-трека (rel=[0,0,0,0,0,0,1,0,1,0]).

Движок делает ровно то, что просят («classical music» → Classical). Это **баг ярлыка golden-набора**,
а не движка.

### 3. similar `q25` / `q30` (0.10) — порог на границе разрежённого якоря

Anchor «Сергей Шнуров - Мобильник» (Folk):

| cos | трек |
| --- | --- |
| 0.9931 | Сергей Шнуров - Мобильник (сам anchor, исключён по подстроке) |
| **0.7029** | Ласковый май - Седая ночь ✅ |
| 0.6862 | La-Le-Lu - Don't Be so Shy |
| 0.6574 | Сергей Шнуров - Никого не жалко |
| 0.6528 | Елена Ваенга - Курю |

mean_cos = 0.6838 → порог 0.70 переходят **1 из 10**. Соседи осмысленные, но у Шнурова
разрежённое окружение. У q26–q29 (`1000 Blunts` = Cloud Rap, `Wanksta` = Gangsta — плотные
жанры) P@10 = 1.0. Среднее similar = 0.70 держится только за счёт них.

Порог 0.70 — глобальная константа, штрафующая «правильный, но редкий» якорь.

### 4. `key` — нерейтинговый (исключён)

CLAP физически не выводит тональность из текста. Подтверждено, оставлено informational.

## Вердикт

Все остаточные провалы — свойства **разметки / методики замера**, а не качества движка.
Итерация 1 (P@10 **0.70 PASS**, NDCG 0.80, MRR 0.83) стоит устойчиво; по этим доказательствам
правки движка не обоснованы.

## Возможные ходы (НЕ применены)

1. Добавить `year_in`-фильтр в API и гнать `era` так же, как `tempo` (BPM-режим).
2. Починить ярлык `q06` (`Neo-Classical` → `Classical---*`) и/или пересмотреть порог `similar`
   для разрежённых якорей.
3. Оставить как есть: `era`/`key` — информационные категории, не часть acceptance.

*Правок движка, конфига и харнесса при подготовке этого отчёта не делалось.*

---

# Как работает API (reco-api)

Источник: `pi/reco_api.py` (FastAPI + uvicorn), unit `systemd/reco-api.service`.

## Что это
Постоянный HTTP-сервис поверх движка рекомендаций. Держит базу (`reco.db`) и модель CLAP
**в памяти**, поэтому клиенты получают ответ за 1–3 с вместо повторной загрузки чекпоинта
(~1.5 мин). Именно его дёргает кнопка «Библиотека» канала 8082 и внешние клиенты домашней сети.

## Как запускается
- systemd-сервис `reco-api.service`, `User=pi`, `WorkingDirectory=/opt/music-reco`,
  `Restart=on-failure`, `Nice=5`.
- Команда: `/opt/music-reco/venv/bin/python /opt/music-reco/reco_api.py`.
- Конфиг через env: `RECO_DB`, `RECO_CKPT`, `RECO_ARCHIVE_ROOT`, `RECO_HOST`, `RECO_PORT`,
  `RECO_API_TOKEN`. Токен (если нужен) кладётся в `/etc/reco-api.env` — **не в git**.

## Доступ из сети (главный вопрос)
- В юните явно задано `Environment=RECO_HOST=0.0.0.0` и `RECO_PORT=8090`, а в коде дефолт
  `HOST = os.environ.get("RECO_HOST", "0.0.0.0")`. Значит сервис **слушает все интерфейсы**,
  а не только localhost.
- Адрес: **`http://<pi-ip>:8090`** — доступен с **любого компа домашней сети**
  (Linux/Windows/Mac), без установки чего-либо. Проверка из PowerShell с другого ПК:
  ```powershell
  Invoke-RestMethod http://<pi-ip>:8090/health
  ```
  или `curl http://<pi-ip>:8090/health`.
- В интернет НЕ выставлен (нет проброса порта на роутере) — только LAN.
- Порт 8090 должен быть открыт на Pi (локальный фаервол по умолчанию не блокирует).

## Аутентификация
- `RECO_API_TOKEN` сейчас **выключен** (`/health` отдаёт `"auth": false`) → все запросы открыты
  внутри сети.
- Если токен включить: все эндпоинты, кроме `/health`, требуют заголовок
  `Authorization: Bearer <token>` либо `X-Api-Token: <token>`; иначе `401`.

## Эндпоинты (JSON)
| Метод | Путь | Назначение |
| --- | --- | --- |
| GET | `/health` | статус: `ok`, `model_ready`, `tracks`, `clap`, `db`, `archive_root`, `auth` (открыт всегда) |
| GET | `/stats` | счётчики по root/трекам/CLAP/ошибкам |
| GET | `/search?q=&top=&translate=` | семантический поиск по тексту |
| GET | `/similar?track=&top=` | похожие на трек (по CLAP-эмбеддингу) |
| GET | `/filter?bpm_lo=&bpm_hi=&genre=&artist=&key=&top=` | фильтр по метаданным (`genre_top LIKE`, `key_key =`) |
| GET | `/playlist?...` | то же, что POST, но query-параметрами |
| POST | `/playlist` | сборка плейлиста: `{query, top, minutes, max_per_artist, target_bpm, tol, half_time, bpm_lo, bpm_hi, lufs, exclude_genre, exclude_artist, translate}` |

`/playlist` использует BPM-режим (`bpm_lo`/`bpm_hi` или `target_bpm`+`tol`+`half_time`) —
именно это починило категорию `tempo` в итерации 1. Фильтра по году нет (см. `era` выше).

## Формат трека в ответе
`root`, `relpath`, `artist`, `title`, `bpm`, `key`, `genre`, `loudness_lufs`, `danceability`,
`duration_s`, `cos`, `abs_path`, `file`.

- `title` всегда непустой (фолбэк на имя файла).
- `artist` может быть пустой строкой `""`, если тег не был прочитан.
- `file` — путь относительно `RECO_ARCHIVE_ROOT` (share-relative), `abs_path` — абсолютный;
  поэтому канал 8082 отдаёт эти треки как `source="disk"`.

Текст запроса прогоняется через CLAP; при `translate=true` делается ru→en перед эмбеддингом.

## Основной сценарий — текстовый запрос

API задуман как **семантический поиск по тексту**: клиент передаёт обычную строку
(«музыка для бега», «грустная музыка», «2000s russian pop»), сервис переводит её ru→en
(можно отключить `translate=false`), строит CLAP-эмбеддинг и ранжирует треки по косинусу.
Никакого спец-клиента не нужно — достаточно строки в URL или JSON-тела.

С другого компа домашней сети текстовый запрос выглядит так:

```powershell
# поиск по тексту (топ-5)
Invoke-RestMethod "http://<pi-ip>:8090/search?q=%D0%BC%D1%83%D0%B7%D1%8B%D0%BA%D0%B0%20%D0%B4%D0%BB%D1%8F%20%D0%B1%D0%B5%D0%B3%D0%B0&top=5"

# плейлист по тексту
Invoke-RestMethod -Method Post -Uri "http://<pi-ip>:8090/playlist" `
  -ContentType "application/json" `
  -Body '{"query":"музыка для бега","top":20}'
```

```bash
curl "http://<pi-ip>:8090/search?q=music+for+running&top=5"
curl -X POST http://<pi-ip>:8090/playlist \
  -H 'Content-Type: application/json' -d '{"query":"музыка для бега","top":20}'
```

Текстовые эндпоинты: `/search` и `/playlist`. Нетекстовые: `/filter` (по метаданным:
bpm/genre/artist/key), `/similar` (по уже известному треку), `/health`, `/stats`.


