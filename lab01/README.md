# ЛР 1. Консольный ассистент исследователя TON

Ассистент работает с фиксированной синтетической выборкой `ton_demo`. Он показывает сводку или проверяет наличие покрытия и считает записи во временном интервале. Интервалы заданы в UTC, начало включается, конец исключается. За пределами покрытия инструмент возвращает явный статус. Внутри покрытия может быть ноль записей.

## Запуск

Нужен Python 3.11+ и OpenAI-совместимый сервер. Python-зависимостей нет. Команды выполняются из корня репозитория.

Запустите llama.cpp с каждой моделью по очереди. В примере Qwen слушает порт 8080, Llama — 8081. Локальные файлы находятся в игнорируемой папке .runtime. В свежем клоне скачайте сборку llama.cpp и GGUF по ссылкам ниже и положите их в те же каталоги.

```powershell
.\.runtime\llama.cpp\llama-server.exe -m ".\.runtime\models\qwen2.5-3b-instruct-q4_k_m.gguf" --alias qwen2.5-3b --port 8080 --host 127.0.0.1 -ngl 99
.\.runtime\llama.cpp\llama-server.exe -m ".\.runtime\models\Llama-3.2-3B-Instruct-Q4_K_M.gguf" --alias llama-3.2-3b --port 8081 --host 127.0.0.1 -ngl 99
```

Для CPU задайте `-ngl 0`. Для обычного чата с историей добавьте `--chat-only`.

```powershell
python -X utf8 lab01/agent.py --model qwen2.5-3b
python -X utf8 lab01/agent.py --base-url http://127.0.0.1:8081/v1 --model llama-3.2-3b
```

В консоли `/reset` очищает историю, `/exit` завершает чат. Примеры запросов:

- Какие поля есть в выборке ton_demo?
- Проверь период с 2026-12-01T00:00:00Z до 2026-12-01T00:15:00Z.
- Проверь период с 2026-12-01T03:00:00Z до 2026-12-01T04:00:00Z.

Первый интервал содержит две записи. Второй тоже входит в покрытие, но пуст.

## OpenRouter

Укажите свой ключ в переменной окружения `OPENROUTER_API_KEY` и ID доступной модели. Клиент использует официальный адрес OpenRouter. Ключ в логи не записывается.

```powershell
python -X utf8 lab01/agent.py --provider openrouter --model 'provider/model-id'
```

Для короткой проверки OpenRouter запустите `lab01/smoke_openrouter.ps1`. По умолчанию он отправляет один запрос. Для всех семи сценариев добавьте `-Full`. Он использует существующую переменную окружения. Флаг `-PromptForKey` включает скрытый ввод, если переменная отсутствует. По умолчанию используется бесплатная модель `liquid/lfm-3-1.7b:free`. Результат записывается в отдельный файл в `lab01/logs/`.

```powershell
.\lab01\smoke_openrouter.ps1 -PromptForKey
```

Если Python установлен вне `PATH`, передайте путь к `python.exe` через `-Python`.

Для OpenRouter стартовый лимит составляет 768 токенов. При пустом ответе клиент один раз повторяет запрос без стриминга с лимитом 2048. Если текст всё равно отсутствует, журнал содержит затронутый вопрос и причину завершения, когда сервер её указал. Остальные сценарии продолжаются, а итоговый код возврата сигнализирует о неполном прогоне. [Потоковый API OpenRouter](https://openrouter.ai/docs/api_reference/streaming) · [Лимит токенов](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens)

Полный прогон выдерживает минимум четыре секунды между отправками. Пауза действует и между запросом к модели и передачей результата инструмента. Чтобы увеличить её, запустите скрипт с `-Full -DelaySeconds 8`.

При HTTP 429 до начала генерации полный прогон может повторить запрос один раз. Для этого сервер должен указать `Retry-After` с ожиданием до 60 секунд. Если время не указано, пауза дольше или повтор тоже завершился ошибкой, прогон записывает ошибку и останавливается. Короткая проверка отправляет один запрос. [Лимиты OpenRouter](https://openrouter.ai/docs/api_reference/limits)

### Фактическая проверка

[Стартовый живой запрос](logs/openrouter-live-greeting.log) прошёл на модели `liquid/lfm-3-1.7b:free`. На «Привет!» она ответила приветствием без инструмента. Локальные Qwen и Llama с тем же уточнённым промптом вызвали `get_sample_info`. Это сравнение одного общего сценария. Облачный прогон всех семи сценариев не завершился: в первом запуске на следующем сценарии пришёл пустой ответ, повторный запуск получил HTTP 429 до первого ответа.

## Сравнение промптов

`baseline` перечисляет функции и формат команды. `improved` добавляет примеры, правила выбора функции и инструкции для неполного интервала. Модель пишет строку `TOOL` с JSON в обычном тексте. Python разбирает команду, проверяет имя и набор параметров, выполняет функцию и возвращает наблюдение модели для ответа.

```powershell
New-Item -ItemType Directory -Force lab01/logs
python -X utf8 lab01/agent.py --model qwen2.5-3b --prompt baseline --evaluate lab01/logs/qwen-baseline.log
python -X utf8 lab01/agent.py --model qwen2.5-3b --prompt improved --evaluate lab01/logs/qwen-improved.log
python -X utf8 lab01/agent.py --base-url http://127.0.0.1:8081/v1 --model llama-3.2-3b --prompt baseline --evaluate lab01/logs/llama-baseline.log
python -X utf8 lab01/agent.py --base-url http://127.0.0.1:8081/v1 --model llama-3.2-3b --prompt improved --evaluate lab01/logs/llama-improved.log
```

Каждый прогон начинает все семь сценариев с пустой историей. Автоматическая оценка сверяет вызванную функцию, статус и число записей. Текст ответа остаётся в логе для ручной оценки. Чтобы повторить прогон, задайте новое имя файла.

## Результаты локальных прогонов

Проверено на Windows, Python 3.11.9 и llama.cpp b13368 с Vulkan. Обе модели запущены в GGUF Q4_K_M на NVIDIA GeForce RTX 5070 Ti Laptop GPU.

| Модель | Базовый промпт | Уточнённый промпт |
| --- | ---: | ---: |
| Qwen2.5-3B-Instruct | [1/7](logs/qwen-baseline.log) | [5/7](logs/qwen-improved.log) |
| Llama 3.2 3B Instruct | [1/7](logs/llama-baseline.log) | [6/7](logs/llama-improved.log) |

Уточнённый промпт улучшил обработку интервалов. Обе модели всё ещё вызывали функцию сводки на приветствие, а Qwen дополнительно ошиблась в формате команды на запрос полей. Автоматическая оценка проверяет вызов и результат инструмента. В ответах Qwen встречается неудачный перевод статуса `covered` как «защищен», хотя число записей верное.

[Сеанс обычного REPL](logs/qwen-repl.log) показывает историю, её сброс и выход. Живая проверка OpenRouter и сравнение ответа на приветствие описаны выше.

### Сравнение скорости на CPU и RTX

Везде использовались llama.cpp b13368, 6 потоков, 128 токенов входа, 64 токена генерации и по два повтора. Замеры на RTX сделаны через Vulkan0 (NVIDIA GeForce RTX 5070 Ti Laptop GPU).

| Модель и конфигурация | Обработка входа, токенов/с | Генерация, токенов/с |
| --- | ---: | ---: |
| [Maple Preview TQ1_0, CPU](logs/maple-cpu-bench.log) | 217,43 ± 2,32 | 48,75 ± 0,72 |
| [Maple Preview TQ1_0, RTX](logs/maple-gpu-bench.log) | 1 834,15 ± 3,92 | 238,89 ± 2,57 |
| [GPT-OSS 20B Q4_K_M, RTX, 16 из 25 слоёв](logs/gpt-oss-20b-gpu-layers-bench.log) | 239,68 ± 6,85 | 55,68 ± 0,57 |
| [GPT-OSS 20B Q4_K_M, RTX, 18 из 25 слоёв](logs/gpt-oss-20b-gpu-layers-bench.log) | 285,32 ± 28,28 | 65,07 ± 0,36 |
| [GPT-OSS 20B Q4_K_M, автоматическое размещение](logs/gpt-oss-20b-gpu-bench.log) | 126,73 ± 5,53 | 28,24 ± 0,58 |

Maple на RTX генерировала в 4,9 раза быстрее, чем на CPU. У GPT-OSS при 18 слоях журнал загрузки подтвердил 7 745,90 МиБ весов на Vulkan0 и 3 327,93 МиБ в CPU-буфере. Разница с Maple относится к этим конфигурациям, включая квантование и размещение слоёв. Два повтора дают ориентир по скорости.

```powershell
$bench = ".\.runtime\llama.cpp\llama-bench.exe"
& $bench -m ".\.runtime\models\maple-preview-TQ1_0-head-F16.gguf" -dev none -ngl 0 -t 6 -p 128 -n 64 -r 2 -o md
& $bench -m ".\.runtime\models\maple-preview-TQ1_0-head-F16.gguf" -dev Vulkan0 -ngl 99 -t 6 -p 128 -n 64 -r 2 -o md
& $bench -m ".\.runtime\models\gpt-oss-20b-Q4_K_M.gguf" -dev Vulkan0 -ngl 16,18 -t 6 -p 128 -n 64 -r 2 -o md -v
& $bench -m ".\.runtime\models\gpt-oss-20b-Q4_K_M.gguf" -dev Vulkan0 -ngl 99 -fitt 1024 -fitc 512 -t 6 -p 128 -n 64 -r 2 -o md
```

[Maple Preview GGUF](https://huggingface.co/deepgrove/maple-preview-GGUF) · [GPT-OSS 20B GGUF, ревизия прогона](https://huggingface.co/unsloth/gpt-oss-20b-GGUF/tree/d449b42d93e1c2c7bda5312f5c25c8fb91dfa9b4)

## Автоматические тесты

Из корня проекта выполните:

```powershell
Push-Location lab01
python -B -X utf8 -m unittest discover -s tests -v
Pop-Location
```

Проверки покрывают границы полуинтервала и ошибки дат, список разрешённых вызовов, цикл «модель → функция → модель», SSE, историю и сброс чата, запись журнала оценки, URL OpenRouter и безопасную передачу заголовка авторизации. Для проверок API используется имитация HTTP-ответов. Все 28 тестов прошли. Этот набор можно выполнять без моделей, сети и ключа.

## Файлы

- `agent.py` — клиент SSE, консольный чат, ручной протокол и прогон сценариев.
- `ton_tools.py` — две функции работы с фиксированной выборкой.
- `data/ton_demo.json` — синтетические записи и объявленное покрытие.

[Qwen2.5-3B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) · [Llama-3.2-3B-Instruct GGUF](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF) · [Сборки llama.cpp](https://github.com/ggml-org/llama.cpp/releases)
