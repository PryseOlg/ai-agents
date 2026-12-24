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

[Сеанс обычного REPL](logs/qwen-repl.log) показывает историю, её сброс и выход. OpenRouter настроен в клиенте. Для живого сравнения нужен ключ в `OPENROUTER_API_KEY`, в текущем сеансе ключа не было.

### Замер Maple Preview на CPU

[Лог llama-bench](logs/maple-cpu-bench.log) фиксирует 217,43 токена/с на обработке 128 токенов входа и 48,75 токена/с при генерации 64 токенов. Запуск с шестью потоками, `-dev none -ngl 0`, по два повтора, конфигурация Maple Preview TQ1_0-head-F16. Сравнение с gpt-oss-20b или Qwen3.5-27B на GPU пока не проведено.

```powershell
.\.runtime\llama.cpp\llama-bench.exe -m ".\.runtime\models\maple-preview-TQ1_0-head-F16.gguf" -dev none -ngl 0 -t 6 -p 128 -n 64 -r 2 -o md
```

## Файлы

- `agent.py` — клиент SSE, консольный чат, ручной протокол и прогон сценариев.
- `ton_tools.py` — две функции работы с фиксированной выборкой.
- `data/ton_demo.json` — синтетические записи и объявленное покрытие.

[Qwen2.5-3B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) · [Llama-3.2-3B-Instruct GGUF](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF) · [Сборки llama.cpp](https://github.com/ggml-org/llama.cpp/releases)
