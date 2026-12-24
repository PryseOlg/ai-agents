# ЛР 6. TON-ассистент в Langflow

Поток переносит [диалог TON из ЛР 5](../lab05/README.md) в Langflow 1.14.1 и добавляет анкету и пакетную проверку периодов. [Экспорт потока](ton_flow.json) · [Локальный прогон](demo.md).

```mermaid
flowchart LR
  Input["Chat Input"] --> Route{"If-Else: /batch?"}
  Route -->|False| Dialog["TON Dialogue + RAG + Profile"]
  Dialog --> Answer["Ответ диалога"]
  Route -->|True| MCP["MCP Tools: period_rows"]
  MCP --> Batch["Batch Run: строка на период"]
  Batch --> Report["TON Batch Report"]
  Report --> BatchAnswer["Пакетный ответ"]
```

Ветка диалога использует [граф ЛР 5](../lab05/graph.py), [справочник TON](../lab04/knowledge/metrics.md) и локальные эмбеддинги. В пределах сеанса уточнение «А если…» получает предыдущую справочную тему. Ссылки под ответом указывают на файлы и разделы справочника в репозитории.

Команда `/profile` показывает сохранённые факты и первый открытый вопрос анкеты. После ответа локальная модель извлекает только подтверждённые фразой факты. [Профиль](runtime.py) сохраняет их в JSON по ID сессии и продолжает анкету с первого пропущенного вопроса. Для восстановления профиля после перезапуска нужны тот же ID сессии и каталог состояния. Буфер реплик и справочная тема живут в процессе Langflow.

На ветке `True` штатный **MCP Tools** вызывает `period_rows` у [своего сервера FastMCP](mcp_server.py). Сервер оборачивает [инструменты ЛР 1](../lab01/ton_tools.py) и возвращает строку на каждый период. Штатный **Batch Run** получает таблицу и запускает один запрос к модели на строку. В отчёте статусы и числа берутся из MCP, а пояснения — из Batch Run.

## Локальный запуск

Из корня репозитория, под Python 3.11, установите отдельное окружение.

```powershell
python -m venv .runtime/lab06-venv
.\.runtime\lab06-venv\Scripts\python.exe -m pip install -r lab06/requirements.txt
```

Убедитесь, что llama.cpp и два GGUF-файла лежат в `.runtime` по [инструкции ЛР 4](../lab04/README.md#запуск). Команда ниже сама запускает локальные модели, FastMCP и Langflow. Для CPU добавьте `-Cpu`. Сервисы занимают порты 8080, 8083, 8090 и 7860.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\lab06\start.ps1
```

Оставьте первый терминал открытым. Когда в журнале Langflow появится `Application startup complete`, во втором терминале импортируйте сохранённый поток и зарегистрируйте MCP.

```powershell
.\.runtime\lab06-venv\Scripts\python.exe -B -X utf8 -m lab06.setup_flow --import
```

Откройте `http://127.0.0.1:7860`, найдите **TON Assistant** и откройте Playground. Для пересборки JSON из исходников запустите ту же команду без `--import`.

## Воспроизведение прогона

Выберите новый ID демонстрации и выполните первую половину теста. Затем остановите Langflow сочетанием Ctrl+C в первом терминале и запустите снова той же командой. После старта выполните вторую команду с тем же ID.

```powershell
.\.runtime\lab06-venv\Scripts\python.exe -B -X utf8 -m lab06.smoke before --session ton-review-01
.\.runtime\lab06-venv\Scripts\python.exe -B -X utf8 -m lab06.smoke after --session ton-review-01
```
