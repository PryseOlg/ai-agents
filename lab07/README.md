# ЛР 7. Phoenix и Harness для TON-ассистента

Работа добавляет мониторинг и воспроизводимую проверку к [потоку Langflow из ЛР 6](../lab06/README.md). В занятии 11 Harness описан как обвязка вокруг агента. Здесь проверочная обвязка отправляет реальные реплики, сверяет результаты с [эталонами](cases.json) и помечает соответствующие трассы.

[Результаты прогона](results.md) · [Машиночитаемый отчёт](results.json)

## Как связаны трассы и проверки

1. [Подготовка](setup_flow.py) создаёт отдельный поток **TON Assistant Phoenix** из сохранённой схемы ЛР 6. Штатная интеграция Langflow отправляет в локальный Phoenix трассу узлов потока по OTLP/HTTP. Ветка с [трассируемым компонентом](ton_conversation.py) передаёт callbacks LangChain во вложенный LangGraph.
2. Phoenix показывает цепочку `Chat Input → If-Else → MCP Tools → Batch Run → Chat Output` для пакетной ветки и отдельные вызовы модели. Для диалога кроме трассы Langflow видна трасса `TON turn → LangGraph` с шагами подготовки, поиска и ответа.
3. [Harness](harness.py) проверяет выбранный выход If-Else, содержание ответа, поисковый запрос и ссылки, строки MCP и комментарии Batch Run. Через REST API он ищет трассы по проекту, времени запуска и исходной реплике, затем сверяет нужные спаны. Оценка **TON Harness** с типом `CODE` прикрепляется к корневому спану Langflow. Оценки вычисляются правилами из сценариев.
4. Первая фаза записывает учебный профиль. После перезапуска вторая фаза восстанавливает незавершённую анкету с тем же ID сессии и проверяет, что новая сессия начинается с пустого профиля. Профиль и трассы сохраняются в `.runtime/lab07`.

## Локальный запуск

Используйте отдельное окружение и локальные модели из [ЛР 6](../lab06/README.md#локальный-запуск). Из корня репозитория создайте окружение сервера Phoenix и Harness.

```powershell
python -m venv .runtime/lab07-venv
.\.runtime\lab07-venv\Scripts\python.exe -m pip install -r lab07/requirements.txt
powershell -NoProfile -ExecutionPolicy Bypass -File .\lab07\start.ps1
```

Оставьте терминал запущенным. Во втором терминале выполните подготовку и первую фазу, используя новый ID прогона.

```powershell
.\.runtime\lab06-venv\Scripts\python.exe -B -X utf8 -m lab07.setup_flow
.\.runtime\lab07-venv\Scripts\python.exe -B -X utf8 -m lab07.harness before --run-id local-01 --output .runtime/lab07/local-01.json
```

Остановите первый терминал сочетанием Ctrl+C и снова запустите `lab07/start.ps1`. Когда Langflow готов, выполните вторую фазу с тем же ID и файлом.

```powershell
.\.runtime\lab07-venv\Scripts\python.exe -B -X utf8 -m lab07.harness after --run-id local-01 --output .runtime/lab07/local-01.json
```

Интерфейс Phoenix открывается по адресу `http://127.0.0.1:6006`. Проект **TON-Assistant-Phoenix** содержит трассы из обеих фаз. В JSON-отчёте есть ID трасс, результаты отдельных проверок и ID аннотаций. Если проверка не проходит, Harness пишет причину и возвращает ненулевой код выхода.
