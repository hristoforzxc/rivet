# Rivet в Terminal-Bench 2.0

**В исходной проверке использовались только локальные тестовые данные.** Испытания с Harbor и Docker, запросы к реальной модели, сравнение с другими агентами и официальный результат в неё не входили. Выбраны **3 из 89 задач** по программированию и обработке данных. По этой выборке нельзя определить место в рейтинге.

[RivetAgent](tools/harbor_agent.py) реализует интерфейс внешнего агента Harbor `BaseAgent`. Он использует клиент Rivet для Responses API и отдельный цикл работы с терминалом. Подготовка изменений в рабочей области CLI, автоматические повторы тестов и этапы рецензирования в эту оценку не входят. Команды модели выполняются только через `environment.exec` в Harbor. После завершения работы агента Harbor запускает проверку решения.

## Проверка адаптера без сети

В Windows откройте корневой каталог Rivet и запустите тесты.

```powershell
py -3.12 -B -X utf8 -m unittest discover -s tests -p test_harbor_agent.py -v
```

Если меняете [общий клиент](rivet/provider.py), сначала проверьте его взаимодействие с адаптером.

```powershell
py -3.12 -B -X utf8 -m unittest discover -s tests -p test_harbor_agent.py -k TransportContractTests -v
```

Набор [TransportContractTests](tests/test_harbor_agent.py) вызывает `RivetAgent.preflight()` и штатный клиент с тестовыми настройками Hollow и имитацией HTTPS в памяти. Он проверяет идентификатор модели и отсутствие заданного `effort` в обоих запросах. Ответы в формате Responses содержат вызов инструмента и итоговый текст. Допускаются ответы с указанным уровнем рассуждения и без него. Несовпадение модели или неверный тип `reasoning` либо `effort` вызывает ошибку. Перед испытаниями устраните ошибки тестов. Эти проверки не устанавливают доступность сервиса, модели или качество решения.

В остальных тестах ответы клиента и терминала заданы заранее. Если Harbor не установлен, минимальные интерфейсы базового класса и параметров создаются в памяти. При установленном Harbor отдельный тест загружает штатную фабрику, параметры, `AgentContext` и `ExecResult`. Пропуск этого теста означает, что совместимость с установленным Harbor на данной машине не проверялась.

## Воспроизведение выборки

Используйте изолированную среду Linux с Python 3.12, **Harbor 0.31.0** и Docker Compose. Запускайте команды из корня Rivet. На хосте задайте `HOLLOW_API_KEY` или настройте профиль `provider.hollow` в OpenCode. Адрес по умолчанию — `https://hollowapi.cv/v1`. Для его изменения служит `HOLLOW_BASE_URL`. Если ключ читается из профиля, адрес в окружении должен совпадать с адресом профиля. Адаптер отклоняет дополнительные переменные окружения агента.

Перед запуском адаптер проверяет `provider.MODEL == 'gpt-6.2-sol'` и `provider.EFFORT is None`. Клиент должен поддерживать `Client(cancel=...)`. Оставьте параметр Harbor `reasoning_effort` в состоянии `default`, опустив флаг `--effort`. В запросах нет `reasoning.effort`. На каждом шаге ответ должен подтверждать модель `gpt-6.2-sol`. Если Hollow сообщает выбранный уровень рассуждения, адаптер записывает его в метрики.

[Зафиксированная версия реестра Harbor](https://raw.githubusercontent.com/harbor-framework/harbor/15914b6bf3ada75f581c65bcf7c0715e786c13d7/registry.json) сопоставляет `terminal-bench@2.0` с [ревизией заданий](https://github.com/harbor-framework/terminal-bench-2/tree/69671fbaac6d67a7ef0dfec016cc38a64ef7a77c) для всех трёх задач. При подготовке агент сверяет их имена. Сохраняйте ревизию и точный перечень задач. Замена локальной задачей с тем же именем, версией `latest`, другим выпуском набора или маской меняет условия испытания. Задачи по безопасности и другие задачи с повышенным риском в выборку не входят.

**Предварительная проверка в Bash** обращается к общедоступному реестру и метаданным Git. Убедитесь, что Harbor выбрал ровно три испытания. Команда `--dry-run` не выполняет задания, не проверяет доступ к Hollow и не загружает образы для тестирования.

```bash
set -euo pipefail
export HARBOR_TELEMETRY=off PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export PYTHONPATH="$PWD"
test "$(harbor --version)" = 0.31.0
harbor agent schema tools.harbor_agent:RivetAgent --json
subset=(
  --dataset terminal-bench@2.0
  --registry-url https://raw.githubusercontent.com/harbor-framework/harbor/15914b6bf3ada75f581c65bcf7c0715e786c13d7/registry.json
  --include-task-name cancel-async-tasks
  --include-task-name large-scale-text-editing
  --include-task-name multi-source-data-merger
  --env docker --delete --no-stream
  --n-samples 1 --n-concurrent 1 --max-retries 0
  --jobs-dir "$PWD/harbor-jobs"
)
rivet=(
  --agent tools.harbor_agent:RivetAgent
  --model hollow/gpt-6.2-sol --skip-model-parsing-and-provider-mapping
  --ak max_turns=24 --ak timeout_sec=840 --ak command_timeout_sec=45 --ak output_budget=65536
)
harbor run "${subset[@]}" "${rivet[@]}" --dry-run
```

**Запуск испытаний** выполняется в той же сессии Bash. Команда загружает недостающие задачи и образы, запускает сторонний код в одноразовых контейнерах и отправляет текст задания и результаты команд провайдеру модели. За вызовы может взиматься плата. Изолируйте контейнеры от файлов хоста, учётных данных и сокета Docker. На время работы агента ограничьте исходящие сетевые подключения на уровне среды. Сама инструкция модели такой изоляции не обеспечивает. В задачах указаны теги образов. Запишите фактические хеши образов и используйте одинаковые образы для всех систем. Команды не запрашивают загрузку в Hub, регистрацию или экспорт трассировок.

```bash
: "${subset[0]:?Сначала проверьте выборку}" "${rivet[0]:?Не заданы параметры Rivet}"
harbor run "${subset[@]}" "${rivet[@]}"
```

## Интерпретация результатов

Храните `harbor-jobs/<job>/<trial>/result.json` каждого испытания и итоговую конфигурацию задания в закрытом доступе. Не передавайте модели эти файлы, тесты проверяющей системы, эталонные решения, оценки и предыдущие попытки. Адаптер отправляет задание, общие указания и недавние пары команд и результатов. Для каждого выходного потока сохраняется до 8 000 символов и отметка об усечении. При превышении 128 000 символов самые старые пары удаляются, последняя пара сохраняется. Docker буферизует вывод до усечения. Проверка зарезервированных путей обнаруживает прямые обращения. Изоляция зависит от доверенной установки Harbor, чистых образов и загрузки тестов после завершения работы агента.

- **Результат.** Сохраните `task_id`, `task_checksum`, `agent_info`, `reward_valid`, `verifier_result.rewards` и категорию исключения. Статус `agent_result.metadata.rivet.status=answered` означает, что модель вернула итоговый текст. Проверьте оценку проверяющей системы и её действительность. Учитывайте ошибки, нулевые оценки и пропуски, в том числе при отсутствии сведений о расходе токенов.
- **Время.** Интервал от `agent_execution.started_at` до `finished_at` охватывает работу агента. Срок испытания также включает подготовку и проверку. В `agent_result.metadata.rivet` записаны `elapsed_sec`, `provider_sec`, `command_sec`, число шагов и команд, ненулевых кодов выхода и тайм-аутов. Harbor может прервать испытание до истечения лимита адаптера. При тайм-ауте отдельной команды модель получает неизвестный код выхода. Перед повтором проверьте состояние среды. При отмене клиент получает сигнал, а управление возвращается Harbor.
- **Токены.** `agent_result.n_input_tokens` включает кешированные токены, `n_output_tokens` включает токены рассуждения. `n_cache_tokens` и `metadata.rivet.reasoning_tokens` остаются неизвестными, если хотя бы один учтённый ответ не содержит соответствующего значения. `usage_complete` характеризует полноту обязательных счётчиков для вызовов `respond`. При неполных данных известна только нижняя граница расхода. Внутренние повторы HTTP, дополнительная плата и стоимость в долларах не определяются. Общий бюджет ограничивает суммарный размер ответов. На каждый запрос дополнительно действует `provider.OUTPUT_TOKENS`.
- **Модель и журнал.** Параметр `--skip-model-parsing-and-provider-mapping` сохраняет имя `hollow/gpt-6.2-sol`, при этом Harbor может указывать `harbor-skip-parsing` как провайдера. Сверяйте `observed_model`, `confirmed_turns` и `turns`. Поле `requested_effort` равно `null`. В `observed_effort` записан уровень из последнего принятого ответа или `null`. Значения по шагам находятся в `turn_log` вместе с ограничениями на размер ответа, длительностью, известным расходом, кодом выхода и признаками тайм-аута или усечения. Текст итогового ответа хранится в памяти в `agent.final_answer`. В отчёт входит только его длина. Адаптер не сохраняет диалог, команды, исходные потоки или файл ATIF. Harbor и проверяющая система могут создавать собственные локальные журналы.

При сравнении сохраняйте параметры выборки и фиксируйте версию каждого агента. Независимо подтвердите совпадение адреса Hollow, возвращённой модели, режима выбора уровня рассуждения, лимитов, хешей задач, образов, ресурсов, сетевых правил, повторов и числа попыток. Отдельно отметьте различия в доступных значениях `observed_effort`. Сравнивайте результаты попарно на одних и тех же задачах. Включайте время и токены неудачных попыток. Имя провайдера или параметр CLI сами по себе не доказывают одинаковость условий. Одной попытки на задачу достаточно лишь для первичной проверки.

## Первоисточники

- [Инструкция Terminal-Bench 2.0](https://github.com/harbor-framework/terminal-bench-2/blob/69671fbaac6d67a7ef0dfec016cc38a64ef7a77c/README.md), [Выпуск Harbor 0.31.0](https://github.com/harbor-framework/harbor/releases/tag/v0.31.0), [собственные агенты](https://docs.harborframework.com/agents/custom-agents.md), [сопоставление моделей](https://docs.harborframework.com/agents/agent-auth-resolution.md), [отключение телеметрии](https://docs.harborframework.com/telemetry/telemetry.md), [сетевые правила](https://docs.harborframework.com/tasks/network-policies.md).
- Исходный код Harbor 0.31.0 — [CLI](https://github.com/harbor-framework/harbor/blob/v0.31.0/src/harbor/cli/jobs.py), [фильтр задач](https://github.com/harbor-framework/harbor/blob/v0.31.0/src/harbor/models/job/config.py), [фабрика](https://github.com/harbor-framework/harbor/blob/v0.31.0/src/harbor/agents/factory.py), [BaseAgent](https://github.com/harbor-framework/harbor/blob/v0.31.0/src/harbor/agents/base.py), [среда](https://github.com/harbor-framework/harbor/blob/v0.31.0/src/harbor/environments/base.py), [тайм-ауты Docker](https://github.com/harbor-framework/harbor/blob/v0.31.0/src/harbor/environments/docker/docker.py), [контекст](https://github.com/harbor-framework/harbor/blob/v0.31.0/src/harbor/models/agent/context.py), [результаты](https://github.com/harbor-framework/harbor/blob/v0.31.0/src/harbor/models/trial/result.py), [порядок испытания](https://github.com/harbor-framework/harbor/blob/v0.31.0/src/harbor/trial/single_step.py), [загрузка тестов](https://github.com/harbor-framework/harbor/blob/v0.31.0/src/harbor/verifier/verifier.py).
