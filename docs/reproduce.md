# Повторить сравнение пяти харнессов

[Методика](../BENCHMARKS.md) · [Исходный план](../benchmarks/013/plan.json) · [Код проверки](../tools/panel_data.py)

## Проверить опубликованные числа

Запускайте команды из корня репозитория. Для пересчёта таблицы достаточно Python 3.12. Ключ, датасеты, внешние клиенты и сеть не нужны.

```powershell
py -3.12 -B -X utf8 -m tools.panel_stats
py -3.12 -B -X utf8 -m tools.panel_stats --json
```

Параметр `--complete` превращает неполную выборку в ошибку. Параметр `--expect` принимает сохранённый отдельно идентификатор манифеста. Проверка сверяет хеши файлов, порядок попыток, связь оценок с ответами и вердиктами судьи, учёт токенов и лимиты. Пересчёт из обезличенного журнала не позволяет восстановить или заново оценить скрытое содержимое ответов. Хеш защищает от незаметной подмены только при наличии независимой копии исходной контрольной суммы.

Для PNG нужны Chrome и Playwright. Изображения строятся без сети со шрифтами из `rivet/static`. В частичном отчёте флаг `--partial` обязателен. Пока часть наборов без общих оценок, первая диаграмма показывает число решённых задач без AA. Когда у всех участников есть хотя бы одна общая задача в каждом из семи наборов, вместо числа решений появляется основная метрика — среднее семи долей. Для сравнения времени и стоимости используются все общие задачи, включая AA.

```powershell
py -3.12 -m venv .venv-charts
$chart = '.\.venv-charts\Scripts\python.exe'
& $chart -m pip install playwright==1.65.0
& $chart -B -X utf8 -m tools.panel_chart --partial --dest ..\rivet-charts
```

## Восстановить входные данные

Воспроизведение замеров относится к версии `v0.13.0`. Если работаете с более новой версией, возьмите чистую копию тега. Все нижеследующие команды рассчитаны на PowerShell 7, Windows x64 и Python 3.12.7. Нужен Git с частичным клонированием. Папки данных и журнала размещайте вне репозитория на локальной файловой системе с поддержкой жёстких ссылок.

```powershell
$parent = Split-Path -Parent $PWD.Path
$data = Join-Path $parent 'rivet-data'
$run = Join-Path $parent 'rivet-trial'
$export = Join-Path $parent 'rivet-export'
$reference = (Resolve-Path .\benchmarks\013).Path
py -3.12 -m venv .venv-panel
$python = (Resolve-Path .\.venv-panel\Scripts\python.exe).Path
& $python -m pip install -r tools\requirements-panel.txt
& $python -B -X utf8 -m tools.panel_setup fetch $data
& $python -B -X utf8 -m tools.panel_setup check $data
```

`fetch` получает [шесть наборов вопросов и оценщики](../bench/question-sources.json), [LiveCodeBench](coding-eval.md) и выбранные каталоги [Terminal-Bench](https://github.com/harbor-framework/terminal-bench/tree/4070d6cef56a7d20cb5dc98d5e10ada88a6b9440). Существующие данные проверяются на месте. При несовпадении контрольных сумм выберите новый каталог. Программа загружает внешний код оценивания BBEH, CharXiv и IFEval только после проверки его SHA-256.

`check` заново строит выборку и порядок запусков. Ключ `--reference $reference` дополнительно сверяет их и окружение с замером. Сравниваются даже байты интерпретатора. Интерпретатор виртуального окружения Windows может отличаться от системного. Для точного совпадения с исходной машиной можно использовать зависимости из окружения с системным интерпретатором в отдельном окне PowerShell.

```powershell
$env:PYTHONPATH = (Resolve-Path .\.venv-panel\Lib\site-packages).Path
$python = (py -3.12 -c 'import sys; print(sys.executable)')
& $python -B -X utf8 -m tools.panel_setup check $data --reference $reference
```

## Подготовить Linux для четырёх задач

Команда `build` получает закреплённое ядро Debian, слои образов Python из Docker Hub и пакеты из файлов `uv.lock` самих задач. Она собирает и проверяет отдельные образы для автономной проверки. Docker Desktop не нужен.

```powershell
& $python -B -X utf8 -m tools.panel_setup build $data
```

Использовалась [сборка QEMU для Windows x64 от 18 декабря 2026 года](https://qemu.weilnetz.de/w64/). Сверьте файл `qemu-w64-setup-20261218.exe` с его `.sha512` у поставщика. Поместите содержимое установки, включая DLL и каталог `share`, в `$data\linux-runner\qemu`. Ожидаемый путь к бинарному файлу заканчивается на `qemu\qemu-system-x86_64.exe`. Перед запуском проверяются хеши исполняемого файла, ядра и образов. Для каждой загрузки гость получает 1 536 МиБ памяти и два виртуальных процессора. Сеть и общие каталоги отключены.

```powershell
& $python -B -X utf8 -m tools.panel_setup check $data --runtime
& $python -B -X utf8 -m tools.panel_setup controls $data
```

`controls` проверяет исходное состояние и запускает эталонное решение в отдельной среде. Успех требует, чтобы исходное состояние не прошло, а эталон прошёл. На эмуляторе это может занять десятки минут. Файлы эталона хранятся за пределами каталога участника. В задании агент получает только пользовательскую часть `/app` и условие с описанием адаптации.

## Подключить клиентов

Для пересчёта опубликованного отчёта этот шаг не нужен. Чтобы повторить живой эксперимент, установите клиенты и задайте абсолютные пути через следующие переменные окружения. Пути по умолчанию определены в [native.py](../bench/native.py) и [panel_clients.py](../bench/panel_clients.py).

| Переменная | Что указать |
|---|---|
| `RIVET_FREEHAND_ROOT` | Каталог FreeHand 0.1.5 с `src/freehand` и редактируемой установкой в `.venv/Scripts/python.exe` |
| `RIVET_OPENCODE_EXE` | Исполняемый файл OpenCode 2.4.5 |
| `RIVET_PI_ROOT` | Каталог пакета `@earendil-works/pi-coding-agent` 1.9.1 с `dist/bundle/cli.js` |
| `RIVET_NODE_EXE` | `node.exe` для Pi |
| `RIVET_DSH_ROOT` | Каталог пакета `@deepseek-ai/dsh` 0.2.2-rc.5 с `lib/bin.js` |
| `RIVET_DSH_NODE` | `node.exe` для DeepSeek Harness |
| `RIVET_GIT_ROOT` | Git для Windows с `usr/bin/sh.exe` |
| `RIVET_RG_EXE` | `rg.exe` из ripgrep |

```powershell
& $python -B -X utf8 -m tools.panel_setup check $data --clients --runtime --reference $reference
```

Одинаковые номера версий могут соответствовать разным сборкам. Без `--reference` программа проверяет установки и формирует их отпечатки для нового опыта. Для точного воспроизведения нужны совпадающие версии и хеши. Исходники сторонних клиентов в этот репозиторий не включены.

## Провести новый опыт

Только действия `run` и `judge` обращаются к платному API. Выполняйте исследование в выделенной среде без личных данных. Участники и проверяемый Python-код на Windows работают во временных каталогах от имени текущего пользователя. Изоляция профиля и переменных окружения не ограничивает все права процесса на компьютере.

```powershell
& $python -B -X utf8 -m bench.panel freeze $run --data $data
& $python -B -X utf8 -m bench.panel status $run --data $data
& $python -B -X utf8 -m bench.panel run $run --data $data --limit 40 --ceiling 5 --ask-key
& $python -B -X utf8 -m bench.panel judge $run --data $data --limit 12 --ceiling 5 --ask-key
& $python -B -X utf8 -m bench.panel score $run --data $data
```

`freeze` создаёт новый план и сохраняет код в `frozen`. Повторные вызовы `run` и `judge` продолжают тот же журнал. Запускайте команды по очереди. После трёх последовательных отказов клиент останавливается. Проверьте причину перед продолжением. Предел `--limit` задан в новых попытках за один вызов. `--ceiling 5` останавливает резервирование новой попытки, когда накопленная оценка по всему журналу достигла 5 долларов. Это пример ограничения для первого блока. Один запуск может пересечь порог, а провайдер может списать другую сумму. Для продолжения после порога нужен больший бюджет.

## Проверить и опубликовать результаты

```powershell
& $python -B -X utf8 -m bench.panel score $run --data $data
& $python -B -X utf8 -m bench.panel audit $run --data $data --replay
& $python -B -X utf8 -m tools.panel_export $run $export --data $data
& $python -B -X utf8 -m tools.panel_stats $export --complete
```

Аудит повторно выполняет проверки файлов и пересчитывает оценки по сохранённым ответам. Для AA и CharXiv используются ранее записанные вердикты. Если журнал неполный, `audit` возвращает код 3. Для его явного промежуточного экспорта добавьте `--partial` к `tools.panel_export` и уберите `--complete` из последней команды. Другие ошибки требуют расследования. Экспорт пишется только в новый каталог.

В публичные материалы включайте только проверенный экспорт. Приватный журнал содержит ответы и файлы решений. Сохраните его отдельно для повторной проверки.
