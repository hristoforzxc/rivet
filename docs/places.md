# Географические предположения

Для некоторых логических задач на английском Rivet сверяет столицу, страну или континент со встроенной таблицей. Таблица доступна без сети. Исходные файлы распространяются на условиях [public domain](https://www.naturalearthdata.com/about/terms-of-use/).

В примере у одного участника указано ровно одно текущее местоположение.

~~~powershell
$q = 'Facts: Kim is currently in Vienna. Rules: Rule 1: If Kim is currently in Austria, then Pat paints. Query: Does Pat paint? Reply proved, disproved or unknown. Give only the final answer.'
py -3.12 -B -X utf8 -m rivet --local --json $q
py -3.12 -B -X utf8 -m rivet --answer --local-first --json $q
~~~

Первая команда сохраняет обе ветви рассуждения. Она завершается с кодом 1, потому что одних правил для доказательства недостаточно. Вторая возвращает `proved`, указывает источник предположения в `calculation.facts.assumption` и показывает ноль вызовов модели. Если добавить к условию `Use only the stated facts.`, справочник отключится. В этом случае вторая команда может обратиться к модели.

В таблице 3 482 написания городов и 222 названия стран с учётом синонимов. Совпадающие имена отбрасываются до фильтрации городов по размеру. Если у страны несколько столиц, статус столицы спорный или неизвестный, Rivet воздерживается от вывода. Для ряда стран не указан континент. Прошлые перемещения, несколько мест одновременно и возможная смена местоположения по правилам также блокируют вывод. Таблица отражает одну версию карт и не охватывает все населённые пункты мира.

## Воспроизведение

[Генератор таблицы](../tools/build_places.py) проверяет контрольные суммы обоих файлов и побайтово сравнивает результат с [модулем в репозитории](../rivet/place_data.py). Ключ API не нужен. Добавьте `--write` только для пересборки модуля.

~~~powershell
$base = 'https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson'
$data = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString()))
foreach ($name in 'ne_10m_populated_places.geojson', 'ne_50m_admin_0_countries.geojson') {
    Invoke-WebRequest "$base/$name" -OutFile (Join-Path $data.FullName $name)
}
py -3.12 -B -X utf8 -m tools.build_places $data.FullName
~~~

[Режимы ответа](../GUIDE.md#вопросы-и-изображения)
