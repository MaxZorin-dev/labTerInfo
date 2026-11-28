# Вариант 3 — поиск по корпоративным документам

Практическая №2 · Зорин Максим Андреевич · БИВТ-24-СП-3

- [Отчёт](отчет.md) — архитектура, запуск и оценка поиска.
- [Схема draw.io](architecture.drawio) · [PNG](architecture.png).
- В `documents/` — вымышленные PDF и DOCX с метаданными для проверки.

## Быстрый запуск

Нужны Docker, Docker Compose и `curl`. При первой сборке требуется доступ к Docker Hub, PyPI и Hugging Face; модель с токенизатором занимает около 135 МБ и не хранится в Git. Запусти из папки, в которой находится `docker-compose.yml`:

```bash
sh download-model.sh
docker compose up -d --wait db
docker compose run --build --rm demo ingest
docker compose run --rm demo ask 'За какой срок надо отчитаться после возвращения из деловой поездки?' --top-k 1
docker compose run --rm demo eval
docker compose down
```

`ask` выводит фрагменты и указатели на источники. LLM в демо не подключена; этап генерации спроектирован в отчёте. PostgreSQL не публикует порт на хост. `--group finance` переключает учебную роль, а не выполняет аутентификацию.
