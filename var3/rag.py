import argparse
import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psycopg
from docx import Document
from pypdf import PdfReader
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "documents"
PIPELINE_VERSION = "e5-761b726d-q8-chunk-v2"


class Embedder:
    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(ROOT / "model/tokenizer.json"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            ROOT / "model/model_quantized.onnx", options, providers=["CPUExecutionProvider"]
        )

    def encode(self, text, prefix):
        encoded = self.tokenizer.encode(f"{prefix}: {text}")
        feeds = {
            "input_ids": np.array([encoded.ids[:512]], dtype=np.int64),
            "attention_mask": np.array([encoded.attention_mask[:512]], dtype=np.int64),
            "token_type_ids": np.array([encoded.type_ids[:512]], dtype=np.int64),
        }
        (hidden,) = self.session.run(None, {item.name: feeds[item.name] for item in self.session.get_inputs()})
        mask = feeds["attention_mask"][..., None]
        pooled = (hidden * mask).sum(axis=1)[0] / mask.sum()
        return (pooled / np.linalg.norm(pooled)).tolist()

    def chunks(self, text, size=240, overlap=40):
        text = re.sub(r"\s+", " ", text).strip()
        offsets = self.tokenizer.encode(text, add_special_tokens=False).offsets
        for start in range(0, len(offsets), size - overlap):
            end = min(start + size, len(offsets))
            part = text[offsets[start][0]:offsets[end - 1][1]].strip()
            if part:
                yield part
            if end == len(offsets):
                break


def extract(path):
    if path.suffix == ".pdf":
        for number, page in enumerate(PdfReader(path).pages, 1):
            text = page.extract_text()
            if not text.strip():
                print(f"Предупреждение: {path.name}, стр. {number}: нет текстового слоя, OCR не подключён.")
            else:
                yield f"стр. {number}", text
    elif path.suffix == ".docx":
        # Для учебного корпуса DOCX содержит заголовки и абзацы, без таблиц.
        heading, paragraphs = "Начало документа", []
        for paragraph in Document(path).paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue
            style = paragraph.style.style_id
            if style.startswith("Heading") or style == "Title":
                if paragraphs:
                    yield heading, "\n".join(paragraphs)
                heading, paragraphs = text, []
            else:
                paragraphs.append(text)
        if paragraphs:
            yield heading, "\n".join(paragraphs)
    else:
        raise ValueError(f"Неподдерживаемый формат: {path.name}")


def ingest(conn, model):
    items = json.loads((DOCS / "manifest.json").read_text())
    ids = [item["id"] for item in items]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Манифест должен содержать непустой список уникальных doc_id")
    updated = skipped = 0
    with conn.transaction():
        # Снимок заменяется атомарно; два запуска загрузки не должны перемешаться.
        conn.execute("SELECT pg_advisory_xact_lock(3003)")
        for item in items:
            doc_id, version, group = item["id"], item["version"], item["group"]
            path = DOCS / item["file"]
            if path.parent != DOCS or not path.is_file():
                raise ValueError(f"Файл из манифеста не найден в documents/: {item['file']}")
            metadata = json.dumps([path.name, version, group, PIPELINE_VERSION], ensure_ascii=False).encode()
            fingerprint = hashlib.sha256(path.read_bytes() + b"\x00" + metadata).hexdigest()
            row = conn.execute("SELECT fingerprint FROM documents WHERE doc_id = %s", (doc_id,)).fetchone()
            if row == (fingerprint,):
                skipped += 1
                continue
            parts = [(locator, chunk) for locator, body in extract(path) for chunk in model.chunks(body)]
            if not parts:
                raise ValueError(f"Не извлечён текст: {path.name}")
            conn.execute("DELETE FROM documents WHERE doc_id = %s", (doc_id,))
            conn.execute("INSERT INTO documents VALUES (%s, %s, %s, %s, %s)",
                         (doc_id, path.name, version, fingerprint, group))
            with conn.cursor() as cursor:
                cursor.executemany("INSERT INTO chunks (doc_id, chunk_no, locator, body, embedding) "
                                   "VALUES (%s, %s, %s, %s, %s::vector)",
                                   [(doc_id, i, locator, chunk, str(model.encode(chunk, "passage")))
                                    for i, (locator, chunk) in enumerate(parts, 1)])
            updated += 1
        removed = conn.execute("DELETE FROM documents WHERE NOT (doc_id = ANY(%s))", (ids,)).rowcount
        count = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    print(f"Документов: {len(ids)}; обновлено: {updated}; без изменений: {skipped}; удалено: {removed}; чанков: {count}")


def search(conn, model, question, groups, mode, top_k):
    base = """
        SELECT c.doc_id, c.chunk_no, d.filename, d.version, c.locator, c.body
        FROM chunks c JOIN documents d USING (doc_id)
        WHERE d.access_group = ANY(%s)
    """
    hits = []
    with conn.transaction():
        # Обе ветки видят один снимок даже при одновременной переиндексации.
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        if mode in ("vector", "hybrid"):
            conn.execute("SET LOCAL hnsw.iterative_scan = 'strict_order'")
            vector = str(model.encode(question, "query"))
            hits.append(conn.execute(base + "ORDER BY c.embedding <=> %s::vector LIMIT %s",
                                     (groups, vector, 20)).fetchall())
        if mode in ("text", "hybrid"):
            hits.append(conn.execute(base + """
                AND c.terms @@ websearch_to_tsquery('russian', %s)
                ORDER BY ts_rank_cd(c.terms, websearch_to_tsquery('russian', %s)) DESC, c.doc_id, c.chunk_no
                LIMIT %s
            """, (groups, question, question, 20)).fetchall())
    # RRF объединяет позиции, а не несопоставимые PostgreSQL FTS и cosine scores.
    scores = defaultdict(float)
    for branch in hits:
        for rank, row in enumerate(branch, 1):
            scores[row] += 1 / (60 + rank)
    return sorted(scores, key=lambda row: (-scores[row], row[0], row[1]))[:top_k]


def evaluate(conn, model):
    cases = json.loads((ROOT / "eval.json").read_text())
    k = 3
    print(f"Поиск по {len(cases)} вопросам, k={k} (релевантность по документу и месту):")
    for mode in ("text", "vector", "hybrid"):
        recalls, reciprocal_ranks = [], []
        for case in cases:
            relevant = {tuple(key) for key in case["relevant"]}
            rows = search(conn, model, case["q"], ["all"], mode, k)
            ranks = [rank for rank, row in enumerate(rows, 1) if (row[0], row[4]) in relevant]
            found = {(row[0], row[4]) for row in rows} & relevant
            recalls.append(len(found) / len(relevant))
            reciprocal_ranks.append(1 / ranks[0] if ranks else 0)
        print(f"{mode:>6}  Recall@{k}={np.mean(recalls):.2f}  MRR@{k}={np.mean(reciprocal_ranks):.2f}")

    question = '"FIN-713"'
    for mode in ("text", "vector", "hybrid"):
        public = search(conn, model, question, ["all"], mode, 10)
        finance = search(conn, model, question, ["all", "finance"], mode, 10)
        if any(row[0] == "finance" for row in public) or not any(row[0] == "finance" for row in finance):
            raise RuntimeError(f"Не пройдена проверка групп: {mode}")
    print("Фильтр групп в text/vector/hybrid: закрытый FIN-713 виден finance, не виден all.")


def main():
    parser = argparse.ArgumentParser(description="Демо подготовки данных и поиска для RAG")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest")
    sub.add_parser("eval")
    query = sub.add_parser("ask")
    query.add_argument("question")
    query.add_argument("--mode", choices=["text", "vector", "hybrid"], default="hybrid")
    query.add_argument("--group", choices=["all", "finance"], default="all", help="Учебная роль, не аутентификация")
    query.add_argument("--top-k", type=int, choices=range(1, 11), default=3, metavar="1..10")
    args = parser.parse_args()
    if args.command == "ask" and not 0 < len(args.question.strip()) <= 500:
        parser.error("вопрос должен содержать от 1 до 500 символов")

    model = Embedder()
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        if args.command == "ingest":
            ingest(conn, model)
        elif args.command == "eval":
            evaluate(conn, model)
        else:
            groups = ["all"] if args.group == "all" else ["all", args.group]
            rows = search(conn, model, args.question, groups, args.mode, args.top_k)
            print("Контекст для LLM (не сгенерированный ответ):")
            if not rows:
                print("Нет доступных кандидатов.")
            for rank, (_, _, filename, version, locator, body) in enumerate(rows, 1):
                print(f"[{rank}] {filename} · версия {version} · {locator}\n{body}\n")


if __name__ == "__main__":
    main()
