# -*- coding: utf-8 -*-
"""数据持久化模块（SQLite）。

设计说明（对应报告第三章）：
  documents   存储文档原文与清洗结果，是主表；
  word_freq   词频明细，随文档级联删除；
  keywords    关键词打分结果，保留每一列中间量便于答辩时解释；
  similarity  文档两两余弦相似度；
  stopwords   停用词表；
  analysis_runs 每次分析的参数快照，便于复现实验。

每次操作独立开连接，避免 QThread 与主线程共用连接引发的线程安全问题。
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from core.analyzer import tfidf_weight

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL,
    source_type TEXT    NOT NULL DEFAULT 'txt',
    source_path TEXT,
    raw_text    TEXT,
    clean_text  TEXT,
    char_count  INTEGER,
    token_count INTEGER,
    created_at  TEXT
);

CREATE TABLE IF NOT EXISTS word_freq (
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    word   TEXT    NOT NULL,
    freq   INTEGER NOT NULL,
    tfidf  REAL,
    PRIMARY KEY (doc_id, word)
);

CREATE TABLE IF NOT EXISTS keywords (
    doc_id     INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    rank       INTEGER NOT NULL,
    word       TEXT    NOT NULL,
    score      REAL,
    tfidf      REAL,
    pos_factor REAL,
    beta       REAL,
    freq       INTEGER,
    PRIMARY KEY (doc_id, rank)
);

CREATE TABLE IF NOT EXISTS similarity (
    doc_a  INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    doc_b  INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    cosine REAL,
    PRIMARY KEY (doc_a, doc_b)
);

CREATE TABLE IF NOT EXISTS stopwords (
    word TEXT PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS analysis_runs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT,
    doc_count  INTEGER,
    params     TEXT,
    note       TEXT
);
"""


class Storage:
    """SQLite 访问封装。"""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self):
        """上下文管理器：自动提交/回滚并关闭连接。"""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------ 文档
    def add_document(self, name, raw_text, clean_text,
                     source_type="txt", source_path="", token_count=0) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                """INSERT INTO documents
                   (name, source_type, source_path, raw_text, clean_text,
                    char_count, token_count, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (name, source_type, source_path, raw_text, clean_text,
                 len(clean_text), token_count, datetime.now().isoformat(timespec="seconds")),
            )
            return int(cursor.lastrowid)

    def list_documents(self, with_text=False) -> list:
        fields = "*" if with_text else "id, name, source_type, char_count, token_count, created_at"
        with self._connect() as conn:
            rows = conn.execute(f"SELECT {fields} FROM documents ORDER BY id").fetchall()
        return [dict(row) for row in rows]

    def update_document_clean(self, doc_id: int, clean_text: str):
        """重新清洗后回写清洗文本与字数，保证重启后仍保持一致。"""
        with self._connect() as conn:
            conn.execute(
                "UPDATE documents SET clean_text = ?, char_count = ? WHERE id = ?",
                (clean_text, len(clean_text), doc_id),
            )

    def delete_document(self, doc_id: int):
        with self._connect() as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    def clear_documents(self):
        with self._connect() as conn:
            conn.execute("DELETE FROM documents")

    # ------------------------------------------------------------ 分析结果
    def save_analysis(self, result, doc_ids=None):
        """把一次分析结果写库；doc_ids 与 result.names 一一对应。"""
        ids = list(doc_ids) if doc_ids else []
        if len(ids) != result.doc_count:
            # 名称兜底匹配
            existing = {row["name"]: row["id"] for row in self.list_documents()}
            ids = [existing.get(name, 0) for name in result.names]

        with self._connect() as conn:
            if ids:
                placeholders = ",".join("?" * len(ids))
                conn.execute(f"DELETE FROM word_freq WHERE doc_id IN ({placeholders})", ids)
                conn.execute(f"DELETE FROM keywords WHERE doc_id IN ({placeholders})", ids)

            for i, doc_id in enumerate(ids):
                if not doc_id:
                    continue
                conn.executemany(
                    "INSERT OR REPLACE INTO word_freq (doc_id, word, freq, tfidf) VALUES (?, ?, ?, ?)",
                    [(doc_id, word, freq, tfidf_weight(freq, result.idf.get(word, 1.0)))
                     for word, freq in result.freq[i].items()],
                )
                conn.executemany(
                    """INSERT OR REPLACE INTO keywords
                       (doc_id, rank, word, score, tfidf, pos_factor, beta, freq)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    [(doc_id, item["rank"], item["word"], item["score"], item["tfidf"],
                      item["pos_factor"], item["beta"], item["freq"])
                     for item in result.keywords[i]],
                )

            if ids and len(ids) > 1:
                conn.executemany(
                    "INSERT OR REPLACE INTO similarity (doc_a, doc_b, cosine) VALUES (?, ?, ?)",
                    [(ids[i], ids[j], float(result.sim_matrix[i, j]))
                     for i in range(len(ids)) for j in range(i + 1, len(ids))],
                )

            conn.execute(
                "INSERT INTO analysis_runs (created_at, doc_count, params, note) VALUES (?, ?, ?, ?)",
                (datetime.now().isoformat(timespec="seconds"), result.doc_count,
                 json.dumps(result.params, ensure_ascii=False), "GUI 分析"),
            )

    def stats(self) -> dict:
        with self._connect() as conn:
            docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            words = conn.execute("SELECT COUNT(*) FROM word_freq").fetchone()[0]
            keywords = conn.execute("SELECT COUNT(*) FROM keywords").fetchone()[0]
            pairs = conn.execute("SELECT COUNT(*) FROM similarity").fetchone()[0]
        return {"documents": docs, "word_freq": words, "keywords": keywords, "pairs": pairs}

    # ------------------------------------------------------------ 停用词
    def load_stopwords(self) -> set:
        with self._connect() as conn:
            return {row["word"] for row in conn.execute("SELECT word FROM stopwords")}

    def save_stopwords(self, words):
        with self._connect() as conn:
            conn.executemany("INSERT OR IGNORE INTO stopwords (word) VALUES (?)",
                             [(w,) for w in words])
