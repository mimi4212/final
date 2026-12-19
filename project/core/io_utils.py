# -*- coding: utf-8 -*-
"""文件导入模块。

支持 TXT / CSV 与界面粘贴文本，重点处理三件事：
  1) 编码兜底：UTF-8 -> GB18030 -> GBK -> BIG5，全部失败再交给 chardet 试探；
  2) CSV 结构识别：自动寻找"文本列"，找不到就拼接整行；
  3) 异常友好：文件不存在、空文件、无有效文本都给出中文提示。
"""

import csv
import io
from pathlib import Path

import config

TEXT_COLUMN_NAMES = {"text", "content", "body", "正文", "文本", "内容", "全文", "摘要"}

def _decode_quality(text: str) -> float:
    """评估解码文本的可读性。

    中文文本借助 jieba 分词：正确解码的内容（含繁体）大多能切成多字词，
    而错误编码（如 Big5 被 GB18030 解码）会得到大量生僻单字，
    因此用“落在长度≥2 的词中的汉字比例”作为评分；非中文文本看可打印比例。
    只取前 3000 字评分，避免大文件重复分词。
    """
    if not text:
        return -1.0
    sample = text[:3000]
    hanzi_count = sum(1 for ch in sample if "\u4e00" <= ch <= "\u9fff")
    if hanzi_count >= 8:
        try:
            import jieba
            jieba.setLogLevel(60)
            covered = 0
            for word in jieba.lcut(sample):
                if len(word) >= 2:
                    covered += sum(1 for ch in word if "\u4e00" <= ch <= "\u9fff")
            return covered / hanzi_count
        except ImportError:
            printable = sum(ch.isprintable() or ch in "\r\n\t" for ch in sample)
            return printable / len(sample)
    printable = sum(ch.isprintable() or ch in "\r\n\t" for ch in sample)
    return printable / len(sample)


def decode_bytes(raw: bytes):
    """把字节流解码为文本，返回 (文本, 使用的编码)。

    先收集所有能严格解码成功的候选编码（含 chardet 猜测结果），
    再按可读性评分择优，避免 GB18030 抢先把 Big5 文件解成乱码；
    全部失败时才使用 chardet 以替换字符兜底。
    """
    candidates = []
    for order, encoding in enumerate(config.ENCODINGS):
        try:
            candidates.append((order, encoding, raw.decode(encoding)))
        except (UnicodeDecodeError, LookupError):
            continue

    try:
        import chardet
        guess = chardet.detect(raw)
        guessed = (guess.get("encoding") or "").lower()
        if guessed:
            try:
                candidates.append((len(config.ENCODINGS), guessed,
                                   raw.decode(guessed)))
            except (UnicodeDecodeError, LookupError):
                pass
    except ImportError:
        guessed = ""

    if candidates:
        # 质量分优先；同分时按配置中的编码顺序（序号小者优先）
        _, encoding, text = max(
            candidates,
            key=lambda item: (_decode_quality(item[2]), -item[0]),
        )
        return text, encoding

    # 所有严格解码均失败：chardet 探测后替换非法字节，保证导入流程不中断
    try:
        import chardet
        guess = chardet.detect(raw)
        encoding = guess.get("encoding") or "utf-8"
        return raw.decode(encoding, errors="replace"), encoding + "（容错替换）"
    except ImportError:
        raise ValueError("无法识别文件编码，请另存为 UTF-8 后重试。")


def read_text_file(path: Path):
    """读取纯文本文件，返回 (文本, 编码)。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"文件不存在：{path}")
    raw = path.read_bytes()
    if not raw.strip():
        raise ValueError(f"文件内容为空：{path.name}")
    text, encoding = decode_bytes(raw)
    if not text.strip():
        raise ValueError(f"文件解码后为空：{path.name}")
    return text, encoding


def _split_csv_rows(text: str):
    """把 CSV 文本切成行列表。"""
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    return list(csv.reader(io.StringIO(text), dialect))


def _find_text_column(header) -> int:
    """在表头中寻找文本列，找不到返回 -1。"""
    for index, cell in enumerate(header):
        if str(cell).strip().lower() in TEXT_COLUMN_NAMES:
            return index
    return -1


def read_csv_documents(path: Path) -> list:
    """读取 CSV，按配置返回一篇或多篇文档。"""
    text, _encoding = read_text_file(path)
    rows = [row for row in _split_csv_rows(text) if any(str(cell).strip() for cell in row)]
    if not rows:
        raise ValueError(f"CSV 没有有效数据行：{path.name}")

    header = rows[0]
    text_index = _find_text_column(header)
    has_header = text_index >= 0
    data_rows = rows[1:] if has_header else rows

    documents = []
    if config.CSV_ONE_DOC_PER_ROW:
        for index, row in enumerate(data_rows[:config.CSV_MAX_ROWS], start=1):
            if text_index >= 0 and text_index < len(row):
                content = row[text_index]
            else:
                content = " ".join(str(cell) for cell in row)
            content = content.strip()
            if not content:
                continue
            documents.append({
                "name": f"{path.stem}_{index:03d}",
                "raw": content,
                "source_type": "csv",
                "source_path": str(path),
            })
        if not documents:
            raise ValueError(f"CSV 未解析出有效文本：{path.name}")
    else:
        content = "\n".join(" ".join(str(cell) for cell in row) for row in data_rows)
        documents.append({
            "name": path.name,
            "raw": content,
            "source_type": "csv",
            "source_path": str(path),
        })
    return documents


def load_file_documents(path) -> list:
    """按扩展名分派，返回文档列表（每项含 name / raw / source_type）。"""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".txt", ".md", ".log"):
        text, _encoding = read_text_file(path)
        return [{
            "name": path.name,
            "raw": text,
            "source_type": "txt",
            "source_path": str(path),
        }]
    if suffix == ".csv":
        return read_csv_documents(path)
    raise ValueError(f"暂不支持的文件类型：{suffix}（仅支持 TXT / CSV）")


def load_sample_documents():
    """读取 data/samples 下的示例文档，方便首次运行直接演示。"""
    documents = []
    if not config.SAMPLE_DIR.exists():
        return documents
    for path in sorted(config.SAMPLE_DIR.glob("*.txt")):
        try:
            text, _encoding = read_text_file(path)
        except Exception:
            continue
        documents.append({
            "name": path.stem,
            "raw": text,
            "source_type": "sample",
            "source_path": str(path),
        })
    return documents
