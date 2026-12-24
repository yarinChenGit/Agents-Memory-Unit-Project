"""
The pointer table: chunk_id -> where the chunk lives.

SQLite table `chunks`, columns in this exact order (extras after them):

    chunk_id | file_path | start_byte | end_byte | section | file_hash | text
    | text_path | deleted | created_at

* chunk_id   INTEGER PRIMARY KEY, increasing, permanent, never reused (not
             even after deletion: the next id is kept in table `meta`, not
             derived from MAX(chunk_id)).
* file_path  path of the source relative to the source root, forward slashes.
* start_byte, end_byte : byte offsets into the UTF-8 text at `text_path`,
             end exclusive; bytes [start, end) decode to exactly `text`.
* text_path  the file the offsets refer to: = file_path for plain text, the
             extracted-text sidecar for binary formats (PDF, DOCX).
* file_hash  SHA-256 hex of the source file (file_path, not the sidecar).

Chunks of a conversation can also have a date and a session. They are kept in
a small table of their own, `context` (chunk_id, date, session, prev_id), made
at the first write that needs it, so older stores stay as they are. prev_id is
the previous turn: the last live chunk stored before it with the same file_path
and session.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import time
import warnings
from pathlib import Path

COLUMNS = ("chunk_id", "file_path", "start_byte", "end_byte", "section", "file_hash", "text",
           "text_path", "deleted", "created_at")

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id   INTEGER PRIMARY KEY,
    file_path  TEXT NOT NULL,
    start_byte INTEGER NOT NULL,
    end_byte   INTEGER NOT NULL,
    section    TEXT,
    file_hash  TEXT NOT NULL,
    text       TEXT NOT NULL,
    text_path  TEXT NOT NULL,
    deleted    INTEGER DEFAULT 0,
    created_at REAL
);
CREATE INDEX IF NOT EXISTS chunks_file ON chunks(file_path);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""

CONTEXT_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS context (chunk_id INTEGER PRIMARY KEY, date TEXT, session TEXT, prev_id INTEGER)",
    "CREATE INDEX IF NOT EXISTS context_session ON context(session)")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class ChunkStore:
    def __init__(self, db_path, source_root="."):
        self.db_path = str(db_path)
        self.root = Path(source_root)
        self.con = sqlite3.connect(self.db_path)
        self.con.executescript(SCHEMA)
        if self._meta("next_id") is None:
            self._set_meta("next_id", "0")
        self.con.commit()

    # ---------------------------------------------------------------- meta
    def _meta(self, key):
        row = self.con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return None if row is None else row[0]

    def _set_meta(self, key, value):
        self.con.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, str(value)))

    @property
    def next_id(self) -> int:
        return int(self._meta("next_id"))

    def rel(self, path) -> str:
        """Path relative to the source root, forward slashes."""
        p = Path(path)
        if p.is_absolute():
            p = p.relative_to(self.root.resolve())
        return p.as_posix()

    # --------------------------------------------------------------- write
    def add_chunk(self, file_path, start_byte, end_byte, section, file_hash, text,
                  text_path=None, chunk_id=None, commit=True, date=None, session=None) -> int:
        """Insert one chunk; returns its chunk_id. chunk_id may be given
        explicitly (benchmarks that must match an existing numbering) but must
        be >= next_id, so ids are never reused. date (text, as the reranker
        should read it) and session are optional; only a chunk with a session
        gets a previous turn."""
        nid = self.next_id
        if chunk_id is None:
            chunk_id = nid
        elif chunk_id < nid:
            raise ValueError(f"chunk_id {chunk_id} < next free id {nid}: ids are never reused")
        self.con.execute(
            f"INSERT INTO chunks ({', '.join(COLUMNS)}) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (int(chunk_id), file_path, int(start_byte), int(end_byte), section, file_hash, text,
             text_path or file_path, 0, time.time()))
        if date is not None or session is not None:
            self._add_context(int(chunk_id), file_path, date, session)
        self._set_meta("next_id", int(chunk_id) + 1)
        if commit:
            self.con.commit()
        return int(chunk_id)

    def _add_context(self, chunk_id, file_path, date, session):
        for sql in CONTEXT_SCHEMA:
            self.con.execute(sql)
        prev = self.con.execute(                              # CROSS JOIN: walk back through the session
            "SELECT c.chunk_id FROM context x CROSS JOIN chunks c ON c.chunk_id = x.chunk_id "
            "WHERE x.session=? AND c.file_path=? AND c.deleted=0 ORDER BY x.chunk_id DESC LIMIT 1",
            (session, file_path)).fetchone()                  # session None matches nothing
        self.con.execute("INSERT INTO context (chunk_id, date, session, prev_id) VALUES (?,?,?,?)",
                         (chunk_id, date, session, prev and prev[0]))

    def add_many(self, rows):
        """rows: iterable of dicts with add_chunk's arguments. One transaction."""
        ids = [self.add_chunk(commit=False, **r) for r in rows]
        self.con.commit()
        return ids

    def mark_deleted(self, file_path) -> list[int]:
        """Mark every live chunk of a file deleted; returns their ids."""
        ids = [r[0] for r in self.con.execute(
            "SELECT chunk_id FROM chunks WHERE file_path=? AND deleted=0", (file_path,))]
        self.con.execute("UPDATE chunks SET deleted=1 WHERE file_path=?", (file_path,))
        self.con.commit()
        return ids

    def file_state(self, file_path):
        """Hash of the live chunks of a file, or None if it has none."""
        row = self.con.execute("SELECT file_hash FROM chunks WHERE file_path=? AND deleted=0 LIMIT 1",
                               (file_path,)).fetchone()
        return None if row is None else row[0]

    # ---------------------------------------------------------------- read
    def get(self, chunk_ids) -> list[dict]:
        """Rows for the given ids, in the order asked (missing ids skipped)."""
        ids = [int(c) for c in chunk_ids]
        out = {}
        for start in range(0, len(ids), 900):                 # SQLite variable limit
            part = ids[start:start + 900]
            q = f"SELECT {', '.join(COLUMNS)} FROM chunks WHERE chunk_id IN ({','.join('?' * len(part))})"
            for row in self.con.execute(q, part):
                out[row[0]] = dict(zip(COLUMNS, row))
        return [out[c] for c in ids if c in out]

    def context(self, chunk_ids) -> dict:
        """{chunk_id: (date, text of the previous turn)}; None for what is
        missing, also when the previous turn was deleted."""
        out = {int(c): (None, None) for c in chunk_ids}
        if self.con.execute("SELECT 1 FROM sqlite_master WHERE name='context'").fetchone() is None:
            return out                                        # no chunk here ever had a date or session
        ids = list(out)
        for start in range(0, len(ids), 900):
            part = ids[start:start + 900]
            for c, date, prev in self.con.execute(
                    "SELECT x.chunk_id, x.date, p.text FROM context x LEFT JOIN chunks p "
                    f"ON p.chunk_id = x.prev_id AND p.deleted=0 WHERE x.chunk_id IN ({','.join('?' * len(part))})", part):
                out[c] = (date, prev)
        return out

    def iter_live(self):
        for row in self.con.execute(f"SELECT {', '.join(COLUMNS)} FROM chunks WHERE deleted=0 "
                                    "ORDER BY chunk_id"):
            yield dict(zip(COLUMNS, row))

    def deleted_ids(self) -> list[int]:
        return [r[0] for r in self.con.execute("SELECT chunk_id FROM chunks WHERE deleted=1")]

    def __len__(self):
        return self.con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def read_source(self, chunk_id) -> str:
        """The chunk's text read from disk through its byte range. Verifies
        the source file's hash and warns if the file changed since ingest."""
        row = self.get([chunk_id])
        if not row:
            raise KeyError(chunk_id)
        row = row[0]
        src = self.root / row["file_path"]
        if src.exists() and sha256_file(src) != row["file_hash"]:
            warnings.warn(f"{row['file_path']} changed since chunk {chunk_id} was stored; "
                          "the byte range may be stale (re-ingest the file)")
        with open(self.root / row["text_path"], "rb") as f:
            f.seek(row["start_byte"])
            data = f.read(row["end_byte"] - row["start_byte"])
        return data.decode("utf-8")

    def close(self):
        self.con.close()


# ------------------------------------------------------------- chunking
def paragraph_chunks(text: str, max_chars=1500):
    """Split UTF-8 text into paragraph chunks (blank-line separated), merging
    short paragraphs up to max_chars. Yields (start_byte, end_byte, section,
    chunk_text) with byte offsets into text.encode('utf-8'). The section is
    the most recent Markdown heading, if any."""
    import re
    data = text.encode("utf-8")
    section = ""
    cur_start = cur_end = None
    cur_section = ""
    for m in re.finditer(rb"[^\n](?:.|\n(?!\s*\n))*", data):   # paragraphs
        s, e = m.start(), m.end()
        para = data[s:e].decode("utf-8")
        head = re.match(r"#{1,6}\s+(.*)", para)
        if head:
            section = head.group(1).strip()
        if cur_start is not None and (e - cur_start > max_chars or head):
            yield cur_start, cur_end, cur_section, data[cur_start:cur_end].decode("utf-8")
            cur_start = None
        if cur_start is None:
            cur_start, cur_section = s, section
        cur_end = e
    if cur_start is not None:
        yield cur_start, cur_end, cur_section, data[cur_start:cur_end].decode("utf-8")


def contiguous_chunks(text: str, max_chars=1500):
    """Chunks that tile the whole text with no gaps: each chunk ends where the
    next begins (paragraph separators belong to the preceding chunk). Splits
    after a blank line once a chunk exceeds max_chars bytes."""
    import re
    data = text.encode("utf-8")
    cuts = [m.end() for m in re.finditer(rb"\n[ \t\r]*\n[\r\n]*", data)]     # LF or CRLF
    start, out = 0, []
    for c in cuts + [len(data)]:
        if c - start >= max_chars or c == len(data):
            if c > start:
                out.append((start, c, "", data[start:c].decode("utf-8")))
            start = c
    return out


def extract_text(path) -> str | None:
    """Plain text of a binary document, or None for plain-text files."""
    ext = os.path.splitext(str(path))[1].lower()
    if ext == ".pdf":
        from pypdf import PdfReader                      # optional dependency
        return "\n\n".join(p.extract_text() or "" for p in PdfReader(str(path)).pages)
    if ext == ".docx":
        import docx                                      # optional: python-docx
        return "\n\n".join(p.text for p in docx.Document(str(path)).paragraphs)
    return None
