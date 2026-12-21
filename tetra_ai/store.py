"""会話と記憶の保存。すべてこのPCの中のSQLiteに置く。

声とチャットの両方から同じファイルを使うので、どちらで話しても続きになる。
リポジトリの外（~/.local/share/tetra）に置き、間違ってGitHubに上がらないようにする。
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

DEFAULT_FOLDER = Path.home() / ".local" / "share" / "tetra"

SCHEMA = """
CREATE TABLE IF NOT EXISTS turns(          -- 会話の1往復
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created TEXT NOT NULL,
  channel TEXT NOT NULL,                   -- voice: 声 / chat: チャット
  question TEXT NOT NULL,
  reply TEXT NOT NULL,
  messages TEXT NOT NULL);                 -- ツールの記録も含めたやり取り（JSON）
CREATE TABLE IF NOT EXISTS records(        -- 行動の記録と、本人の言葉。混ぜずに side で分ける
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  side TEXT NOT NULL CHECK(side IN ('action','word')),
  day TEXT NOT NULL,
  topic TEXT NOT NULL,
  text TEXT NOT NULL,
  quote TEXT NOT NULL DEFAULT '',          -- 根拠にした、本人の元の文
  source TEXT NOT NULL,                    -- talk / gmail / calendar
  kind TEXT NOT NULL,                      -- 行動: したこと・予定・予約・案内 / 言葉: 本人の言葉
  turn_id INTEGER REFERENCES turns(id) ON DELETE CASCADE,
  external_id TEXT UNIQUE,                 -- メールや予定を2回取り込まないための番号
  checked INTEGER NOT NULL DEFAULT 0,      -- 反対側の記録と比べ終わったか
  removed INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS cards(          -- 本人に確かめたいこと
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created TEXT NOT NULL,
  topic TEXT NOT NULL,
  title TEXT NOT NULL,
  gap INTEGER NOT NULL,                    -- 1: ずれの可能性 / 0: 材料不足
  hypothesis TEXT NOT NULL,                -- 行動からの仮説
  word TEXT NOT NULL,                      -- 本人が話した思い
  difference TEXT NOT NULL,                -- ずれて見える点、または足りない材料
  question TEXT NOT NULL,
  options TEXT NOT NULL,                   -- 選択肢（JSON）
  told INTEGER NOT NULL DEFAULT 0,         -- 声で知らせたか
  removed INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS card_records(
  card_id INTEGER NOT NULL REFERENCES cards(id) ON DELETE CASCADE,
  record_id INTEGER NOT NULL REFERENCES records(id) ON DELETE CASCADE,
  PRIMARY KEY(card_id, record_id));
CREATE TABLE IF NOT EXISTS answers(        -- 本人の答え。変えても、前の答えは消さない
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  card_id INTEGER NOT NULL REFERENCES cards(id) ON DELETE CASCADE,
  created TEXT NOT NULL,
  kind TEXT NOT NULL CHECK(kind IN ('chosen','same','none','unknown')),
  question TEXT NOT NULL,
  choices TEXT NOT NULL,                   -- 選んだもの（JSON）
  note TEXT NOT NULL,
  active INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS suggestions(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  card_id INTEGER NOT NULL REFERENCES cards(id) ON DELETE CASCADE,
  answer_id INTEGER REFERENCES answers(id) ON DELETE CASCADE,  -- NULL: 答える前の、仮説に基づく案
  title TEXT NOT NULL,
  reason TEXT NOT NULL,
  picked INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Store:
    def __init__(self, folder: str | Path = "") -> None:
        self.folder = Path(folder).expanduser() if folder else DEFAULT_FOLDER
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = self.folder / "tetra.db"
        with self.connect() as db:
            db.executescript(SCHEMA)
        os.chmod(self.path, 0o600)  # 本人のユーザーだけが読める

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """声とチャットは別のスレッドで動くので、使うたびに開いて閉じる。"""
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def rows(self, sql: str, *values: Any) -> list[dict[str, Any]]:
        with self.connect() as db:
            return [dict(r) for r in db.execute(sql, values)]

    def run(self, sql: str, *values: Any) -> int:
        """書き込む。追加した行の番号を返す。"""
        with self.connect() as db:
            return db.execute(sql, values).lastrowid or 0

    # ------------------------------------------------------------ 会話

    def add_turn(self, channel: str, question: str, reply: str, messages: list[dict[str, Any]]) -> int:
        return self.run(
            "INSERT INTO turns(created,channel,question,reply,messages) VALUES(?,?,?,?,?)",
            now(), channel, question, reply, json.dumps(messages, ensure_ascii=False),
        )

    def recent_history(self, count: int, hours: float) -> list[list[dict[str, Any]]]:
        """続きとして扱う会話。時間がたった話は、別の話とみなして渡さない。"""
        since = (datetime.now() - timedelta(hours=hours)).isoformat(timespec="seconds")
        found = self.rows(
            "SELECT messages FROM turns WHERE created>=? ORDER BY id DESC LIMIT ?", since, count
        )
        return [json.loads(r["messages"]) for r in reversed(found)]

    def turns(self, after: int = 0, limit: int = 60) -> list[dict[str, Any]]:
        """画面に出す会話。"""
        return self.rows(
            """SELECT id,created,channel,question,reply FROM turns WHERE id>?
               ORDER BY id DESC LIMIT ?""", after, limit,
        )[::-1]

    def forget_last_turn(self) -> bool:
        """直前の会話と、そこから覚えたことを消す。それを使ったカードも消す。"""
        with self.connect() as db:
            last = db.execute("SELECT MAX(id) AS id FROM turns").fetchone()["id"]
            if last is None:
                return False
            for record in db.execute("SELECT id FROM records WHERE turn_id=?", (last,)).fetchall():
                self._check_again(db, record["id"])
            db.execute(
                """DELETE FROM cards WHERE id IN (SELECT card_id FROM card_records
                   JOIN records ON records.id=record_id WHERE turn_id=?)""", (last,)
            )
            db.execute("DELETE FROM turns WHERE id=?", (last,))
            return True

    # ------------------------------------------------------------ 行動と言葉

    def add_record(self, side: str, text: str, *, topic: str, kind: str, day: str = "", quote: str = "",
                   source: str = "talk", turn_id: int | None = None, external_id: str | None = None) -> int | None:
        """覚える。同じ日の同じ内容と、取り込み済みのメールや予定は、2回覚えない。"""
        day = day or date.today().isoformat()
        with self.connect() as db:
            if external_id:
                same = db.execute("SELECT 1 FROM records WHERE external_id=?", (external_id,))
            else:
                same = db.execute(
                    "SELECT 1 FROM records WHERE side=? AND text=? AND (day=? OR side='word') AND removed=0",
                    (side, text, day),
                )
            if same.fetchone():
                return None
            return db.execute(
                """INSERT INTO records(side,day,topic,text,quote,source,kind,turn_id,external_id)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                (side, day, topic, text, quote, source, kind, turn_id, external_id),
            ).lastrowid

    def records(self, side: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        return self.rows(
            """SELECT * FROM records WHERE removed=0 AND (? IS NULL OR side=?)
               ORDER BY day DESC, id DESC LIMIT ?""", side, side, limit,
        )

    def unchecked_records(self) -> list[dict[str, Any]]:
        """まだ比べていない記録。"""
        return self.rows("SELECT * FROM records WHERE removed=0 AND checked=0 ORDER BY day DESC, id DESC")

    def mark_checked(self, record_id: int) -> None:
        self.run("UPDATE records SET checked=1 WHERE id=?", record_id)

    def drop_one_sided(self, record_ids: list[int]) -> None:
        """材料がそろったら、同じ記録の、まだ答えていない「材料不足」のカードは外す。"""
        marks = ",".join("?" * len(record_ids))
        self.run(
            f"""UPDATE cards SET removed=1 WHERE gap=0
                AND id IN (SELECT card_id FROM card_records WHERE record_id IN ({marks}))
                AND id NOT IN (SELECT card_id FROM answers WHERE active=1)""", *record_ids,
        )

    @staticmethod
    def _check_again(db: sqlite3.Connection, record_id: int) -> None:
        """この記録と比べていた、残るほうの記録は、次の見直しでもう一度確かめる。"""
        db.execute(
            """UPDATE records SET checked=0 WHERE id<>? AND id IN (SELECT record_id FROM card_records WHERE card_id IN
               (SELECT card_id FROM card_records JOIN cards ON cards.id=card_id WHERE record_id=? AND cards.removed=0))""",
            (record_id, record_id),
        )

    def remove_record(self, record_id: int) -> None:
        """記録を外す。それを根拠にしたカードも、根拠がなくなるので外す。"""
        with self.connect() as db:
            self._check_again(db, record_id)
            db.execute("UPDATE records SET removed=1 WHERE id=?", (record_id,))
            db.execute(
                "UPDATE cards SET removed=1 WHERE id IN (SELECT card_id FROM card_records WHERE record_id=?)",
                (record_id,),
            )

    # ------------------------------------------------------------ 確かめたいこと

    def add_card(self, card: dict[str, Any], record_ids: list[int]) -> int:
        with self.connect() as db:
            card_id = db.execute(
                """INSERT INTO cards(created,topic,title,gap,hypothesis,word,difference,question,options)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                (now(), card["topic"], card["title"], int(card["gap"]), card["hypothesis"], card["word"],
                 card["difference"], card["question"], json.dumps(card["options"], ensure_ascii=False)),
            ).lastrowid
            db.executemany("INSERT INTO card_records VALUES(?,?)", [(card_id, r) for r in record_ids])
        return card_id

    def cards(self, card_id: int | None = None) -> list[dict[str, Any]]:
        """カードに、根拠・今の答え・見せてよい提案を付けて返す。新しい順。"""
        found = self.rows(
            "SELECT * FROM cards WHERE removed=0 AND (? IS NULL OR id=?) ORDER BY id DESC", card_id, card_id
        )
        for card in found:
            card["options"] = json.loads(card["options"])
            card["records"] = self.rows(
                """SELECT r.* FROM records r JOIN card_records ON record_id=r.id
                   WHERE card_id=? AND r.removed=0 ORDER BY side, day""", card["id"],
            )
            answers = self.rows("SELECT * FROM answers WHERE card_id=? AND active=1", card["id"])
            card["answer"] = {**answers[0], "choices": json.loads(answers[0]["choices"])} if answers else None
            card["suggestions"] = self.visible_suggestions(card)
        return found

    def card(self, card_id: int) -> dict[str, Any] | None:
        return next(iter(self.cards(card_id)), None)

    def visible_suggestions(self, card: dict[str, Any]) -> list[dict[str, Any]]:
        """答えがあれば、その答えから作った案だけを見せる。答えと合わない古い案は隠す（消さない）。"""
        answer = card["answer"]
        if answer and answer["kind"] != "unknown":
            return self.rows(
                "SELECT id,title,reason,picked FROM suggestions WHERE card_id=? AND answer_id=? ORDER BY id",
                card["id"], answer["id"],
            )
        return self.rows(
            "SELECT id,title,reason,picked FROM suggestions WHERE card_id=? AND answer_id IS NULL ORDER BY id",
            card["id"],
        )

    def add_answer(self, card: dict[str, Any], kind: str, choices: list[str], note: str) -> int:
        with self.connect() as db:
            db.execute("UPDATE answers SET active=0 WHERE card_id=?", (card["id"],))
            return db.execute(
                "INSERT INTO answers(card_id,created,kind,question,choices,note) VALUES(?,?,?,?,?,?)",
                (card["id"], now(), kind, card["question"], json.dumps(choices, ensure_ascii=False), note),
            ).lastrowid

    def release_answer(self, card_id: int) -> None:
        """答えを取り消す。答える前の提案に戻る。"""
        self.run("UPDATE answers SET active=0 WHERE card_id=?", card_id)

    def set_suggestions(self, card_id: int, answer_id: int | None, items: list[dict[str, str]]) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM suggestions WHERE card_id=? AND answer_id IS ?", (card_id, answer_id))
            db.executemany(
                "INSERT INTO suggestions(card_id,answer_id,title,reason) VALUES(?,?,?,?)",
                [(card_id, answer_id, s["title"], s["reason"]) for s in items],
            )

    def pick_suggestion(self, suggestion_id: int) -> None:
        """選ぶ。もう一度押すと外れる。"""
        self.run("UPDATE suggestions SET picked=1-picked WHERE id=?", suggestion_id)

    # ------------------------------------------------------------ 設定

    def get(self, key: str, default: str = "") -> str:
        found = self.rows("SELECT value FROM settings WHERE key=?", key)
        return found[0]["value"] if found else default

    def set(self, key: str, value: str) -> None:
        self.run("INSERT OR REPLACE INTO settings VALUES(?,?)", key, value)
