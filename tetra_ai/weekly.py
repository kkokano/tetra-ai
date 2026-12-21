"""毎週日曜の20時に、記録を見直して、確かめたいことを探す。

PCを止めていて時間を過ぎたときは、次に起動したときに1回だけ行う。
"""

from __future__ import annotations

import threading
from datetime import datetime, timedelta
from typing import Any

from .google import Google, GoogleError
from .ollama_client import OllamaError
from .persona import Persona

HOUR = 20
SUNDAY = 6


def last_time(now: datetime) -> datetime:
    """今より前で、一番近い日曜20時。"""
    day = now - timedelta(days=(now.weekday() - SUNDAY) % 7)
    moment = day.replace(hour=HOUR, minute=0, second=0, microsecond=0)
    return moment if moment <= now else moment - timedelta(days=7)


class Review:
    """手動の更新と、毎週の確認。どちらも同じことをする。"""

    def __init__(self, persona: Persona, google: Google) -> None:
        self.persona = persona
        self.google = google
        self.running = False
        self._lock = threading.Lock()
        store = persona.store
        if not store.get("reviewed"):  # 使い始めた日に、いきなり過去の分を始めない
            store.set("reviewed", datetime.now().isoformat(timespec="seconds"))

    def run(self) -> dict[str, Any]:
        """Googleにつないでいれば読み取り、まだ比べていない記録を見直す。"""
        if not self._lock.acquire(blocking=False):
            return {"added": 0, "cards": 0, "problem": "今、更新しています。"}
        self.running = True
        added, made, problem = 0, [], ""
        try:
            if self.google.services:
                try:
                    added = self.google.sync()
                except GoogleError as e:
                    problem = str(e)  # 読み取れなくても、話した内容の見直しは行う
            made = self.persona.review()
            self.persona.store.set("reviewed", datetime.now().isoformat(timespec="seconds"))
        except (OllamaError, ValueError) as e:
            problem = str(e)
        finally:
            self.running = False
            self._lock.release()
        return {"added": added, "cards": len(made), "problem": problem}

    def due(self, now: datetime | None = None) -> bool:
        now = now or datetime.now()
        return self.persona.store.get("reviewed") < last_time(now).isoformat(timespec="seconds")

    def watch(self, stop: threading.Event) -> None:
        """1分ごとに時刻を見て、時間が来たら見直す。失敗したら1時間後にやり直す。"""
        while not stop.wait(60):
            if self.due() and self.run()["problem"] and stop.wait(3600):
                return
