"""テスト共通の部品。"""

import json as jsonlib

import requests


class FakeResponse:
    """requests.Response の代わり。"""

    def __init__(self, json=None, text="", status_code=200):
        self._json = json
        self.text = text or (jsonlib.dumps(json) if json is not None else "")
        self.content = self.text.encode("utf-8")
        self.status_code = status_code

    def json(self):
        if self._json is None:
            raise ValueError("JSONではありません")
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))
