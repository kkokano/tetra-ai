"""LLMから呼び出すツール群。APIキーの取得が不要なサービスだけを使う。

どのツールも例外を投げず、結果またはエラーの説明を文字列で返す。
"""

from __future__ import annotations

import ast
import ipaddress
import operator
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from html import unescape
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, urlsplit

import requests
import urllib3.util.connection

from .config import ToolsConfig

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) voice-assistant/0.1"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DUCKDUCKGO_URL = "https://html.duckduckgo.com/html/"
SPORTSDB_URL = "https://www.thesportsdb.com/api/v1/json"

# 検索結果のうち中身まで読むページの数と、1ページあたりの時間・大きさ・抜き出す文字数
PAGES_TO_READ = 4
PAGE_TIMEOUT = 4.0
PAGE_MAX_BYTES = 1_500_000
PASSAGE_LENGTH = 600

WEEKDAYS = "月火水木金土日"

# WMO天気コード（Open-Meteoのドキュメントに準拠）
WEATHER_CODES = {
    0: "快晴", 1: "おおむね晴れ", 2: "晴れ時々くもり", 3: "くもり",
    45: "霧", 48: "着氷性の霧",
    51: "弱い霧雨", 53: "霧雨", 55: "強い霧雨", 56: "弱い着氷性の霧雨", 57: "着氷性の霧雨",
    61: "弱い雨", 63: "雨", 65: "強い雨", 66: "弱い着氷性の雨", 67: "着氷性の雨",
    71: "弱い雪", 73: "雪", 75: "強い雪", 77: "霧雪",
    80: "弱いにわか雨", 81: "にわか雨", 82: "激しいにわか雨",
    85: "弱いにわか雪", 86: "強いにわか雪",
    95: "雷雨", 96: "ひょうを伴う雷雨", 99: "激しいひょうを伴う雷雨",
}  # fmt: skip


# IPv4だけを使う。WSLでは、IPv6のアドレスがない相手（天気のAPIなど）を調べると、
# 来ない返事を5〜15秒待ってしまうため
urllib3.util.connection.HAS_IPV6 = False

# 接続を使い回して、質問のたびにつなぎ直す時間をなくす
_session = requests.Session()


def _get(url: str, timeout: float, params: dict[str, Any] | None = None) -> requests.Response:
    response = _session.get(
        url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT}
    )
    response.raise_for_status()
    return response


def _clean(text: str | None) -> str:
    """HTMLタグと余分な空白を取り除く。"""
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", "", text or ""))).strip()


def _format_date(day: date) -> str:
    return f"{day.month}月{day.day}日({WEEKDAYS[day.weekday()]})"


# ---------------------------------------------------------------- 現在日時


def get_current_datetime() -> str:
    now = datetime.now()
    return f"現在は{now.year}年{_format_date(now)} {now.hour}時{now.minute}分です。"


def get_date_info(text: str) -> str:
    """日付の曜日と、今日から何日あるかを返す。モデルは日付の計算をよく間違えるので、ここで数える。"""
    today = date.today()
    text = unicodedata.normalize("NFKC", text)
    if relative := re.search(r"(\d+)\s*(日|週間?)\s*(後|前)", text):
        count = int(relative[1]) * (7 if relative[2].startswith("週") else 1)
        text = (today + timedelta(days=min(count, 36500) * (1 if relative[3] == "後" else -1))).isoformat()
    numbers = [int(n) for n in re.findall(r"\d+", text)]
    try:
        if len(numbers) >= 3:
            day = date(*numbers[:3])
        else:  # 年がなければ、次に来るその日とみなす
            month, number = numbers
            day = date(today.year, month, number)
            if day < today:
                day = date(today.year + 1, month, number)
    except (ValueError, TypeError):
        return f"「{text}」は日付として読めませんでした。2026-12-25 のような形で指定してください。"
    days = (day - today).days
    distance = "今日です" if days == 0 else f"今日から{days}日後です" if days > 0 else f"今日から{-days}日前です"
    text = f"{day.year}年{_format_date(day)}は、{WEEKDAYS[day.weekday()]}曜日で、{distance}。"
    if days < 0 and (day.month, day.day) != (2, 29):
        # 「バレンタインまであと何日？」で、モデルがもう過ぎた今年の日付を渡してくることがある
        coming = day.replace(year=today.year)
        coming = coming if coming >= today else day.replace(year=today.year + 1)
        text += f"次の{_format_date(coming)}は{coming.year}年で、今日から{(coming - today).days}日後です。"
    return text


# ---------------------------------------------------------------- 計算

_OPERATORS: dict[type, Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _evaluate(node: ast.AST) -> float:
    """数と四則演算とべき乗だけを計算する。それ以外（関数や変数）は受け付けない。"""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.BinOp):
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(left) <= 1e6 and abs(right) <= 100:
            return left**right
        if type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](left, right)
    raise ValueError("計算できない式")


def calculate(expression: str) -> str:
    plain = unicodedata.normalize("NFKC", expression).translate(str.maketrans("×÷−^", "*/-\0", ","))
    plain = plain.replace("\0", "**").strip()
    try:
        value = _evaluate(ast.parse(plain, mode="eval").body)
        if isinstance(value, complex):
            raise ValueError("実数にならない")
        result = f"{value:,}" if isinstance(value, int) else f"{value:,.10g}"
    except ZeroDivisionError:
        return "0で割ることはできません。"
    except (SyntaxError, ValueError, TypeError, OverflowError, RecursionError, MemoryError):
        return f"「{expression}」は計算できませんでした。数と + - * / ** ( ) だけの式にしてください。"
    return f"{expression} = {result}"


# ---------------------------------------------------------------- 天気


def _weather_summary(days: list[str], daily: dict[str, Any]) -> str:
    """一番寒い日などを先に出しておく。モデルに7日分を見比べさせると、よく間違える。"""
    low, high = daily["temperature_2m_min"], daily["temperature_2m_max"]
    coldest, hottest = low.index(min(low)), high.index(max(high))
    return (
        f"7日間で最も寒いのは{days[coldest]}の最低{low[coldest]}度、"
        f"最も暖かいのは{days[hottest]}の最高{high[hottest]}度"
    )


def _location_candidates(location: str) -> list[str]:
    """地名検索に使う候補を作る。

    Open-Meteoの地名検索は「東京」「大阪」では見つからず「東京都」「大阪市」なら見つかる、
    「渋谷区」では見つからず「渋谷」なら見つかる、という癖があるため両方を試す。
    """
    if re.fullmatch(r"[\x00-\x7F]+|[ァ-ヶー・＝]+", location):
        return [location]  # ローマ字・カタカナ（海外の都市など）
    stem = re.sub(r"(?<=.)[都府県市区町村]$", "", location)
    return list(dict.fromkeys([location, stem, stem + "市", stem + "都"]))


@lru_cache(maxsize=64)  # 地名の場所は変わらないので、2回目からは調べ直さない
def _find_location(location: str, timeout: float) -> dict[str, Any] | None:
    """候補のうち最も人口の多い場所を返す（「横浜」で青森県の横浜町を選ばないため）。"""
    results: list[dict[str, Any]] = []
    for name in _location_candidates(location):
        data = _get(
            GEOCODING_URL,
            timeout,
            {"name": name, "count": 5, "language": "ja", "format": "json"},
        ).json()
        results.extend(data.get("results") or [])
    return max(results, key=lambda r: r.get("population") or 0, default=None)


def get_weather(location: str, timeout: float = 10.0) -> str:
    try:
        place = _find_location(location.strip(), timeout)
        if place is None:
            return f"「{location}」という場所が見つかりませんでした。市区町村名で言い直すと見つかることがあります。"
        data = _get(
            FORECAST_URL,
            timeout,
            {
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                "precipitation_probability_max",
                "timezone": "auto",
                "forecast_days": 7,
            },
        ).json()

        area = place.get("admin1") or place.get("country") or ""
        now = data["current"]
        lines = [
            f"{place['name']}（{area}）の天気",
            f"現在: {WEATHER_CODES.get(now['weather_code'], '不明')}、"
            f"気温{now['temperature_2m']}度、体感{now['apparent_temperature']}度、"
            f"湿度{now['relative_humidity_2m']}%",
        ]
        daily = data["daily"]
        labels = ["今日", "明日", "あさって"]
        for i, day in enumerate(daily["time"]):
            label = labels[i] + " " if i < len(labels) else ""
            rain = daily["precipitation_probability_max"][i]
            rain_text = f"、降水確率{rain}%" if rain is not None else ""
            lines.append(
                f"{label}{_format_date(datetime.fromisoformat(day))}: "
                f"{WEATHER_CODES.get(daily['weather_code'][i], '不明')}、"
                f"最高{daily['temperature_2m_max'][i]}度、最低{daily['temperature_2m_min'][i]}度"
                f"{rain_text}"
            )
        dates = [_format_date(datetime.fromisoformat(day)) for day in daily["time"]]
        lines.append(_weather_summary(dates, daily))
        return "\n".join(lines)
    except requests.RequestException:
        return "天気情報のサービスに接続できませんでした。"
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return "天気情報を読み取れませんでした。"


# ---------------------------------------------------------------- ニュース


def parse_rss(xml_data: bytes | str) -> list[dict[str, str]]:
    """RSS 2.0 のitemを取り出す。"""
    items = []
    for item in ET.fromstring(xml_data).iter("item"):
        title = _clean(item.findtext("title"))
        if title:
            items.append({"title": title, "description": _clean(item.findtext("description"))})
    return items


def get_news(feeds: list[str], count: int = 5, timeout: float = 10.0) -> str:
    lines: list[str] = []
    for url in feeds:
        try:
            # 文字コードはXML宣言に従わせるため、bytesのまま渡す
            items = parse_rss(_get(url, timeout).content)
        except (requests.RequestException, ET.ParseError, ValueError, LookupError):
            continue  # 取れないフィードは飛ばす
        for item in items[:count]:
            detail = f": {item['description'][:120]}" if item["description"] else ""
            lines.append(f"- {item['title']}{detail}")
    if not lines:
        return "ニュースを取得できませんでした。"
    return "最新ニュース\n" + "\n".join(lines)


# ---------------------------------------------------------------- Web検索


class _DuckDuckGoParser(HTMLParser):
    """DuckDuckGoのHTML版から、タイトル・URL・要約を取り出す。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._field: str | None = None
        self._tag = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        if "result__a" in classes:
            self.results.append(
                {"title": "", "url": self._real_url(attributes.get("href") or ""), "snippet": ""}
            )
            self._field, self._tag = "title", tag
        elif "result__snippet" in classes and self.results:
            self._field, self._tag = "snippet", tag

    def handle_endtag(self, tag: str) -> None:
        if self._field and tag == self._tag:
            self._field = None

    def handle_data(self, data: str) -> None:
        if self._field:
            self.results[-1][self._field] += data

    @staticmethod
    def _real_url(href: str) -> str:
        """リダイレクト用URL（/l/?uddg=...）から本来のURLを取り出す。"""
        return parse_qs(urlsplit(href).query).get("uddg", [href])[0]


def parse_duckduckgo(html: str) -> list[dict[str, str]]:
    parser = _DuckDuckGoParser()
    parser.feed(html)
    parser.close()
    results = []
    for r in parser.results:
        if "duckduckgo.com/y.js" in r["url"]:  # 広告
            continue
        results.append({"title": _clean(r["title"]), "url": r["url"], "snippet": _clean(r["snippet"])})
    return results


class _TextParser(HTMLParser):
    """ページから、画面に出る文章だけを段落ごとに取り出す。"""

    _SKIP = {"script", "style", "noscript", "svg", "nav", "header", "footer", "form", "template", "iframe"}
    _INLINE = {"a", "b", "strong", "em", "i", "span", "small", "time", "sup", "sub", "mark", "font", "abbr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[str] = [""]
        self._skipping: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skipping.append(tag)
        elif tag in self._INLINE or tag in ("td", "th"):
            self.blocks[-1] += " "
        else:
            self.blocks.append("")

    def handle_endtag(self, tag: str) -> None:
        if self._skipping:
            if tag in self._skipping:
                del self._skipping[self._skipping.index(tag) :]
        elif tag not in self._INLINE and tag not in ("td", "th"):
            self.blocks.append("")

    def handle_data(self, data: str) -> None:
        if not self._skipping:
            self.blocks[-1] += data


def _terms(text: str) -> set[str]:
    """文章どうしの近さを測る手がかり。英数字は単語、日本語は2文字ずつに分ける。"""
    text = unicodedata.normalize("NFKC", text).lower()
    words = set(re.findall(r"[a-z0-9]{2,}", text))
    for run in re.findall(r"[ぁ-んァ-ヶー一-龠々]+", text):
        words |= {run[i : i + 2] for i in range(len(run) - 1)}
    return words


def extract_passage(html: str, query: str, length: int = PASSAGE_LENGTH) -> str:
    """ページの本文から、検索キーワードに一番近いひと続きの部分を抜き出す。"""
    parser = _TextParser()
    parser.feed(html)
    parser.close()
    blocks = [b for b in (re.sub(r"\s+", " ", b).strip() for b in parser.blocks) if b]
    wanted = _terms(query)
    best, best_score = "", 0.0
    for start in range(len(blocks)):
        passage = ""
        for block in blocks[start:]:
            passage += (" / " if passage else "") + block
            if len(passage) >= length:
                break
        passage = passage[:length]
        # 数字（スコア、日付、金額）を含む所を少し優先する
        score = len(wanted & _terms(passage)) + min(len(re.findall(r"\d+", passage)), 10) * 0.1
        if score > best_score:
            best, best_score = passage, score
    return best if best_score >= 1 else ""


def _is_public_url(url: str) -> bool:
    """検索結果に紛れた、このPCや家庭内の機器へのURLを開かないようにする。"""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.scheme not in ("http", "https") or "." not in host:
        return False
    try:
        return ipaddress.ip_address(host).is_global
    except ValueError:
        return not host.endswith((".local", ".localhost", ".internal"))


def _read_page(url: str, query: str) -> str:
    """ページを読んで、キーワードに近い部分を返す。読めなければ空文字。"""
    if not _is_public_url(url):
        return ""
    try:
        with requests.get(
            url, timeout=PAGE_TIMEOUT, headers={"User-Agent": USER_AGENT, "Accept-Language": "ja,en;q=0.5"}, stream=True
        ) as response:
            if response.status_code != 200 or "html" not in response.headers.get("Content-Type", ""):
                return ""
            body = response.raw.read(PAGE_MAX_BYTES, decode_content=True)
            declared = re.search(rb"charset=[\"']?([\w-]+)", body[:4096])
            encoding = declared.group(1).decode() if declared else "utf-8"
        return extract_passage(body.decode(encoding, errors="replace"), query)
    except (requests.RequestException, urllib3.exceptions.HTTPError, LookupError, ValueError, AssertionError, OSError):
        return ""


def _read_pages(urls: list[str], query: str) -> dict[str, str]:
    """複数のページを同時に読む。遅いページは待たずに、読めた分だけを返す。"""
    pool = ThreadPoolExecutor(max_workers=max(len(urls), 1))
    jobs = {pool.submit(_read_page, url, query): url for url in urls}
    done, _late = wait(jobs, timeout=PAGE_TIMEOUT + 1)
    pool.shutdown(wait=False, cancel_futures=True)
    return {jobs[job]: job.result() for job in done}


def web_search(query: str, count: int = 5, timeout: float = 10.0) -> str:
    try:
        response = _get(DUCKDUCKGO_URL, timeout, {"q": query, "kl": "jp-jp"})
        results = parse_duckduckgo(response.text)[:count]
    except requests.RequestException:
        return "Web検索のサービスに接続できませんでした。"
    except (ValueError, AssertionError):
        return "Web検索の結果を読み取れませんでした。"
    if not results:
        # 自動アクセスと判定されると、202と確認画面が返ってくる
        if response.status_code == 202 or "anomaly" in response.text:
            return "Web検索が一時的に制限されています。しばらく待ってから試してください。"
        return f"「{query}」の検索結果は見つかりませんでした。"
    # 見出しと要約だけでは答えが載っていないことが多いので、上位のページは中身も読む
    pages = _read_pages([r["url"] for r in results[:PAGES_TO_READ]], query)
    lines = [f"「{query}」の検索結果"]
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r['title']}（{urlsplit(r['url']).netloc}）\n   {r['snippet']}")
        if pages.get(r["url"]):
            lines.append(f"   本文の抜粋: {pages[r['url']]}")
    return "\n".join(lines)


# ---------------------------------------------------------------- サッカー


def _format_event(event: dict[str, Any]) -> str:
    # strTimestamp はUTC。PCのタイムゾーン（日本なら日本時間）に直す
    try:
        start = datetime.fromisoformat(event["strTimestamp"])
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        local = start.astimezone()
        when = f"{_format_date(local)} {local.hour}時{local.minute:02d}分"
    except (KeyError, TypeError, ValueError):
        when = event.get("dateEvent") or "日時不明"
    home, away = event.get("intHomeScore"), event.get("intAwayScore")
    score = f" 結果 {home}対{away}" if home is not None and away is not None else ""
    return f"{when} {event.get('strEvent', '対戦カード不明')}（{event.get('strLeague') or '大会不明'}）{score}"


def _team_names(team: str) -> list[str]:
    """試合データのサービスで通じそうな書き方を順に返す。「FC Barcelona」では見つからず「Barcelona」なら見つかる。"""
    plain = "".join(c for c in unicodedata.normalize("NFKD", team) if not unicodedata.combining(c))
    short = re.sub(r"\b(FC|CF|AFC|SC|SSC|FK|SV|Football Club|national (football )?team)\b\.?", " ", plain, flags=re.I)
    return list(dict.fromkeys(n for n in (" ".join(t.split()) for t in (team, plain, short)) if n))


def _team_key(name: str) -> str:
    """表記の揺れ（FC、記号、アクセント、&とand）をならした、比べるためのチーム名。"""
    return re.sub(r"[\W_]+|\band\b", "", _team_names(name)[-1].lower().replace("&", " and ")) if name.strip() else ""


def _find_team(base: str, team: str, timeout: float) -> dict[str, Any] | None:
    """名前が一致するチームを返す。一致しなければ、名前の一部が重なるチームで妥協する。

    検索の1件目をそのまま使うと、「Arsenal FC」でルーマニアの「CS Arsenal Tunari」が返ってくる。
    """
    wanted = _team_key(team)
    women = re.search(r"women|ladies|femen|WFC|女子", team, flags=re.I)
    partial = None
    for name in _team_names(team):
        for t in _get(f"{base}/searchteams.php", timeout, {"t": name}).json().get("teams") or []:
            if t.get("strSport") != "Soccer" or (t.get("strGender") == "Female" and not women):
                continue
            official = _team_key(t.get("strTeam") or "")
            others = (t.get("strTeamAlternate") or "").split(",")
            if wanted == official or wanted in map(_team_key, others):
                return t
            if official and (wanted in official or official in wanted):
                partial = partial or t
    return partial


def get_football_matches(team: str, api_key: str = "123", timeout: float = 10.0) -> str:
    hint = f"web_searchで「{team} 試合 日程 結果」を検索してください。"
    base = f"{SPORTSDB_URL}/{api_key}"
    try:
        found = _find_team(base, team, timeout)
        if found is None:
            return f"「{team}」というサッカーチームが見つかりませんでした。英語の正式名で試すか、{hint}"
        params = {"id": found["idTeam"]}
        upcoming = _get(f"{base}/eventsnext.php", timeout, params).json().get("events") or []
        recent = _get(f"{base}/eventslast.php", timeout, params).json().get("results") or []
    except requests.RequestException:
        return f"サッカー情報のサービスから取得できませんでした。{hint}"
    except (KeyError, TypeError, ValueError, AttributeError):
        return f"サッカー情報を読み取れませんでした。{hint}"

    if not upcoming and not recent:
        return f"{found.get('strTeam', team)}の試合情報がありませんでした。{hint}"
    lines = [f"{found.get('strTeam', team)}（{found.get('strLeague') or '所属不明'}）の試合。対戦カードは「ホーム vs アウェイ」の順"]
    lines += [f"次の試合: {_format_event(e)}" for e in upcoming] or ["次の試合: 情報なし"]
    lines += [f"直近の試合: {_format_event(e)}" for e in recent] or ["直近の試合: 情報なし"]
    lines.append(f"注意: 無料APIのため一部の試合が抜けていることがあります。確実に調べるには{hint}")
    return "\n".join(lines)


# ---------------------------------------------------------------- LLMへの公開


def _schema(
    name: str, description: str, properties: dict[str, str] | None = None, required: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Ollamaのtools形式（JSON Schema）を作る。引数はすべて文字列。"""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    key: {"type": "string", "description": text}
                    for key, text in (properties or {}).items()
                },
                "required": list(required),
            },
        },
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    _schema("get_current_datetime", "現在の日付、曜日、時刻を調べる。"),
    _schema(
        "get_date_info",
        "ある日が何曜日か、今日から何日後（何日前）かを調べる。「あと何日？」「何曜日？」と聞かれたら必ず使う。",
        {"date": "調べる日付。YYYY-MM-DD の形（例: 2026-12-25）。「10日後」「2週間前」はその言葉のまま渡す"},
        ("date",),
    ),
    _schema(
        "calculate",
        "計算をする。足し算、かけ算、割引、割り勘、単位の換算など、数を計算するときは暗算せずに必ず使う。",
        {"expression": "計算式。数と + - * / ** ( ) だけを使う。例: 4980 * (1 - 0.3)"},
        ("expression",),
    ),
    _schema(
        "get_weather",
        "指定した場所の現在の天気と、今日から7日間の天気予報を調べる。",
        {"location": "市区町村名。例: 東京、大阪市、ロンドン。場所を言われていなければ省略する（ユーザーの地域になる）。"},
    ),
    _schema("get_news", "最新の主要ニュースの見出しを取得する。"),
    _schema(
        "web_search",
        "インターネットを検索する。最新の出来事や、知らないこと、自信がないことを調べるときに使う。",
        {"query": "検索キーワード。いつのことか言われていない大会や賞は、今年の年を入れて一番最近のものを調べる"},
        ("query",),
    ),
    _schema(
        "get_football_matches",
        "サッカーチームの次の試合と直近の試合結果を調べる。",
        {"team": "チームの英語の正式名。例: Bayern Munich、Arsenal、Urawa Red Diamonds、Japan（日本代表）"},
        ("team",),
    ),
]


def _known_location(location: str, default: str) -> str:
    """「現在地」「〇〇」のような、場所の名前になっていない指定は、ユーザーの地域として扱う。"""
    vague = re.search(r"現在地|今いる|ここ|自宅|ユーザー|地域|不明|[〇○]|current|here", location, flags=re.I)
    return default if vague or not location.strip() else location


class ToolBox:
    """設定を反映したツールの一覧。名前と引数を渡すと実行して文字列を返す。"""

    def __init__(self, config: ToolsConfig) -> None:
        self.schemas = TOOL_SCHEMAS
        timeout = config.timeout_seconds
        self._functions: dict[str, Callable[[dict[str, Any]], str]] = {
            "get_current_datetime": lambda a: get_current_datetime(),
            "get_date_info": lambda a: get_date_info(str(a["date"])),
            "calculate": lambda a: calculate(str(a["expression"])),
            "get_weather": lambda a: get_weather(
                _known_location(str(a.get("location") or ""), config.default_location), timeout
            ),
            "get_news": lambda a: get_news(config.news_feeds, config.news_count, timeout),
            "web_search": lambda a: web_search(str(a["query"]), config.search_count, timeout),
            "get_football_matches": lambda a: get_football_matches(
                str(a["team"]), config.sportsdb_key, timeout
            ),
        }

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        function = self._functions.get(name)
        if function is None:
            return f"「{name}」というツールはありません。"
        try:
            return function(arguments)
        except KeyError as e:
            return f"ツール {name} に必要な引数 {e} がありません。"
        except Exception as e:  # 想定外の失敗でも会話は続ける
            return f"ツール {name} の実行に失敗しました（{type(e).__name__}）。"
