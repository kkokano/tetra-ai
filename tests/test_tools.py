import unittest
from datetime import date
from unittest.mock import patch

import requests

from tests.helpers import FakeResponse
from voice_assistant import tools
from voice_assistant.config import ToolsConfig

RSS = """<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0"><channel><title>テスト局</title>
<item><title>見出し1</title><description>&lt;b&gt;本文1&lt;/b&gt;</description></item>
<item><title>見出し2</title></item>
<item><title>見出し3</title></item>
</channel></rss>"""

DDG = """
<div class="result results_links result--ad">
  <a class="result__a" href="https://duckduckgo.com/y.js?ad_domain=example.com">広告</a>
  <a class="result__snippet" href="#">広告文</a>
</div>
<div class="result results_links">
  <h2><a rel="nofollow" class="result__a"
    href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Ffuji%3Fa%3D1&amp;rut=abc">富士山の<b>標高</b></a></h2>
  <a class="result__snippet" href="#">富士山は<b>3776</b>m &amp; 日本一</a>
</div>"""

FORECAST = {
    "current": {
        "temperature_2m": 5.8,
        "apparent_temperature": 3.4,
        "relative_humidity_2m": 83,
        "weather_code": 1,
    },
    "daily": {
        "time": ["2026-12-20", "2026-12-21"],
        "weather_code": [63, 999],
        "temperature_2m_max": [6.3, 4.4],
        "temperature_2m_min": [0.6, 1.2],
        "precipitation_probability_max": [100, None],
    },
}


def place(name, admin1, population, latitude):
    return {
        "name": name,
        "admin1": admin1,
        "population": population,
        "latitude": latitude,
        "longitude": 140,
    }


def patch_get(**kwargs):
    return patch("voice_assistant.tools._session.get", **kwargs)


class WeatherTest(unittest.TestCase):
    def setUp(self):
        tools._find_location.cache_clear()

    def test_picks_most_populated_place(self):
        """「横浜」で、人口の少ない青森県の横浜ではなく横浜市を選ぶ。"""
        places = {
            "横浜": [place("横浜", "青森県", 4412, 41)],
            "横浜市": [place("横浜市", "神奈川県", 3777491, 35)],
        }

        def get(url, params=None, **_):
            if url == tools.GEOCODING_URL:
                found = places.get(params["name"])
                return FakeResponse({"results": found} if found else {"generationtime_ms": 0.1})
            self.assertEqual(params["latitude"], 35)
            return FakeResponse(FORECAST)

        with patch_get(side_effect=get):
            text = tools.get_weather("横浜")
        self.assertIn("横浜市（神奈川県）", text)
        self.assertIn("今日 12月20日(日): 雨、最高6.3度、最低0.6度、降水確率100%", text)
        self.assertIn("明日 12月21日(月): 不明、最高4.4度、最低1.2度", text)
        self.assertIn("最も寒いのは12月20日(日)の最低0.6度", text)

    def test_location_candidates(self):
        self.assertIn("東京都", tools._location_candidates("東京"))
        self.assertIn("渋谷", tools._location_candidates("渋谷区"))
        self.assertIn("大阪市", tools._location_candidates("大阪府"))
        self.assertEqual(tools._location_candidates("ロンドン"), ["ロンドン"])

    def test_remembers_place(self):
        responses = [FakeResponse({"results": [place("A", "B", 1, 1)]})] + [FakeResponse(FORECAST)] * 2
        with patch_get(side_effect=responses) as get:
            tools.get_weather("London")
            self.assertIn("今日", tools.get_weather("London"))
        self.assertEqual(get.call_count, 3)  # 場所の検索は1回だけ

    def test_unknown_place(self):
        with patch_get(return_value=FakeResponse({})):
            self.assertIn("見つかりませんでした", tools.get_weather("存在しない場所"))

    def test_broken_response(self):
        found = FakeResponse({"results": [place("A", "B", 1, 1)]})
        with patch_get(side_effect=[found, FakeResponse({"error": True})]):
            self.assertIn("読み取れません", tools.get_weather("London"))


class CalculateTest(unittest.TestCase):
    def test_calculates(self):
        cases = {
            "1234 * 56": "69,104",
            "4980 * (1 - 0.3)": "3,486",
            "１０００÷３": "333.3333333",
            "12,800 × 3": "38,400",
            "2 ^ 10": "1,024",
            "-5 + 2": "-3",
        }
        for expression, expected in cases.items():
            with self.subTest(expression):
                self.assertTrue(tools.calculate(expression).endswith(f"= {expected}"))

    def test_rejects_anything_but_numbers(self):
        for expression in ("__import__('os')", "a + 1", "", "9 ** 9 ** 9", "True + 1", "(-8) ** 0.5"):
            with self.subTest(expression):
                self.assertIn("計算できませんでした", tools.calculate(expression))
        self.assertIn("0で割る", tools.calculate("1 / 0"))


class DateInfoTest(unittest.TestCase):
    def setUp(self):
        today = patch("voice_assistant.tools.date", wraps=date)
        today.start().today.return_value = date(2026, 12, 20)
        self.addCleanup(today.stop)

    def test_counts_days(self):
        cases = {
            "2026-12-25": "金曜日で、今日から5日後",
            "12月31日": "木曜日で、今日から11日後",
            "1月1日": "2027年1月1日(金)",
            "2026-12-20": "今日です",
            "2026-12-01": "19日前",
            "1週間後": "2026年12月27日(日)",
            "10日前": "2026年12月10日(木)",
            "2026-02-14": "次の2月14日(日)は2027年で、今日から56日後",
        }
        for text, expected in cases.items():
            with self.subTest(text):
                self.assertIn(expected, tools.get_date_info(text))

    def test_unreadable(self):
        for text in ("クリスマス", "2026-02-30", "5"):
            with self.subTest(text):
                self.assertIn("読めませんでした", tools.get_date_info(text))


class NewsTest(unittest.TestCase):
    def test_parses_and_limits(self):
        with patch_get(return_value=FakeResponse(text=RSS)):
            text = tools.get_news(["https://example.com/rss"], count=2)
        self.assertIn("見出し1: 本文1", text)
        self.assertIn("見出し2", text)
        self.assertNotIn("見出し3", text)

    def test_skips_broken_feed(self):
        with patch_get(side_effect=[FakeResponse(text="<html>"), FakeResponse(text=RSS)]):
            self.assertIn("見出し1", tools.get_news(["bad", "good"]))

    def test_all_failed(self):
        with patch_get(side_effect=requests.ConnectionError):
            self.assertIn("取得できませんでした", tools.get_news(["x"]))


class SearchTest(unittest.TestCase):
    def test_parses_results_without_ads(self):
        expected = {
            "title": "富士山の標高",
            "url": "https://example.com/fuji?a=1",
            "snippet": "富士山は3776m & 日本一",
        }
        self.assertEqual(tools.parse_duckduckgo(DDG), [expected])

    def test_blocked(self):
        page = FakeResponse(text='<div class="anomaly-modal"></div>', status_code=202)
        with patch_get(return_value=page):
            self.assertIn("制限", tools.web_search("富士山"))

    def test_reads_pages(self):
        """見出しと要約に答えがなくても、ページの本文から抜き出す。"""
        page = "<html><head><title>x</title><script>富士山 1</script></head><body><p>関係のない話</p><p>富士山の標高は3776メートル</p></body></html>"
        with patch_get(return_value=FakeResponse(text=DDG)), patch("voice_assistant.tools._read_page") as read:
            read.side_effect = lambda url, query: tools.extract_passage(page, query)
            text = tools.web_search("富士山 標高")
        self.assertIn("本文の抜粋: ", text)
        self.assertIn("3776メートル", text)
        self.assertNotIn("富士山 1", text)

    def test_does_not_open_private_addresses(self):
        for url in ("http://127.0.0.1/", "http://192.168.1.1/", "http://localhost/", "http://nas.local/", "file:///etc/passwd", "ftp://example.com/"):
            with self.subTest(url), patch("voice_assistant.tools.requests.get") as get:
                self.assertEqual(tools._read_page(url, "x"), "")
                get.assert_not_called()

    def test_no_results_and_failure(self):
        with patch_get(return_value=FakeResponse(text="<html></html>")):
            self.assertIn("見つかりませんでした", tools.web_search("富士山"))
        with patch_get(side_effect=requests.Timeout):
            self.assertIn("接続できませんでした", tools.web_search("富士山"))


class FootballTest(unittest.TestCase):
    TEAM = {"idTeam": "1", "strTeam": "Arsenal", "strSport": "Soccer", "strLeague": "Premier"}

    def test_next_and_last(self):
        upcoming = {
            "strEvent": "Arsenal vs A",
            "strTimestamp": "2026-12-20T16:30:00",
            "strLeague": "Premier",
        }
        recent = {
            "strEvent": "B vs Arsenal",
            "dateEvent": "2026-12-13",
            "intHomeScore": "0",
            "intAwayScore": "1",
        }
        responses = [
            FakeResponse({"teams": [{"strSport": "Rugby"}, self.TEAM]}),
            FakeResponse({"events": [upcoming]}),
            FakeResponse({"results": [recent]}),
        ]
        with patch_get(side_effect=responses):
            text = tools.get_football_matches("Arsenal")
        self.assertIn("次の試合: 12月", text)
        self.assertIn("Arsenal vs A", text)
        self.assertIn("2026-12-13 B vs Arsenal（大会不明） 結果 0対1", text)

    def test_falls_back_to_search(self):
        no_matches = [
            FakeResponse({"teams": [self.TEAM]}),
            FakeResponse({"events": None}),
            FakeResponse({"results": None}),
        ]
        cases = {
            "チームなし": {"return_value": FakeResponse({"teams": None})},
            "拒否": {"return_value": FakeResponse(status_code=403)},
            "試合なし": {"side_effect": no_matches},
        }
        for name, behavior in cases.items():
            with self.subTest(name), patch_get(**behavior):
                self.assertIn("web_search", tools.get_football_matches("Arsenal"))

    def test_finds_the_right_team(self):
        def team(name, others="", gender="Male"):
            return {"idTeam": name, "strTeam": name, "strSport": "Soccer", "strTeamAlternate": others, "strGender": gender}

        # 検索の言葉ごとに、サービスが返すチーム
        service = {
            "Arsenal FC": [team("Tunari", "CS Tunari, CS Arsenal Tunari")],
            "Arsenal": [team("Arsenal", "Arsenal Football Club, AFC")],
            "Barcelona": [team("Barcelona", "FC Barcelona")],
            "Bayern Munchen": [team("Bayern Munich", "FC Bayern München, FCB")],
            "Brighton": [team("Brighton WFC", "Brighton Women", "Female")],
            "Urawa": [team("Urawa Red Diamonds")],
        }
        cases = {
            "Arsenal FC": "Arsenal",
            "FC Barcelona": "Barcelona",
            "FC Bayern München": "Bayern Munich",
            "Brighton": None,
            "Brighton Women": None,
            "Urawa": "Urawa Red Diamonds",
        }

        def get(_url, params, **_):
            return FakeResponse({"teams": service.get(params["t"])})

        for asked, expected in cases.items():
            with self.subTest(asked), patch_get(side_effect=get):
                found = tools._find_team("https://example.com", asked, 1)
                self.assertEqual(found and found["strTeam"], expected)


class ToolBoxTest(unittest.TestCase):
    def setUp(self):
        self.toolbox = tools.ToolBox(ToolsConfig())

    def test_every_schema_has_function(self):
        names = {s["function"]["name"] for s in self.toolbox.schemas}
        self.assertEqual(names, set(self.toolbox._functions))

    def test_uses_default_location(self):
        with patch("voice_assistant.tools.get_weather", return_value="晴れ") as weather:
            self.assertEqual(self.toolbox.execute("get_weather", {}), "晴れ")
            for vague in ("現在地", "〇〇", " "):
                self.toolbox.execute("get_weather", {"location": vague})
        self.assertEqual({call.args[0] for call in weather.call_args_list}, {"東京"})

    def test_never_raises(self):
        self.assertIn("ありません", self.toolbox.execute("unknown", {}))
        self.assertIn("query", self.toolbox.execute("web_search", {}))
        with patch("voice_assistant.tools.get_news", side_effect=RuntimeError):
            self.assertIn("失敗", self.toolbox.execute("get_news", {}))

    def test_datetime(self):
        text = self.toolbox.execute("get_current_datetime", {})
        self.assertRegex(text, r"\d+年\d+月\d+日\(.\)")


if __name__ == "__main__":
    unittest.main()
