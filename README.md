<p align="center">
  <img src="docs/images/hero.svg" width="100%" alt="Tetra。話しかけると、調べて、声で答える。聞くのも、考えるのも、自分のPCの中。">
</p>

<p align="center">
  <img alt="LLM: Gemma 4 12B" src="https://img.shields.io/badge/LLM-Gemma%204%2012B-4fd1b5?style=flat-square&labelColor=0c1a1f">
  <img alt="動く場所: 自分のGPU" src="https://img.shields.io/badge/%E5%8B%95%E3%81%8F%E5%A0%B4%E6%89%80-%E8%87%AA%E5%88%86%E3%81%AEGPU-ffb547?style=flat-square&labelColor=0c1a1f">
  <img alt="APIキー: 不要" src="https://img.shields.io/badge/API%E3%82%AD%E3%83%BC-%E4%B8%8D%E8%A6%81-7fb7ff?style=flat-square&labelColor=0c1a1f">
  <img alt="Windows 11 + WSL2" src="https://img.shields.io/badge/Windows%2011-WSL2-93aab0?style=flat-square&labelColor=0c1a1f">
  <img alt="Python 3.11以上" src="https://img.shields.io/badge/Python-3.11%2B-93aab0?style=flat-square&labelColor=0c1a1f">
</p>

<p align="center">
  <a href="#はじめる">はじめる</a> ・
  <a href="#4つの工夫">4つの工夫</a> ・
  <a href="#しくみ">しくみ</a> ・
  <a href="#データの行き先">データの行き先</a> ・
  <a href="#これから">これから</a>
</p>

**「ヘイ、テトラ」と呼ぶと、話を聞き、必要なら調べて、日本語の声で答えるAIです。**
声の聞き取りもLLMも、自分のPCのGPUで動きます。APIキーも、有料の登録もいりません。
読み上げは、標準ではMicrosoftのサービスを使い、VOICEVOXに替えるとPCの中で完結します。

<p align="center">
  <img src="docs/images/demo.svg" width="100%" alt="会話の例。「東京の今の天気を教えて」に4.7秒、「じゃあ明日は？」に1.8秒、「FCバルセロナの次の試合はいつ？」に3.0秒で答えている。">
</p>

<p align="center"><sub>返事の文と秒数は、文字モード（<code>tetra --text</code>）で実際に記録したものです。</sub></p>

## 測った結果

| **84 / 84問** | **0回** | **40 / 40回** | **1.2〜4.7秒** |
| :---: | :---: | :---: | :---: |
| 質問への<br>正解 | 約3時間の日本語音声で<br>誤反応した数 | 実際のマイクで<br>呼びかけに反応した数 | 質問から返事の文が<br>出るまで |

- **正解**: 調整に使っていない42問を2回ずつ聞きました。
- **誤反応**: 日本語の朗読2.45時間と、合成音声で読ませた文0.57時間で数えました。
- **呼びかけ**: スピーカーから合成音声を流して試しました。はじめは38回で、外れた2回の聞き取られ方を確認の言葉に足して40回になりました。
- **返事の時間**: 5つの質問を1回ずつ、文字モードで測りました。

どれもRTX 5070 Ti（16GB）の1台での結果です。呼びかけの条件は[呼びかけのモデル](docs/wakeword.md#結果)にまとめています。

## 4つの工夫

### 1. 呼びかけを、声のデータから自作した

openWakeWordの既製モデルは、英語の呼びかけだけです。そこで約1,600人分の声を合成して、「ヘイ、テトラ」専用のモデルを学習しました。学習したモデルはこのリポジトリに入っているので、すぐに使えます。

### 2. 二段構えで、聞き間違いを止める

小さなモデルだけでは、日本語の朗読に1時間あたり5〜8回も誤反応しました。そこで、反応した瞬間の約2.5秒だけを文字にして、本当に「テトラ」と言ったかを確かめます。同じ朗読で、誤反応は0回になりました。

### 3. 知ったかぶりを、自分で調べ直す

LLMは、知らないことも自信ありげに答えます。テトラは、調べずに答えようとしたときに回答案を点検し、必要なら検索してから答え直します。日付や計算も暗算させず、専用のツールに任せます。

### 4. 落ちても、戻ってくる

画面を出さずに常駐し、落ちたときやスリープから戻ったときは、10秒ほどで自動で復帰します。

## しくみ

```mermaid
flowchart LR
    M([マイク]) --> W
    subgraph PC["自分のPCの中"]
        W["<b>聞く</b><br/>openWakeWord<br/>「ヘイ、テトラ」を待つ"]
        C["<b>確かめる</b><br/>faster-whisper<br/>本当に呼ばれたか"]
        L["<b>考える・調べる</b><br/>Gemma 4 12B<br/>Ollama"]
        W -->|反応| C -->|質問の文字| L
    end
    L -->|返事の文| S["<b>話す</b><br/>edge-tts<br/>または VOICEVOX"] --> O([スピーカー])
    L <-->|必要なときだけ| N["<b>ツール</b><br/>天気・ニュース・Web検索<br/>サッカー・日時・計算"]
```

<details>
<summary><b>コードの地図</b></summary>

| ファイル | 役割 |
| --- | --- |
| `tetra_ai/__main__.py` | コマンドの入口。オプションを読み、動作モードを選ぶ |
| `tetra_ai/assistant.py` | 本体。各部品をつないで会話を繰り返し、会話履歴を管理する |
| `tetra_ai/config.py` | `config.toml` の読み込みと値の検査、デフォルト値 |
| `tetra_ai/audio.py` | マイク録音、無音の判定、音声の再生、デバイス一覧 |
| `tetra_ai/wakeword.py` | openWakeWordによるウェイクワード検出と、文字起こしでの確認 |
| `tetra_ai/wakewords/hey_tetra.onnx` | このアプリ用に学習した「ヘイ、テトラ」のモデル |
| `tetra_ai/stt.py` | faster-whisperによる文字起こし。GPUが使えなければCPUに切り替える |
| `tetra_ai/ollama_client.py` | Ollamaとの通信と、ツール呼び出しの繰り返し。調べずに答えた内容の点検 |
| `tetra_ai/tools.py` | 天気、ニュース、Web検索、サッカー、日時、計算のツール |
| `tetra_ai/tts.py` | edge-ttsとVOICEVOXによる音声合成 |
| `tetra_ai/tray.py` | タスクトレイ常駐（Windowsに直接入れたときだけ） |
| `wsl/setup.sh` | WSLに必要なものをまとめて入れる |
| `wsl/tetra` | `tetra` コマンド。Ollamaの起動、常駐、自動起動の登録 |
| `config.example.toml` | 設定例。全項目の説明とデフォルト値 |
| `tests/` | ユニットテスト |
| `docs/` | 手順書と、くわしい説明 |

テストは次のコマンドで実行できます。

```bash
uv run --no-sync pytest
```

</details>

## はじめる

Windows 11と、NVIDIAのGPU（VRAM 16GBで確認）、マイク、スピーカー、約20GBの空き容量を用意します。WSLのUbuntuで次を実行すると、Python、Ollama、AIのモデルまでまとめて入ります。

```bash
git clone https://github.com/kkokano/tetra-ai.git
cd tetra-ai
bash wsl/setup.sh
```

終わったらUbuntuの画面を開き直して、話しかけます。

| コマンド | できること |
| --- | --- |
| `tetra --text` | 文字で話す |
| `tetra` | 「ヘイ、テトラ」と呼んで、声で話す |
| `tetra autostart on` | サインインしたら、画面を出さずに待ち受ける |

WSLの入れ方からの手順は、[セットアップ](docs/setup.md)にあります。

| 読みたいこと | 文書 |
| --- | --- |
| 入れ方、常駐、VOICEVOX、モデルの交換 | [セットアップ](docs/setup.md) |
| 質問の例、オプション、設定項目 | [使い方と設定](docs/usage.md) |
| うまく動かないとき | [トラブルシューティング](docs/troubleshooting.md) |
| 呼びかけモデルの作り方と、測った結果 | [呼びかけ「ヘイ、テトラ」のモデル](docs/wakeword.md) |

## データの行き先

- **ウェイクワード検出前の音声は、送信も保存もしません。** メモリ上で80ミリ秒ずつ判定します。呼びかけに似た音がしたときだけ、直前の約2.5秒をPC内で文字にして、「テトラ」と言ったかを確かめます（`confirm_words`）。この文字も表示や保存はしません。
- **検出後の音声もPC内で文字起こしします。** 録音データはメモリ上だけで扱い、ファイルに保存しません。
- **会話履歴もメモリ上だけです。** アプリを終了すると消えます。

会話に関する内容が外部に送られるのは、次の場合だけです。

| 場面 | 送信先 | 送られるもの |
| --- | --- | --- |
| 天気 | Open-Meteo | 地名、その場所の緯度・経度 |
| ニュース | 設定したRSSの配信元（デフォルトはNHK） | RSSの取得リクエストのみ |
| Web検索 | DuckDuckGo | LLMが質問から作った検索キーワード |
| 検索結果の確認 | 検索で上位に出たサイト（最大4件） | ページを開くためのアクセスだけ。質問の内容は送りません |
| サッカー | TheSportsDB | チーム名 |
| edge-ttsでの読み上げ | Microsoft | 読み上げる回答の文章 |

補足:

- VOICEVOXを使えば、読み上げもPC内で完結します。失敗しても、`allow_cloud_fallback = true` にしない限り、文章をedge-ttsには送りません。
- Web検索のキーワードには、質問に含まれる言葉が入ることがあります。知られたくない内容は話さないでください。
- 上の表とは別に、初回は音声モデルをインターネットからダウンロードします。2回目以降も、モデルの確認のために配布元へ接続することがあります。録音や会話の内容は送りません。
- `ollama.url` や `tts.voicevox_url` を別のPCのアドレスに変えると、会話や回答の文章はそのPCに送られます。

## これから

テトラは、声で質問に答えるところから始めました。次は、考えごとの相手になることを考えています。

- **声のチャット**: 毎回呼びかけなくても、そのまま会話を続ける
- **思考の抽出**: 話した内容から考えを引き出して、整理する

どちらも構想の段階で、まだ実装していません。

## まだ確かめていないこと

- 「ヘイ、テトラ」を人の声で呼んだときの反応と、生活音の中で長く待ち受けたときの誤反応。ここまでの試験は、スピーカーから流した合成音声で行っています。
- VOICEVOXでの読み上げ
- Windowsに直接入れたときの動作と、タスクトレイ常駐
- 動作を確認した1台（Windows 11、WSL2のUbuntu 24.04、RTX 5070 Ti 16GB）以外のPCやGPU
- まっさらな環境で `wsl/setup.sh` を実行したときの、デフォルトのモデル（約7GB）のダウンロードと、音の再生。同じPCに別に作ったUbuntu 24.04では、軽いモデル（`qwen3:0.6b`）を使って、セットアップ、文字での会話、マイクの入力、常駐までを確認しています。
