# セットアップ

テトラを入れて、話しかけられるようにするまでの手順です。

## 必要なもの

- Windows 11のPCと、マイク、スピーカー
- NVIDIAのGPU。VRAM 16GBを想定しています（RTX 5070 Tiで確認）。少ない場合は[軽いモデル](#モデルを替える)を選んでください
- 空き容量 約20GB
- インターネット接続

PythonやOllamaは、下の手順で自動で入ります。有料の登録やAPIキーは要りません。

## 1. WSLを入れる

NVIDIAのドライバーを、Windows側で最新にしておきます。WSLの中にドライバーを入れる必要はありません。

PowerShellを**管理者として**開き、次を実行します。終わったらPCを再起動します。

```powershell
wsl --install -d Ubuntu-24.04
```

再起動した後、スタートメニューから「Ubuntu 24.04」を開き、ユーザー名とパスワードを決めます。ここから先のコマンドは、すべてこのUbuntuの画面で実行します。

## 2. ソースコードを取得する

```bash
git clone https://github.com/kkokano/tetra-ai.git
```

```bash
cd tetra-ai
```

## 3. まとめて入れる

音声用のライブラリ、Python、Ollama、AIのモデル、`tetra` コマンドを入れます。合わせて10GB以上ダウンロードするので、回線によっては30分以上かかります。最初にUbuntuのパスワードを聞かれます。

```bash
bash wsl/setup.sh
```

途中で止まったときは、同じコマンドをもう一度実行してください。終わったら、Ubuntuの画面を一度閉じて開き直します。

入れたものは、このフォルダと `~/.local/ollama`（Ollama）、`~/.ollama`（モデル）、`~/.local/bin/tetra`（コマンド）にあります。

## 4. 文字で動作を確認する

マイクを使わずに、LLMとツールだけを確認します。

```bash
tetra --text
```

`あなた>` と表示されたら質問を入力します。「終了」と入力すると終わります。最初の応答は、モデルの読み込みで時間がかかります。

## 5. 声で動作を確認する

呼びかけを使わずに、マイク、文字起こし、読み上げを確認します。

```bash
tetra --no-wake
```

Enterキーを押し、合図の音が鳴ってから話します。話し終えて少し黙ると、録音が終わります。初回は文字起こしのモデルをダウンロードするため、数分かかることがあります。終わるときはCtrl+Cを押します。

## 6. 呼びかけて使う

```bash
tetra
```

1. 画面に「待機中」と出るまで待ちます。
2. 「ヘイ、テトラ」と言います。
3. 合図の音が鳴ったら、日本語で話します。
4. 回答が画面に表示され、読み上げられます。

終わるときはCtrl+Cを押します。いつでも話しかけられるようにするには、「[自動で待ち受ける](#自動で待ち受ける)」へ進んでください。

## モデルを替える

モデルを取得してから、`config.toml` の `[ollama]` にある `model` を書き換えます。

| モデル | 特徴 | 取得コマンド |
| --- | --- | --- |
| `gemma4:12b-it-qat` | デフォルト | `tetra ollama pull gemma4:12b-it-qat` |
| `qwen3:14b` | 以前のデフォルト。返事は少し速いが、VRAMを約2GB多く使う | `tetra ollama pull qwen3:14b` |
| `qwen3:8b` | 軽くて速い | `tetra ollama pull qwen3:8b` |

ほかのモデルを使う場合は、ツール呼び出しに対応したものを選んでください。

VRAM 16GBでは、ダウンロードの大きさが10GBくらいまでのモデルにしてください。文字起こしや画面表示もVRAMを使います。約13GBのモデルを試したときは、VRAMがほぼ埋まって画面が消え、Windowsが再起動しました。

## 自動で待ち受ける

先に手動で起動し、動作の確認とモデルのダウンロードを済ませておいてください。

Windowsにサインインしたら、画面を出さずに自動で待ち受けるようにします。その場で常駐も始まります。

```bash
tetra autostart on
```

| コマンド | 意味 |
| --- | --- |
| `tetra stop` | 今の常駐を止める。次にサインインすると、また始まる |
| `tetra autostart off` | サインインしても始まらないようにする |

- 登録すると、Windowsのスタートアップフォルダ（Win+Rキーを押して `shell:startup`）に `tetra.lnk` ができます。
- 落ちたときやスリープから戻ったときは、10秒ほどで自動で復帰します。落ちた理由は `~/.cache/tetra-error.log` に残ります。会話の内容は残しません。
- 常駐中も `tetra --text` は使えます。

## VOICEVOXを使う場合（任意）

読み上げもPC内で行いたい場合に使います。画面のない「VOICEVOX ENGINE」のCPU版を、WSLの中に入れます。約2GBをダウンロードし、作業中は約6GBの空きが必要です。GPUは使いません。

1. 次を実行して、ダウンロードと展開をします。

   ```bash
   mkdir -p ~/.cache/voicevox-download && cd ~/.cache/voicevox-download
   F=voicevox_engine-linux-cpu-x64-0.26.2
   curl -fL -O "https://github.com/VOICEVOX/voicevox_engine/releases/download/0.26.2/$F.001.vvppp"
   curl -fL -O "https://github.com/VOICEVOX/voicevox_engine/releases/download/0.26.2/$F.002.vvppp"
   cat $F.001.vvppp $F.002.vvppp > engine.zip
   python3 -m zipfile -e engine.zip ~/.local/voicevox
   chmod +x ~/.local/voicevox/run
   cd ~ && rm -r ~/.cache/voicevox-download
   ```

2. `config.toml` の `[tts]` を次のように変更します。

   ```toml
   [tts]
   engine = "voicevox"
   ```

3. テトラを起動し直します。VOICEVOXは `tetra` と一緒に起動し、終わると一緒に止まります。

声を変えるには、VOICEVOXの起動中にブラウザで `http://localhost:50021/speakers` を開き、使いたい声の `id` を `voicevox_speaker` に設定します。話す速さは `voicevox_speed` で変えられます。

音声を公開する場合などは、VOICEVOXと各キャラクターの利用規約を確認してください。

## Windowsに直接入れる場合（未確認）

WSLを使わずに動かす作りも残っていますが、動作は確認していません。Python 3.11以上、uv、Ollama、Gitを先に入れて、コマンドプロンプトで次を実行します。

```bat
uv sync --extra cuda
ollama pull gemma4:12b-it-qat
uv run tetra-ai
```

この場合は、タスクトレイに常駐します。アイコンを右クリックすると「開始」「停止」「終了」を選べます。`tetra` コマンドは使えないので、この文書の `tetra` は `uv run tetra-ai` に読み替えてください。

---

[READMEに戻る](../README.md)
