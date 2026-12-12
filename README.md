# comfyui-erotic-dialogue-irodori

日本語のエロいセリフ生成（JSONテンプレート抽選・LLM不使用）と
Irodori-TTS v5-Small による音声合成を組み合わせた ComfyUI カスタムノードパック。
成人同士・合意ありの架空キャラクター前提。

## ノード

| ノード | 役割 |
|---|---|
| `Erotic Dialogue (JA)` | 人格（甘え/痴女/清楚/女王様/M）×フェーズ（導入〜事後）×行為×強度でセリフ＋喘ぎを抽選。`tts_text`（v5タグ付き）と推奨キャプションを出力 |
| `Irodori TTS Generate (Slim)` | テキスト→`AUDIO`。参照音声・voice/style caption・CFG対応 |
| `Erotic Dialogue Voice (JA)` | 上記2つを1ノードで実行。seed共用でセリフと声が再現可能 |

- `act` は NSFW Prompt Builder と同じID。口が塞がる行為（`oral_suck` 等）では
  非言語セリフ＋喘ぎのみになる。
- `duration_sec` からモーラ数（約4モーラ/秒）を見積もり、喘ぎ・追加セリフ量を調整。
- セリフ文面は `dialogue_library.json`（自作テンプレート54件＋喘ぎ）。
  実行のたびに読み直すので、編集は即反映される。

## 音声合成バックエンド

### python（既定）

同梱 `vendor/irodori_v5`（Aratako/Irodori-TTS MIT の推論コード抽出）を
ComfyUI の PyTorch で実行。GPU/CPU・Windows可。

```sh
cd ComfyUI/custom_nodes
# このフォルダを配置後
python -m pip install -r comfyui-erotic-dialogue-irodori/requirements.txt
```

モデルは初回実行時に `allow_download=true` で
`ComfyUI/models/irodori_tts/` へ取得される
（v5-Small 約1.7GB＋codec。リビジョン固定、THIRD_PARTY.md参照）。
手動配置も可:

```
models/irodori_tts/Irodori-TTS-v5-Small/model.safetensors
models/irodori_tts/Irodori-TTS-v5-Small/tokenizer/
models/irodori_tts/Semantic-DACVAE-Japanese-32dim/weights.pth
```

### cpu_binary

[nyosegawa/irodori-cpu](https://github.com/nyosegawa/irodori-cpu)
（Linux x64・Apache-2.0）のバイナリを呼ぶ。PyTorch不要でCPUでも速い。
`backend=cpu_binary` にし、必要なら `binary_path` を指定する
（空なら PATH / `~/.local/bin/irodori-cpu` を探索）。
GGUFモデルはバイナリが初回に自動取得する。

- `cpu_model=irodori-tts-v5-mf`: 4step高速。voice caption・CFG不可
  （参照音声か、声を任せる使い方）
- `cpu_model=irodori-tts-v5`: voice caption・CFG可、40step
- `cpu_precision=int8` が最速

## 使い方

`examples/dialogue_voice.json` を ComfyUI へドラッグ＆ドロップ。
出力 `audio` は Save Audio のほか、MiniMax H3 の音声参照にも渡せる。
参照音声による声クローンは、本人の明確な同意がある声に限ること。

## 抽出元について

既存実装を比較した上で、必要な機能だけを抽出して新規に構成した。

- hybskgks28275/ComfyUI-IrodoriTTS: v5対応・テスト充実だが V3 API 専用で
  機能過多（量子化/LoRA/Speaker Inversion/パレットUI等）。
  ここからは v5 推論コードの閉包とモデル取得リビジョンのみ抽出。
- kjranyone/comfy-IrodoriTTS: v4.1まで。v5タグ・style caption が使えない。
- kantan-kanto/ComfyUI-DialogueTTS: v2のみ。
- nyosegawa/irodori-cpu: CPU高速ランタイム。バイナリ呼び出しとして統合。

詳細は THIRD_PARTY.md。

## 検証状況

- 単体テスト（`tests/test_dialogue.py`）: 全人格×フェーズ×行為×強度の
  生成スイープ、seed再現、口塞ぎ制約、WAV入出力、偽バイナリでの
  cpu_binary 経路 — PASS
- ComfyUIスタブ（`tests/test_nodes_stub.py`）: ノード登録・スキーマ・
  結合ノード実行経路 — PASS
- 実生成（cpu_binary）: irodori-cpu をソースビルドし、生成セリフを
  v5-Small-MF / int8 / 2スレッドで合成成功（11.04秒・48kHz、
  `examples/sample_amae.wav`）。モデル取得後の2回目は4.52秒の音声を
  約10.6秒で生成（Muse VM・CPU制限あり）。
- 実機（Google Colab T4、Drive不使用）: ComfyUI起動・3ノード登録・
  API経由で EroticDialogueVoiceJA（pythonバックエンド）実行成功。
  モデルDL込み105秒で10.84秒・48kHzモノラルFLACを出力
  （`colab/comfyui_erotic_dialogue_test.ipynb`）。
  初回テストで未接続optional入力が渡されない問題を発見し修正済み。
- 未検証: 参照音声クローンの品質、H3音声参照への接続
