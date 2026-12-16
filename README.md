# comfyui-erotic-dialogue-irodori

日本語のエロいセリフ生成（JSONテンプレート抽選・LLM不使用）と
Irodori-TTS v5-Small による音声合成を組み合わせた ComfyUI カスタムノードパック。
成人同士・合意ありの架空キャラクター前提。

## ノード

| ノード | 役割 |
|---|---|
| `Erotic Dialogue (JA)` | Builderの`play_id`、またはプレイ＋フェーズから文脈に合うセリフ＋喘ぎを自動選択。`tts_text`（公式作法に沿ったdelivery/eventタグ付き）と推奨キャプションを出力 |
| `Irodori TTS Generate (Slim)` | テキスト→`AUDIO`。参照音声・voice/style caption・CFG対応 |
| `Erotic Dialogue Voice (JA)` | 上記2つを1ノードで実行。seed共用でセリフと声が再現可能 |
| `Generated Audio Reference Picker` | 生成済み音声を参照音声として選ぶ。更新ボタンで一覧を取り直せる |

- NSFW Prompt Builder の `play_id`（`act:<id>@<phase>` /
  `preset:<id>@<phase>`）を接続すると、行為・フェーズに加え、口占有・単体・
  二人・素股・射精先・触手などの文脈まで判定してセリフを選ぶ。
  全92プリセット＋全25act×対応フェーズで、行為専用またはプリセット専用
  セリフへ一致することをテストしている。
- 単体利用では `play`（行為ID）と `phase`（Builder形式）だけを指定する。
  人格・強度・喘ぎ・タグはフェーズと文脈から自動決定する。
- `duration_sec` からモーラ数（タグと間の分を込みで約3.6モーラ/秒）を見積もり、
  目標に最も近づく要素だけを選んで喘ぎ・追加セリフ量を調整。
  結合ノードでは `seconds` 未指定時に自動推定を使い、
  セリフ量と目標の差を `duration_scale` の穏やかな補正（0.9〜1.1倍）で寄せる。
  手動秒数の強制は声の出方まで変える疑いがあるため使わない。
- セリフ文面は `dialogue_library.json`（自作テンプレート158件＋喘ぎ）。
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

- `cpu_model=irodori-tts-v5-mf`: 4step高速。voice caption・CFG不可。
  女性声の指示はstyle側へ寄せる（`ensure_female_voice`、既定オン）
- `cpu_model=irodori-tts-v5`: voice caption・CFG可、40step
- `cpu_precision=int8` が最速

## 使い方

Builder連携は `examples/builder_dialogue_voice.json` を ComfyUI へ
ドラッグ＆ドロップする。Builderの `play_id` と `seed_used` が
Erotic Dialogue Voice の `play_id` / `seed` へ接続済みで、プレイと
フェーズに合うセリフが自動で選ばれる。単体利用は
`examples/dialogue_voice.json`。出力 `audio` は Save Audio のほか、
MiniMax H3 の音声参照にも渡せる。参照音声による声クローンは、
本人の明確な同意がある声に限ること。

### 生成済み音声を参照音声にする

`Generated Audio Reference Picker` を置くと、ComfyUI の
output / input / temp フォルダ配下の音声（wav/flac/mp3/ogg/m4a等）を
新しい順に一覧表示する。生成直後など一覧が古いときは
「音声一覧を更新」ボタンで手動更新し、選んだファイルを
`Irodori TTS Generate (Slim)` の `reference_audio` へつなぐ。
配線例は `examples/reference_picker_voice.json`（開いたら更新ボタンを押して音声を選んでから実行する）。
参照音声を使うときは voice caption は自動で無効になる。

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
- v0.8.0: UIをプレイ＋フェーズ中心へ簡素化し、Builderのplay_id連携を追加。
  全92プリセットの対応表と文脈（口占有・単体・二人・素股・射精先・触手）を
  セリフ側へ持たせ、セリフを63件から158件へ増補。顔面騎乗は女性の口が
  空いているため通常セリフへ修正。旧ワークフローはwidgetsの位置が変わるため、
  ノードを置き直す必要がある。
- v0.7.0: 女性声制御をキャプション中心へ簡素化。F0数値判定による再抽選と
  cfg_voice下限を撤去し、cfg_voice既定を公式の3へ戻した。結合ノードの
  手動秒数強制も撤去し、分離構成と同じ自動推定＋穏やかなduration_scale補正へ。
  statusに実際に使ったvoice captionを表示する。
- v0.6.1: 結合ノードで男性声が出る問題への追加対策（人格キャプションの中低音→中音域等）と、
  毎回出ていたHugging Faceダウンロード確認ログの解消
  （tokenizer_config.jsonのサイズ判定で毎回再取得確認が走っていた）。
- v0.6.0: 全体点検に基づく修正。pythonバックエンドの尺合わせを手動秒数方式へ
  （vendorにDuration Predictor単体APIが無く補正が効いていなかった）、
  soft強度で淫語レベルが出ないよう緩和経路を廃止し不足分を増補、
  尺の両端（2秒・30〜60秒）のセリフ量校正、女性声再抽選の最良候補採用と
  最終判定のstatus表示、ピッカーのcombo検証上書きと読込時競合修正、
  一覧APIの非同期化、ルート登録の失敗隔離、モデル部分ファイルの再取得、
  ライブラリ編集時のキャッシュ無効化、pyproject依存宣言とLICENSE追加。
- v0.5.1: 新規入力（duration_scale / ensure_female_voice）を入力リスト末尾へ移し、
  旧ワークフローのwidgets_valuesがずれないよう修正。例JSONも更新。
- v0.5.0: 尺追従と女性声の担保を改善。セリフ量を約3.6モーラ/秒で校正し
  目標に近い要素だけを選択、結合ノードはduration_secを目標尺として補正。
  voice caption未指定時は女性声を既定化し、cfg_voice既定を4へ、
  MFでは女性声指示をstyle側へ寄せ、低ピッチ時はseed再抽選。
  queen 8秒指定サンプル `examples/sample_queen_v5_8s.wav` は8.00秒・F0中央値約229Hz。
- v0.4.0: Generated Audio Reference Pickerを追加。output/input/temp配下の
  音声を更新ボタンで一覧化し、参照音声AUDIOとして出力する。
  一覧・読込・フォルダ外参照の拒否をスタブテストで検証。
  実ComfyUI上でのボタン動作は未検証。
- v0.3.0: 公式 `docs/inference.md` と `skills/irodori-tts/references/adult.md`
  に合わせ、成人向け入力を再設計。先頭の音系タグ＋人格×フェーズ別deliveryタグ、
  フレーズ境界へのeventタグ（10秒で計7個目安）、末尾の音系タグ、
  「……」で途切れる発話、voice/style captionの役割分離を実装。
  比較サンプル: `examples/sample_official_example_mf.wav`（公式例文）、
  `examples/sample_queen_v3_mf.wav`、`examples/sample_queen_v3_mf_nostyle.wav`、
  `examples/sample_queen_v3_rf.wav`（通常RF・voice/style captionあり）。
- 未検証: 参照音声クローンの品質、H3音声参照への接続、v0.7.0のColab実機再確認

## パラメーター

UIはプレイ内容とフェーズを中心に簡素化した。人格・強度・喘ぎ・タグ・
CFG・steps・device等は内部既定値で自動決定する。旧API入力
（persona/act/intensity/CFG等）が来た場合だけ互換として受け付ける。

### セリフ生成（EroticDialogueJA / 結合ノード共通）

| パラメーター | 既定 | 説明 |
|---|---|---|
| play_id | 未接続 | Builderの`play_id`を接続すると最優先。`act:<id>@<phase>` / `preset:<id>@<phase>`から行為・フェーズ・文脈を自動判定 |
| play | random | 単体利用時のプレイ内容（行為ID）。randomでは成立する行為＋フェーズを抽選 |
| phase | auto | auto / ph_intro=導入 / ph_main=行為中 / ph_climax=絶頂 / ph_after=事後。play_id接続時はautoで連携フェーズを使う |
| duration_sec | 10 | 目標の尺。モーラ数（約3.6/秒）見積もりで喘ぎ・追加セリフ量を調整し、結合ノードでは音声尺も補正 |
| seed | 0 | セリフ抽選（結合ノードでは音声合成と共用）。Builderのseed_used接続も可 |

出力: dialogue_ja（素のセリフ・表示/H3用）、tts_text（タグ付き・TTS入力用）、
voice_caption / style_caption（自動選択された演技の推奨値）、status
（play_id・行為・フェーズ・一致種別・文脈を含む）。

### 音声合成（IrodoriTTSGenerateSlim / 結合ノード共通）

| パラメーター | 既定 | 説明 |
|---|---|---|
| text | - | Slimのみ。読み上げテキスト（tts_textを接続） |
| seed | 0 | Slimのみ。音声合成の乱数 |
| reference_audio | 未接続 | 参照音声（声クローン）。本人の同意がある声のみ |
| voice_caption | "" | 声質の指定。参照音声接続時は無視。空なら結合ノードでは自動選択、Slim単体では女性声の既定値 |
| style_caption | "" | 話し方の指定。結合ノードでは空なら自動選択 |
| backend | python | python=同梱v5推論（GPU/CPU・Win可） / cpu_binary=irodori-cpu（Linux x64） |

steps=40、CFG=3/5/3/5/5、seconds=自動推定、duration_scale=1.0、
device=auto、precision=fp32、codec_device=cpu、allow_download=true、
cpu_model=irodori-tts-v5-mf、cpu_precision=f32、threads=既定を内部で使う。
出力: audio（48kHzモノラル）、status（backend・実秒数等）。
