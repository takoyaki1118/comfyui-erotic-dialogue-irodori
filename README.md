# comfyui-erotic-dialogue-irodori

日本語のエロいセリフ生成（JSONテンプレート抽選・LLM不使用）と
Irodori-TTS v5-Small による音声合成を組み合わせた ComfyUI カスタムノードパック。
成人同士・合意ありの架空キャラクター前提。

## ノード

| ノード | 役割 |
|---|---|
| `Erotic Dialogue (JA)` | 人格（甘え/痴女/清楚/女王様/M）×フェーズ（導入〜事後）×行為×強度でセリフ＋喘ぎを抽選。`tts_text`（公式作法に沿ったdelivery/eventタグ付き）と推奨キャプションを出力 |
| `Irodori TTS Generate (Slim)` | テキスト→`AUDIO`。参照音声・voice/style caption・CFG対応 |
| `Erotic Dialogue Voice (JA)` | 上記2つを1ノードで実行。seed共用でセリフと声が再現可能 |
| `Generated Audio Reference Picker` | 生成済み音声を参照音声として選ぶ。更新ボタンで一覧を取り直せる |

- `act` は NSFW Prompt Builder と同じID。口が塞がる行為（`oral_suck` 等）では
  非言語セリフ＋喘ぎのみになる。
- `duration_sec` からモーラ数（タグと間の分を込みで約3.6モーラ/秒）を見積もり、
  目標に最も近づく要素だけを選んで喘ぎ・追加セリフ量を調整。
  結合ノードでは `seconds` 未指定時に自動推定を使い、
  セリフ量と目標の差を `duration_scale` の穏やかな補正（0.9〜1.1倍）で寄せる。
  手動秒数の強制は声の出方まで変える疑いがあるため使わない。
- セリフ文面は `dialogue_library.json`（自作テンプレート63件＋喘ぎ）。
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

`examples/dialogue_voice.json` を ComfyUI へドラッグ＆ドロップ。
出力 `audio` は Save Audio のほか、MiniMax H3 の音声参照にも渡せる。
参照音声による声クローンは、本人の明確な同意がある声に限ること。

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

### セリフ生成（EroticDialogueJA / 結合ノード共通）

| パラメーター | 既定 | 説明 |
|---|---|---|
| persona | random | amae=甘え / chijo=痴女・積極 / seiso=清楚・羞恥 / queen=女王様 / maso=M・懇願。声の推奨キャプションも人格で決まる |
| phase | main | intro=導入 / foreplay=前戯 / main=行為中 / climax=絶頂 / after=事後。絶頂セリフはclimax時のみ |
| act | any | NSFW Prompt Builderと同じact ID。口が塞がる行為（oral_suck等）では非言語セリフのみ |
| intensity | normal | soft=淫語なし / normal / hardcore=淫語強め |
| duration_sec | 10 | 目標の尺。モーラ数（約3.6/秒）見積もりで喘ぎ・追加セリフ量を調整し、結合ノードでは音声尺も補正 |
| include_moan | true | 喘ぎを前後に付ける |
| include_tag | true | tts_textに先頭の音系タグ＋人格別deliveryタグ、文の切れ目へ喘ぎ・吐息等のeventタグ、末尾の音系タグを付ける |
| male_line | false | 男性の短いセリフを先頭に付ける（結合ノードでは同じ女性声で読まれる） |
| seed | 0 | セリフ抽選（結合ノードでは音声合成と共用） |
| extra_text | "" | EroticDialogueJAのみ。末尾に追加する自由文 |

出力: dialogue_ja（素のセリフ・表示/H3用）、tts_text（タグ付き・TTS入力用）、
voice_caption / style_caption（人格の推奨値）、status。

### 音声合成（IrodoriTTSGenerateSlim / 結合ノード共通）

| パラメーター | 既定 | 説明 |
|---|---|---|
| text | - | Slimのみ。読み上げテキスト（tts_textを接続） |
| backend | python | python=同梱v5推論（GPU/CPU・Win可） / cpu_binary=irodori-cpu（Linux x64） |
| voice_caption | "" | 声質の指定。参照音声接続時は無視。空なら結合ノードでは人格の推奨値、Slim単体では女性声の既定値 |
| style_caption | "" | 話し方の指定。結合ノードでは空なら人格の推奨値 |
| reference_audio | 未接続 | 参照音声（声クローン）。本人の同意がある声のみ |
| seed | 0 | 音声合成の乱数 |
| steps | 40 | 拡散ステップ。pythonは40目安、cpu_binaryのMFは0で既定4 |
| cfg_text / cfg_speaker / cfg_voice / cfg_style / cfg_tag | 3/5/3/5/5 | テキスト・話者・声質・話し方・タグへの誘導強度。上げるほど条件に忠実、上げすぎると不自然 |
| seconds | 0 | 生成秒数。0で自動推定（結合ノードではduration_secに合わせる） |
| duration_scale | 1.0 | 尺への倍率。指定秒数・目標尺にも乗算される |
| ensure_female_voice | true | 参照音声なしの場合に女性声のvoice captionを既定化する（MFではstyle側へ寄せる）。実際に使ったcaptionはstatusに出る |
| device / precision / codec_device | auto/fp32/cpu | pythonのみ。bf16はCUDA必須（T4はfp32推奨） |
| allow_download | true | pythonのみ。初回にモデルをmodels/irodori_ttsへ取得 |
| unload_after_generate | false | pythonのみ。生成後にモデル解放（VRAM節約、再生成は再ロード） |
| cpu_model | irodori-tts-v5-mf | cpu_binaryのみ。mf=高速・voice caption不可 / v5=caption・CFG可 |
| binary_path | "" | cpu_binaryのみ。空ならPATH / ~/.local/binを探索 |
| cpu_precision | f32 | cpu_binaryのみ。int8が最速、f32が公式に最も近い |
| threads | 0 | cpu_binaryのみ。0で既定（論理CPU数） |

出力: audio（48kHzモノラル）、status（backend・実秒数等）。
