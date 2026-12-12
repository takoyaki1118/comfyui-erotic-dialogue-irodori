# Third-party code / 出典

## vendor/irodori_v5, vendor/irodori_tts（attention.py / watermark.py）

[Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)（MIT）の
v5 推論コードを、[hybskgks28275/ComfyUI-IrodoriTTS](https://github.com/hybskgks28275/ComfyUI-IrodoriTTS)
（MIT, commit `e54f709ce45a9ad354e736620ba2ef70ce5d5741`）の vendor 配置から
抽出したもの。ライセンス全文は `vendor/IRODORI_LICENSE` と
`vendor/irodori_v5/LICENSE`。

抽出範囲は v5-Small 推論に必要な閉包のみ。v4系・量子化・LoRA・Speaker
Inversion のノードUI、Dynamic VRAM、絵文字/タグパレット等のフロントエンドは
含まない（LoRA等の内部モジュールは公式推論コードが import するため残置）。

## cpu_binary バックエンド

[nyosegawa/irodori-cpu](https://github.com/nyosegawa/irodori-cpu)
（Apache-2.0）のバイナリを subprocess で呼び出すのみで、コードは同梱しない。
バイナリとGGUFモデルは利用者が別途導入する。

## モデル重み

- Aratako/Irodori-TTS-v5-Small（MIT）revision
  `c3d7e80b0a139367c55c366b1b66106fed10ba06`
- Aratako/Semantic-DACVAE-Japanese-32dim（MIT）revision
  `47376ee24834d7a05a48ebabfe3cde29b3c5e214`

重みは同梱せず、`allow_download` 有効時に Hugging Face から取得する。
参照音声による声クローンは、本人の明確な同意がある声に限ること
（モデルカードの倫理制限）。
