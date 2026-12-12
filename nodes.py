"""Erotic Dialogue + Irodori-TTS - ComfyUI nodes (V3 schema).

- EroticDialogueJA: 人格×フェーズ×行為×強度で日本語セリフを抽選生成
- IrodoriTTSGenerateSlim: テキスト→音声（python / irodori-cpu 両対応）
- EroticDialogueVoiceJA: セリフ生成→音声合成を1ノードで実行
- GeneratedAudioReferencePicker: 生成済み音声を参照音声として選ぶ

出力 AUDIO は H3 の音声参照や Save Audio へそのまま渡せる。
"""
from __future__ import annotations

from pathlib import Path

from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

from . import dialogue as D
from . import reference_audio as R
from . import tts_backend as T

CATEGORY = "audio/erotic_dialogue_irodori"

try:
    _LIBRARY = D.load_library()
except Exception:
    _LIBRARY = {"acts": ["any"], "personas": {}}


def _register_audio_list_route() -> None:
    """ピッカーの更新ボタン用に音声一覧APIを登録する。

    補助機能なので、失敗してもノードパック全体を落とさない。
    """
    try:
        import asyncio

        from aiohttp import web
        from server import PromptServer

        routes = PromptServer.instance.routes
        if any(getattr(r, "path", "") == "/erotic-dialogue-irodori/audio-files"
               for r in routes):
            return

        @routes.get("/erotic-dialogue-irodori/audio-files")
        async def _audio_files(request):
            # 全件走査でイベントループを止めない
            files = await asyncio.to_thread(R.list_audio_files)
            return web.json_response({"files": files})
    except Exception:
        return


_register_audio_list_route()


def _dialogue_inputs():
    return [
        io.Combo.Input("persona", options=D.PERSONAS, default="random",
                       tooltip="amae=甘え / chijo=痴女・積極 / seiso=清楚・羞恥 / queen=女王様 / maso=M・懇願"),
        io.Combo.Input("phase", options=D.PHASES, default="main",
                       tooltip="intro=導入 / foreplay=前戯 / main=行為中 / climax=絶頂 / after=事後"),
        io.Combo.Input("act", options=D.acts(_LIBRARY), default="any",
                       tooltip="NSFW Prompt Builder と同じ act ID。口が塞がる行為では非言語セリフのみ"),
        io.Combo.Input("intensity", options=D.INTENSITIES, default="normal",
                       tooltip="soft=淫語なし / normal / hardcore=淫語強め"),
        io.Float.Input("duration_sec", default=10.0, min=2.0, max=60.0, step=0.5,
                       tooltip="目標の尺。モーラ数見積もりで喘ぎ・追加セリフ量を調整"),
        io.Boolean.Input("include_moan", default=True,
                         tooltip="喘ぎを前後に付ける"),
        io.Boolean.Input("include_tag", default=True,
                         tooltip="tts_text に v5 タグ（[whisper]等）を付ける"),
        io.Boolean.Input("male_line", default=False,
                         tooltip="男性の短いセリフを先頭に付ける（結合ノードでは同じ女性声で読まれる）"),
    ]


def _tts_inputs():
    return [
        io.Combo.Input("backend", options=["python", "cpu_binary"], default="python",
                       tooltip="python=同梱v5推論（GPU/CPU・Win可） / cpu_binary=irodori-cpu（Linux x64・高速CPU）"),
        io.Combo.Input("cpu_model", options=["irodori-tts-v5-mf", "irodori-tts-v5"],
                       default="irodori-tts-v5-mf",
                       tooltip="cpu_binary時のみ。mf=4step高速・voice caption不可 / v5=caption・CFG可"),
        io.String.Input("voice_caption", multiline=True, default="",
                        tooltip="声質の指定（参照音声接続時は無視）。空なら結合ノードでは人格の推奨値、Slim単体では女性声の既定値"),
        io.String.Input("style_caption", multiline=True, default="",
                        tooltip="話し方の指定。空なら結合ノードでは人格の推奨値"),
        io.Audio.Input("reference_audio", optional=True,
                       tooltip="参照音声（声クローン）。本人の同意がある声のみ使用すること"),
        io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF,
                     tooltip="セリフ抽選と音声合成で共用"),
        io.Int.Input("steps", default=40, min=0, max=200,
                     tooltip="python: 40目安 / cpu_binary mf: 0で既定4"),
        io.Float.Input("cfg_text", default=3.0, min=0.0, max=20.0, step=0.1),
        io.Float.Input("cfg_speaker", default=5.0, min=0.0, max=20.0, step=0.1),
        io.Float.Input("cfg_voice", default=4.0, min=0.0, max=20.0, step=0.1,
                       tooltip="声質指定の強さ。女性声を安定させるため既定4"),
        io.Float.Input("cfg_style", default=5.0, min=0.0, max=20.0, step=0.1),
        io.Float.Input("cfg_tag", default=5.0, min=0.0, max=20.0, step=0.1),
        io.Float.Input("seconds", default=0.0, min=0.0, max=60.0, step=0.5,
                       tooltip="生成秒数の指定。0なら自動推定（結合ノードではduration_secに合わせる）"),
        io.Combo.Input("device", options=["auto", "cuda", "cpu"], default="auto",
                       tooltip="pythonバックエンドのみ"),
        io.Combo.Input("precision", options=["fp32", "bf16"], default="fp32",
                       tooltip="pythonバックエンドのみ。bf16はCUDA必須"),
        io.Combo.Input("codec_device", options=["cpu", "cuda"], default="cpu"),
        io.Boolean.Input("allow_download", default=True,
                         tooltip="初回にモデル（約1.7GB＋codec）を models/irodori_tts へ取得"),
        io.Boolean.Input("unload_after_generate", default=False,
                         tooltip="生成後にモデルを解放（VRAM節約）"),
        io.String.Input("binary_path", default="",
                        tooltip="irodori-cpu バイナリのパス。空なら PATH / ~/.local/bin を探索"),
        io.Combo.Input("cpu_precision", options=["f32", "bf16", "int8"], default="f32",
                       tooltip="cpu_binaryのみ。int8が最速"),
        io.Int.Input("threads", default=0, min=0, max=64,
                     tooltip="cpu_binaryのみ。0で既定"),
        # ↓ v0.5.0追加。旧ワークフロー互換のため必ず末尾に置く
        io.Float.Input("duration_scale", default=1.0, min=0.5, max=2.0, step=0.05,
                       tooltip="自動推定した尺への倍率。1より大きいとゆっくり"),
        io.Boolean.Input("ensure_female_voice", default=True,
                         tooltip="参照音声なしの場合に女性声を既定化し、"
                                 "男性声らしい低ピッチ（150Hz未満）ならseedを変えて再抽選する"),
    ]


def _models_root() -> Path:
    try:
        import folder_paths
        return Path(folder_paths.models_dir) / "irodori_tts"
    except Exception:
        return Path("models") / "irodori_tts"


def _ref_samples(reference_audio):
    if not reference_audio:
        return None, 48000
    waveform = reference_audio["waveform"]
    sample_rate = int(reference_audio["sample_rate"])
    if waveform.shape[-1] == 0:
        raise ValueError("参照音声が空です。音声ファイルを確認してください。")
    first = waveform[0]  # バッチの場合は先頭のみ使う
    if first.ndim == 2:  # [channels, samples] -> mono
        first = first.mean(dim=0)
    return first.detach().to("cpu", dtype=waveform.dtype).reshape(-1).tolist(), sample_rate


def _to_audio(samples, sample_rate):
    import torch
    waveform = torch.tensor(samples, dtype=torch.float32).reshape(1, 1, -1)
    return {"waveform": waveform, "sample_rate": int(sample_rate)}


DEFAULT_FEMALE_VOICE_CAPTION = (
    "女性の声。中高音、柔らかくエアリーな響き、"
    "なめらかで息漏れのある声質。")


def _synthesize(text, *, voice_caption="", style_caption="",
                reference_audio=None, seed=0, steps=40, cfg_text=3.0,
                cfg_speaker=5.0, cfg_voice=4.0, cfg_style=5.0, cfg_tag=5.0,
                seconds=0.0, duration_scale=1.0, ensure_female_voice=True,
                target_duration=0.0,
                backend="python", cpu_model="irodori-tts-v5-mf",
                device="auto", precision="fp32", codec_device="cpu",
                allow_download=True, unload_after_generate=False,
                binary_path="", cpu_precision="f32", threads=0, **_ignored):
    # ComfyUIは未接続のoptional入力（reference_audio等）を渡さないため、
    # 全引数にデフォルトを持たせる。未知キーは無視する。
    if not text or not text.strip():
        raise ValueError("読み上げテキストが空です。")
    ref_samples, ref_rate = _ref_samples(reference_audio)
    ensure_female = bool(ensure_female_voice) and not ref_samples
    if ensure_female:
        # 旧ワークフローのcfg_voice=3等でも女性声指定が弱くならないよう下限を設ける
        cfg_voice = max(float(cfg_voice or 0.0), 4.0)
    if ensure_female and not (voice_caption or "").strip():
        # 声を指定しないと男性声になることがあるため、女性声を既定にする。
        voice_caption = DEFAULT_FEMALE_VOICE_CAPTION
    common = dict(text=text, voice_caption=voice_caption or "",
                  style_caption=style_caption or "", ref_samples=ref_samples,
                  ref_sample_rate=ref_rate,
                  cfg_text=cfg_text, cfg_speaker=cfg_speaker,
                  cfg_voice=cfg_voice, cfg_style=cfg_style, cfg_tag=cfg_tag,
                  seconds=seconds, duration_scale=duration_scale,
                  target_duration=target_duration)
    note = ""
    if backend == "cpu_binary" and cpu_model.endswith("-mf") and not ref_samples:
        # MFはvoice caption非対応。エラーにせず落とし、女性声の指示は
        # style側へ寄せる（声が無指定だと男性声になることがあるため）。
        if common["voice_caption"]:
            note = " (voice_caption dropped: MF unsupported)"
        common["voice_caption"] = ""
        if ensure_female and "女性" not in common["style_caption"]:
            common["style_caption"] = (
                "女性の声で話す。" + common["style_caption"]).strip()

    def run_once(run_seed):
        if backend == "cpu_binary":
            return T.synthesize_cpu_binary(
                **common, seed=int(run_seed),
                steps=int(steps) if int(steps) != 40 else 0,
                binary_path=binary_path or "", model=cpu_model,
                threads=int(threads), cpu_precision=cpu_precision)
        progress = None
        try:
            import comfy.utils
            bar = comfy.utils.ProgressBar(int(steps) or 40)
            progress = lambda step, total: bar.update_absolute(step, total)
        except Exception:
            pass
        return T.synthesize_python(
            **common, seed=int(run_seed), steps=int(steps) or 40,
            device=device, precision=precision, codec_device=codec_device,
            models_root=_models_root(), allow_download=bool(allow_download),
            unload_after=bool(unload_after_generate), progress=progress)

    samples, rate, status = run_once(seed)
    if ensure_female:
        # 男性声らしい低ピッチならseedを変えて再抽選（最大2回）。
        # 候補の中で最もピッチが高いものを採用し、最終判定もstatusに残す。
        best = (samples, rate, status, T.estimate_median_f0(samples, rate))
        attempt = 0
        # 男性テノール域（140〜160Hz）も弾くため閾値は150Hz。
        # F0判定不能の場合も1回だけ再抽選する。
        while attempt < 3 and (best[3] is None and attempt < 1
                               or best[3] is not None and best[3] < 150.0):
            attempt += 1
            retry_seed = (int(seed) + 100000 * attempt) % (2 ** 63)
            note += f" f0~{best[3]:.0f}Hz<150 retry seed={retry_seed}" if best[3] else f" f0=unknown retry seed={retry_seed}"
            cand_samples, cand_rate, cand_status = run_once(retry_seed)
            cand_f0 = T.estimate_median_f0(cand_samples, cand_rate)
            if best[3] is None and cand_f0 is not None or (
                    cand_f0 is not None and best[3] is not None
                    and cand_f0 > best[3]):
                best = (cand_samples, cand_rate, cand_status, cand_f0)
        samples, rate, status, final_f0 = best
        if final_f0 is not None:
            note += f" f0~{final_f0:.0f}Hz"
            if final_f0 < 150.0:
                note += " (warning: low pitch voice after retries)"
    return _to_audio(samples, rate), status + note


def _library_fingerprint() -> str:
    try:
        stat = D.LIBRARY_PATH.stat()
        return f"lib:{stat.st_mtime_ns}:{stat.st_size}"
    except Exception:
        return "lib:missing"


class EroticDialogueJA(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="EroticDialogueJA",
            display_name="Erotic Dialogue (JA)",
            category=CATEGORY,
            description="人格×フェーズ×行為×強度で日本語のエロいセリフを抽選生成する（LLM不使用・seed再現）。",
            inputs=_dialogue_inputs() + [
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF),
                io.String.Input("extra_text", multiline=True, default="",
                                dynamic_prompts=False,
                                tooltip="末尾に追加する自由文"),
            ],
            outputs=[
                io.String.Output("dialogue_ja"),
                io.String.Output("tts_text", tooltip="v5タグ付き。Irodori TTSへ渡す用"),
                io.String.Output("voice_caption"),
                io.String.Output("style_caption"),
                io.String.Output("status"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return _library_fingerprint()

    @classmethod
    def execute(cls, persona="random", phase="main", act="any",
                intensity="normal", duration_sec=10.0, include_moan=True,
                include_tag=True, male_line=False, seed=0, extra_text=""):
        result = D.generate(
            D.load_library(), persona=persona, phase=phase, act=act,
            intensity=intensity, seed=int(seed),
            duration_sec=float(duration_sec), include_moan=bool(include_moan),
            include_tag=bool(include_tag), male_line=bool(male_line),
            extra_text=extra_text or "")
        return io.NodeOutput(result.dialogue_ja, result.tts_text,
                             result.voice_caption, result.style_caption,
                             result.status)


class IrodoriTTSGenerateSlim(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="IrodoriTTSGenerateSlim",
            display_name="Irodori TTS Generate (Slim)",
            category=CATEGORY,
            description="Irodori-TTS v5-Small で日本語音声を生成する。python（同梱推論）/ cpu_binary（irodori-cpu）切替可。",
            inputs=[io.String.Input("text", multiline=True, default="こんにちは。音声合成のテストです。")]
                   + _tts_inputs(),
            outputs=[io.Audio.Output("audio"), io.String.Output("status")],
        )

    @classmethod
    def execute(cls, text="", **kwargs):
        audio, status = _synthesize(text, **kwargs)
        return io.NodeOutput(audio, status)


class EroticDialogueVoiceJA(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="EroticDialogueVoiceJA",
            display_name="Erotic Dialogue Voice (JA)",
            category=CATEGORY,
            description="セリフ生成からIrodori-TTS音声合成までを1ノードで実行する。",
            inputs=_dialogue_inputs() + _tts_inputs(),
            outputs=[
                io.Audio.Output("audio"),
                io.String.Output("dialogue_ja"),
                io.String.Output("tts_text"),
                io.String.Output("status"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return _library_fingerprint()

    @classmethod
    def execute(cls, persona="random", phase="main", act="any",
                intensity="normal", duration_sec=10.0, include_moan=True,
                include_tag=True, male_line=False, **kwargs):
        result = D.generate(
            D.load_library(), persona=persona, phase=phase, act=act,
            intensity=intensity, seed=int(kwargs.get("seed", 0)),
            duration_sec=float(duration_sec), include_moan=bool(include_moan),
            include_tag=bool(include_tag), male_line=bool(male_line))
        # caption未指定なら人格の推奨値を使う
        if not (kwargs.get("voice_caption") or "").strip():
            kwargs["voice_caption"] = result.voice_caption
        if not (kwargs.get("style_caption") or "").strip():
            kwargs["style_caption"] = result.style_caption
        if not kwargs.get("seconds"):
            kwargs["target_duration"] = float(duration_sec)
        audio, tts_status = _synthesize(result.tts_text, **kwargs)
        return io.NodeOutput(audio, result.dialogue_ja, result.tts_text,
                             f"{result.status} | {tts_status}")


class GeneratedAudioReferencePicker(io.ComfyNode):
    """生成済み音声（output/input/temp）を参照音声として選ぶノード。

    一覧はフロントエンド拡張の更新ボタンで取り直す。
    選択値は ``output:relative/path.wav`` 形式。
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GeneratedAudioReferencePicker",
            display_name="Generated Audio Reference Picker",
            category=CATEGORY,
            description="ComfyUIのoutput/input/tempにある音声を一覧から選び、"
                        "参照音声（AUDIO）として出力する。更新ボタンで一覧を取り直せる。",
            inputs=[
                io.Combo.Input(
                    "audio_file", options=[""], default="",
                    tooltip="更新ボタンを押すと新しい順に一覧が入る。"
                            "output/input/temp配下の音声から選ぶ"),
            ],
            outputs=[
                io.Audio.Output("audio"),
                io.String.Output("status"),
            ],
        )

    @classmethod
    def validate_inputs(cls, audio_file=""):
        # 候補はフロントエンドが動的に注入するため、スキーマ候補との照合はしない。
        # 実在・フォルダ制限は実行時に検証する。
        return True

    @classmethod
    def fingerprint_inputs(cls, audio_file=""):
        # 同名ファイルが上書きされたら読み直す
        try:
            path = R.resolve_audio_value(audio_file or "")
            stat = path.stat()
            return f"{audio_file}:{stat.st_mtime_ns}:{stat.st_size}"
        except Exception:
            return f"{audio_file}:missing"

    @classmethod
    def execute(cls, audio_file=""):
        path = R.resolve_audio_value(audio_file or "")
        audio = R.load_audio_file(path)
        waveform = audio["waveform"]
        channels = int(waveform.shape[1])
        samples = int(waveform.shape[2])
        seconds = samples / audio["sample_rate"]
        status = (f"reference={audio_file} sr={audio['sample_rate']} "
                  f"channels={channels} sec={seconds:.2f}")
        return io.NodeOutput(audio, status)


class EroticDialogueIrodoriExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [EroticDialogueJA, IrodoriTTSGenerateSlim,
                EroticDialogueVoiceJA, GeneratedAudioReferencePicker]


async def comfy_entrypoint() -> EroticDialogueIrodoriExtension:
    return EroticDialogueIrodoriExtension()
