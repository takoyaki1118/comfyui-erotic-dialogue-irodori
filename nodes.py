"""Erotic Dialogue + Irodori-TTS - ComfyUI nodes (V3 schema).

- EroticDialogueJA: Builderのplay_id、またはプレイ＋フェーズからセリフを自動選択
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
    """簡素化UI: Builderのplay_id、またはプレイ＋フェーズだけを指定する。"""
    return [
        io.String.Input(
            "play_id", optional=True, force_input=True,
            tooltip="NSFW Prompt Builderのplay_idを接続すると、行為とフェーズに合うセリフを自動選択"),
        io.Combo.Input(
            "play", options=D.play_options(_LIBRARY), default="random",
            tooltip="単体利用時のプレイ内容。play_id接続時はそちらを優先"),
        io.Combo.Input(
            "phase", options=D.BUILDER_PHASES, default="auto",
            tooltip="auto: play_id/プレイに合わせる / ph_intro=導入 / ph_main=行為中 / ph_climax=絶頂 / ph_after=事後"),
        io.Float.Input(
            "duration_sec", default=10.0, min=2.0, max=60.0, step=0.5,
            tooltip="目標の尺。セリフ量と音声尺を自動調整"),
        io.Int.Input(
            "seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF,
            tooltip="セリフ抽選と音声合成で共用。Builderのseed_used接続も可"),
    ]


def _voice_inputs():
    return [
        io.Audio.Input(
            "reference_audio", optional=True,
            tooltip="参照音声（声クローン）。本人の同意がある声のみ使用すること"),
        io.String.Input(
            "voice_caption", multiline=True, default="",
            tooltip="声質の指定。空ならセリフに合う女性声を自動選択。参照音声接続時は無視"),
        io.String.Input(
            "style_caption", multiline=True, default="",
            tooltip="話し方の指定。空ならセリフに合う演技を自動選択"),
        io.Combo.Input(
            "backend", options=["python", "cpu_binary"], default="python",
            tooltip="python=同梱v5推論（GPU/CPU・Win可） / cpu_binary=irodori-cpu（Linux x64）"),
    ]


def _generate_dialogue(*, play_id="", play="random", phase="auto",
                       duration_sec=10.0, seed=0, **legacy):
    library = D.load_library()
    # 旧APIのact/persona/intensity等も受け付けるが、新UIには出さない。
    if not play_id and legacy.get("act") not in (None, "", "any"):
        play = legacy["act"]
    if phase == "auto" and legacy.get("phase"):
        phase = legacy["phase"]
    if not play_id and play in (None, "", "random", "any"):
        play, random_phase = D.random_play(library, int(seed))
        if phase in (None, "", "auto"):
            phase = random_phase
    return D.generate(
        library,
        play_id=play_id or "",
        act=play or "any",
        phase=phase or "auto",
        persona=legacy.get("persona", "random"),
        intensity=legacy.get("intensity", "auto"),
        seed=int(seed),
        duration_sec=float(duration_sec),
        include_moan=bool(legacy.get("include_moan", True)),
        include_tag=bool(legacy.get("include_tag", True)),
        male_line=bool(legacy.get("male_line", False)),
        extra_text=legacy.get("extra_text", "") or "")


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
                cfg_speaker=5.0, cfg_voice=3.0, cfg_style=5.0, cfg_tag=5.0,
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
    # 実際に使ったvoice captionをstatusに残し、意図通りか確認できるようにする
    used_voice = common["voice_caption"] or "(reference/style only)"
    note += f" voice_caption={used_voice}"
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
            description=("Builderのplay_id、またはプレイ＋フェーズから、"
                         "文脈に合う日本語セリフを自動選択する（LLM不使用・seed再現）。"),
            inputs=_dialogue_inputs(),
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
    def execute(cls, play_id="", play="random", phase="auto",
                duration_sec=10.0, seed=0, **legacy):
        result = _generate_dialogue(
            play_id=play_id or "", play=play, phase=phase,
            duration_sec=duration_sec, seed=seed, **legacy)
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
            inputs=[
                io.String.Input("text", multiline=True,
                                default="こんにちは。音声合成のテストです。",
                                tooltip="読み上げテキスト。Erotic Dialogueのtts_textを接続"),
                io.Int.Input("seed", default=0, min=0,
                             max=0xFFFFFFFFFFFFFFFF),
            ] + _voice_inputs(),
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
            inputs=_dialogue_inputs() + _voice_inputs(),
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
    def execute(cls, play_id="", play="random", phase="auto",
                duration_sec=10.0, seed=0, reference_audio=None,
                voice_caption="", style_caption="", backend="python",
                **kwargs):
        result = _generate_dialogue(
            play_id=play_id or "", play=play, phase=phase,
            duration_sec=duration_sec, seed=seed, **kwargs)
        kwargs.update(
            seed=int(seed), reference_audio=reference_audio,
            voice_caption=voice_caption or "",
            style_caption=style_caption or "", backend=backend)
        # caption未指定なら人格の推奨値を使う
        if not (kwargs.get("voice_caption") or "").strip():
            kwargs["voice_caption"] = result.voice_caption
        if not (kwargs.get("style_caption") or "").strip():
            kwargs["style_caption"] = result.style_caption
        if not kwargs.get("seconds"):
            # 分離構成（自動推定）と同じ経路にし、尺は穏やかな倍率補正だけ行う。
            # 手動秒数の強制は声の出方まで変える疑いがあるため使わない。
            try:
                mora = int(result.status.split("mora~")[1].split()[0])
                target = int(result.status.split("target~")[1].split()[0])
                if mora > 0 and target > 0:
                    scale = max(0.9, min(1.1, target / mora))
                    kwargs["duration_scale"] = (
                        float(kwargs.get("duration_scale") or 1.0) * scale)
            except Exception:
                pass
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
