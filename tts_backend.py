"""Irodori-TTS 音声合成バックエンド（2方式）。

- python: 同梱 vendor/irodori_v5（Aratako/Irodori-TTS MIT の推論コード抽出）を
  ComfyUI の PyTorch 環境で実行。GPU/CPU・Windows可。モデルは
  models/irodori_tts/ 配下に置くか allow_download で取得する。
- cpu_binary: nyosegawa/irodori-cpu バイナリ（Linux x64）を subprocess で呼ぶ。
  PyTorch不要・高速。モデルGGUFはバイナリ側が初回に自動取得する。

入出力は torch 非依存の (samples: list[float], sample_rate: int) で統一し、
ComfyUI AUDIO との変換は nodes.py 側で行う。
"""
from __future__ import annotations

import shutil
import struct
import subprocess
import tempfile
import threading
import wave
from pathlib import Path

# 取得元リビジョン固定（hybskgks28275/ComfyUI-IrodoriTTS models.json 由来）
V5_REPO = "Aratako/Irodori-TTS-v5-Small"
V5_REVISION = "c3d7e80b0a139367c55c366b1b66106fed10ba06"
CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"
CODEC_REVISION = "47376ee24834d7a05a48ebabfe3cde29b3c5e214"

_RUNTIME = None
_RUNTIME_KEY = None
_RESOLVED_MODELS = {}
_LOCK = threading.Lock()


# ---------------------------------------------------------------- wav io
def write_wav(path: Path, samples: list[float], sample_rate: int) -> None:
    frames = b"".join(
        struct.pack("<h", max(-32768, min(32767, int(s * 32767))))
        for s in samples)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(frames)


def read_wav(path: Path) -> tuple[list[float], int]:
    with wave.open(str(path), "rb") as w:
        channels, width, rate, n = (w.getnchannels(), w.getsampwidth(),
                                    w.getframerate(), w.getnframes())
        raw = w.readframes(n)
    if width == 2:
        vals = struct.unpack(f"<{len(raw) // 2}h", raw)
        floats = [v / 32768.0 for v in vals]
    elif width == 4:
        # float32 か int32 かは判別できないため、まず float として読む
        vals = struct.unpack(f"<{len(raw) // 4}f", raw)
        if vals and max(abs(v) for v in vals) > 4.0:
            ivals = struct.unpack(f"<{len(raw) // 4}i", raw)
            floats = [v / 2147483648.0 for v in ivals]
        else:
            floats = list(vals)
    elif width == 3:
        floats = []
        for i in range(0, len(raw) - 2, 3):
            v = int.from_bytes(raw[i:i + 3], "little", signed=True)
            floats.append(v / 8388608.0)
    elif width == 1:
        floats = [(b - 128) / 128.0 for b in raw]
    else:
        raise ValueError(f"Unsupported WAV sample width: {width}")
    if channels > 1:
        floats = [sum(floats[i:i + channels]) / channels
                  for i in range(0, len(floats) - channels + 1, channels)]
    return floats, rate


def estimate_median_f0(samples: list[float], sample_rate: int) -> float | None:
    """自己相関で有声区間の基本周波数中央値を推定する。

    女性声の担保用。男性声は概ね70〜155Hz、女性声は165〜300Hzに
    分布するため、中央値が十分低い場合だけ再抽選の材料にする。
    """
    if not samples or sample_rate <= 0:
        return None
    # 自己相関を軽くするため8kHz程度まで間引く
    factor = max(1, sample_rate // 8000)
    if factor > 1:
        samples = samples[::factor]
        sample_rate = sample_rate // factor
    frame = int(sample_rate * 0.04)
    hop = int(sample_rate * 0.02)
    min_lag = max(1, int(sample_rate / 400))
    max_lag = int(sample_rate / 70)
    estimates: list[float] = []
    for start in range(0, max(0, len(samples) - frame), hop):
        seg = samples[start:start + frame]
        mean = sum(seg) / len(seg)
        seg = [v - mean for v in seg]
        energy = sum(v * v for v in seg)
        if energy / len(seg) < 0.0001:  # RMS < 0.01 は無音・吐息として除外
            continue
        best_lag = None
        best_corr = 0.0
        for lag in range(min_lag, min(max_lag, len(seg) - 1)):
            corr = sum(seg[i] * seg[i + lag]
                       for i in range(len(seg) - lag)) / energy
            if corr > best_corr:
                best_corr = corr
                best_lag = lag
        if best_lag and best_corr > 0.35:
            estimates.append(sample_rate / best_lag)
    if len(estimates) < 3:
        return None
    estimates.sort()
    return estimates[len(estimates) // 2]


# ---------------------------------------------------------------- python
def _resolve_python_models(models_root: Path, allow_download: bool):
    model_dir = models_root / "Irodori-TTS-v5-Small"
    checkpoint = model_dir / "model.safetensors"
    tokenizer = [model_dir / "tokenizer" / n
                 for n in ("tokenizer.json", "tokenizer_config.json")]
    codec_dir = models_root / "Semantic-DACVAE-Japanese-32dim"
    codec = codec_dir / "weights.pth"
    def _usable(path: Path, min_bytes: int) -> bool:
        return path.is_file() and path.stat().st_size >= min_bytes

    # 中断で壊れた部分ファイルは「無い」扱いにして再取得する
    missing = [str(p) for p, min_b in
               [(checkpoint, 100_000_000), (codec, 1_000_000)]
               if not _usable(p, min_b)]
    missing += [str(t) for t in tokenizer if not t.is_file()]
    if missing and not allow_download:
        raise FileNotFoundError(
            "Irodori-TTS v5-Small のモデルファイルがありません。"
            "allow_download を有効にするか、以下へ配置してください: "
            + ", ".join(missing))
    if missing:
        import os
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        from huggingface_hub import hf_hub_download, snapshot_download
        if not _usable(checkpoint, 100_000_000) or any(
                not t.is_file() for t in tokenizer):
            snapshot_download(V5_REPO, revision=V5_REVISION,
                              allow_patterns=["model.safetensors", "tokenizer/*"],
                              local_dir=str(model_dir))
        if not _usable(codec, 1_000_000):
            hf_hub_download(CODEC_REPO, "weights.pth", revision=CODEC_REVISION,
                            local_dir=str(codec_dir))
    return checkpoint, codec


def synthesize_python(*, text, voice_caption="", style_caption="",
                      ref_samples=None, ref_sample_rate=48000, seed=0,
                      steps=40, cfg_text=3.0, cfg_speaker=5.0, cfg_voice=3.0,
                      cfg_style=5.0, cfg_tag=5.0, seconds=0.0,
                      duration_scale=1.0, target_duration=0.0,
                      device="auto", precision="fp32", codec_device="cpu",
                      models_root: Path, allow_download=True,
                      unload_after=False, progress=None):
    """vendor/irodori_v5 ランタイムで合成し (samples, sample_rate, status) を返す。"""
    global _RUNTIME, _RUNTIME_KEY
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDAが利用できません。device=cpu にしてください。")
    if precision == "bf16" and device != "cuda":
        raise ValueError("bf16 は CUDA GPU が必要です。fp32 にしてください。")

    from .vendor.irodori_v5.inference_runtime import (InferenceRuntime,
                                                       RuntimeKey)
    from .vendor.irodori_v5.request import SamplingRequest

    with _LOCK:
        cache_key = str(Path(models_root).resolve())
        if cache_key in _RESOLVED_MODELS:
            checkpoint, codec = _RESOLVED_MODELS[cache_key]
        else:
            checkpoint, codec = _resolve_python_models(Path(models_root),
                                                       allow_download)
            _RESOLVED_MODELS[cache_key] = (checkpoint, codec)
        key = RuntimeKey(checkpoint=str(checkpoint), model_device=device,
                         codec_repo=str(codec), model_precision=precision,
                         codec_device=codec_device, codec_precision="fp32")
        try:
            if _RUNTIME is None or _RUNTIME_KEY != key:
                _RUNTIME = None
                _RUNTIME_KEY = None
                with torch.inference_mode(False), torch.no_grad():
                    _RUNTIME = InferenceRuntime.from_key(key)
                _RUNTIME_KEY = key
                loaded = "loaded"
            else:
                loaded = "reused"
            with tempfile.TemporaryDirectory(prefix="irodori-ref-") as tmp:
                ref_wavs = None
                if ref_samples:
                    ref_path = Path(tmp) / "reference.wav"
                    write_wav(ref_path, ref_samples, ref_sample_rate)
                    ref_wavs = [str(ref_path)]
                # 目標尺がある場合は手動秒数で合わせる。
                # セリフ量はduration_secに校正済みのため、極端な伸縮にはなりにくい。
                manual_seconds = None
                duration_note = ""
                if seconds and seconds > 0:
                    manual_seconds = float(seconds) * float(duration_scale or 1.0)
                elif target_duration and target_duration > 0:
                    manual_seconds = (float(target_duration)
                                      * float(duration_scale or 1.0))
                    duration_note = f" target={manual_seconds:.2f}s"
                request = SamplingRequest(
                    text=text,
                    voice_caption=(voice_caption.strip() or None)
                    if not ref_wavs else None,
                    style_caption=style_caption.strip() or None,
                    ref_wavs=ref_wavs,
                    seed=int(seed) % (2 ** 63), num_steps=int(steps),
                    cfg_scale_text=float(cfg_text),
                    cfg_scale_speaker=float(cfg_speaker),
                    cfg_scale_voice=float(cfg_voice),
                    cfg_scale_style=float(cfg_style),
                    cfg_scale_tag=float(cfg_tag),
                    seconds=manual_seconds,
                    duration_scale=1.0 if manual_seconds else float(duration_scale or 1.0),
                )
                def _step(step, total):
                    if progress is not None:
                        progress(step + 1, total)

                result = _RUNTIME.synthesize(request, step_callback=_step)
            audio = result.audio.detach().to("cpu", dtype=torch.float32)
            samples = audio.reshape(-1).tolist()
            if not samples:
                raise RuntimeError("生成音声が空でした。seedを変えて再試行してください。")
            status = (f"backend=python model=v5-Small device={device} "
                      f"precision={precision} runtime={loaded} "
                      f"sr={result.sample_rate} sec={len(samples)/result.sample_rate:.2f}"
                      f"{duration_note}")
            return samples, int(result.sample_rate), status
        finally:
            if unload_after:
                _RUNTIME = None
                _RUNTIME_KEY = None


# ---------------------------------------------------------------- cpu binary
def find_cpu_binary(binary_path: str = "") -> str:
    import os
    if binary_path.strip():
        path = Path(binary_path.strip())
        if not path.is_file():
            raise FileNotFoundError(
                f"binary_path に指定されたファイルがありません: {path}")
        if not os.access(path, os.X_OK):
            raise PermissionError(
                f"binary_path に実行権限がありません: {path}")
        return str(path)
    candidates = [shutil.which("irodori-cpu") or "",
                  str(Path.home() / ".local" / "bin" / "irodori-cpu")]
    for c in candidates:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(
        "irodori-cpu バイナリが見つかりません。binary_path にパスを指定するか、"
        "https://github.com/nyosegawa/irodori-cpu の手順で導入してください"
        "（Linux x64 のみ）。")


def synthesize_cpu_binary(*, text, voice_caption="", style_caption="",
                          ref_samples=None, ref_sample_rate=48000, seed=0,
                          steps=0, cfg_text=3.0, cfg_speaker=5.0,
                          cfg_voice=3.0, cfg_style=5.0, cfg_tag=5.0,
                          seconds=0.0, duration_scale=1.0, target_duration=0.0,
                          binary_path="", model="irodori-tts-v5-mf",
                          threads=0, cpu_precision="f32", timeout=1800):
    """irodori-cpu say を呼んで合成し (samples, sample_rate, status) を返す。"""
    binary = find_cpu_binary(binary_path)
    is_mf = model.endswith("-mf")
    with tempfile.TemporaryDirectory(prefix="irodori-cpu-") as tmp:
        tmp = Path(tmp)
        out = tmp / "out.wav"
        cmd = [binary, "say", model, "--text", text, "-o", str(out),
               "--seed", str(int(seed) % (2 ** 63)), "--precision", cpu_precision]
        if threads and threads > 0:
            cmd += ["--threads", str(int(threads))]
        if steps and steps > 0:
            cmd += ["--steps", str(int(steps))]
        scale = float(duration_scale or 1.0)
        if seconds and seconds > 0:
            cmd += ["--seconds", str(float(seconds) * scale)]
        elif target_duration and target_duration > 0:
            # cpu_binaryは長さ指定で正確に合わせられる
            cmd += ["--seconds", str(float(target_duration) * scale)]
        elif scale != 1.0:
            cmd += ["--duration-scale", str(scale)]
        if style_caption.strip():
            cmd += ["--instructions", style_caption.strip()]
        if ref_samples:
            ref_wav = tmp / "reference.wav"
            voice_file = tmp / "reference.voice.gguf"
            write_wav(ref_wav, ref_samples, ref_sample_rate)
            _run([binary, "voice", str(ref_wav), str(voice_file)], timeout)
            cmd += ["--voice", str(voice_file)]
        else:
            cmd += ["--voice", "none"]
            if voice_caption.strip():
                if is_mf:
                    raise ValueError(
                        "v5-Small-MF は voice caption 非対応です。"
                        "model=irodori-tts-v5 を選ぶか、参照音声を使ってください。")
                cmd += ["--voice-caption", voice_caption.strip()]
        if not is_mf:
            cmd += ["--cfg-scale-text", str(float(cfg_text)),
                    "--cfg-scale-speaker", str(float(cfg_speaker)),
                    "--cfg-scale-voice-caption", str(float(cfg_voice)),
                    "--cfg-scale-instructions", str(float(cfg_style)),
                    "--cfg-scale-tag", str(float(cfg_tag))]
        _run(cmd, timeout)
        if not out.is_file():
            raise RuntimeError("irodori-cpu が音声ファイルを出力しませんでした。")
        samples, rate = read_wav(out)
        if not samples:
            raise RuntimeError("生成音声が空でした。seedを変えて再試行してください。")
    status = (f"backend=cpu_binary model={model} precision={cpu_precision} "
              f"sr={rate} sec={len(samples)/rate:.2f}")
    return samples, rate, status


def _run(cmd: list[str], timeout: int) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-2000:]
        raise RuntimeError(f"irodori-cpu 実行失敗 (exit={proc.returncode}): {tail}")
