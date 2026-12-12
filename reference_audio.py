"""生成済み音声を参照音声として選ぶためのファイル一覧・読込。

ComfyUI の output / input / temp フォルダ配下だけを対象にする。
選択値は ``output:relative/path.wav`` の形式で保持する。
"""
from __future__ import annotations

import struct
import wave
from pathlib import Path

AUDIO_EXTENSIONS = {
    ".wav", ".flac", ".mp3", ".ogg", ".oga", ".opus",
    ".m4a", ".aac", ".aif", ".aiff",
}
SOURCE_NAMES = ("output", "input", "temp")


def default_roots() -> dict[str, Path]:
    """ComfyUI の各フォルダを返す。ComfyUI外では空。"""
    try:
        import folder_paths
    except Exception:
        return {}
    roots = {}
    getters = {
        "output": "get_output_directory",
        "input": "get_input_directory",
        "temp": "get_temp_directory",
    }
    for name, getter in getters.items():
        fn = getattr(folder_paths, getter, None)
        if fn is not None:
            roots[name] = Path(fn())
    return roots


def list_audio_files(roots: dict[str, Path] | None = None,
                     limit: int = 300) -> list[dict]:
    """音声ファイルを新しい順に列挙する。"""
    roots = default_roots() if roots is None else roots
    found: list[dict] = []
    for source in SOURCE_NAMES:
        root = roots.get(source)
        if root is None or not root.is_dir():
            continue
        root_resolved = root.resolve()
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in AUDIO_EXTENSIONS:
                continue
            try:
                resolved = path.resolve()
                rel = resolved.relative_to(root_resolved)
                stat = resolved.stat()
            except (OSError, ValueError):
                continue
            found.append({
                "value": f"{source}:{rel.as_posix()}",
                "source": source,
                "path": rel.as_posix(),
                "mtime": stat.st_mtime,
                "size": stat.st_size,
            })
    found.sort(key=lambda item: item["mtime"], reverse=True)
    return found[:limit]


def resolve_audio_value(value: str,
                        roots: dict[str, Path] | None = None) -> Path:
    """選択値を実パスへ変換する。対象フォルダ外は拒否する。"""
    if not value or ":" not in value:
        raise ValueError(
            "音声ファイルが選ばれていません。更新ボタンを押して一覧から選んでください。")
    source, rel = value.split(":", 1)
    roots = default_roots() if roots is None else roots
    root = roots.get(source)
    if root is None:
        raise ValueError(f"不明な音声フォルダです: {source}")
    root_resolved = root.resolve()
    path = (root_resolved / rel).resolve()
    try:
        path.relative_to(root_resolved)
    except ValueError:
        raise ValueError("対象フォルダ外のファイルは選べません。") from None
    if path.suffix.lower() not in AUDIO_EXTENSIONS:
        raise ValueError(f"対応していない音声形式です: {path.suffix}")
    if not path.is_file():
        raise FileNotFoundError(
            f"音声ファイルが見つかりません: {value}（更新ボタンで一覧を取り直してください）")
    return path


def _load_with_wave(path: Path):
    """標準ライブラリだけでPCM WAVを読む（フォールバック）。"""
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    if width == 1:
        values = [(b - 128) / 128.0 for b in frames]
    elif width == 2:
        values = [v / 32768.0 for v in struct.unpack(f"<{len(frames) // 2}h", frames)]
    elif width == 3:
        values = []
        for i in range(0, len(frames), 3):
            values.append(int.from_bytes(frames[i:i + 3], "little", signed=True)
                          / 8388608.0)
    elif width == 4:
        values = [v / 2147483648.0
                  for v in struct.unpack(f"<{len(frames) // 4}i", frames)]
    else:
        raise ValueError(f"対応していないWAVサンプル幅です: {width}")
    per_channel = [values[ch::channels] for ch in range(channels)]
    return per_channel, rate


def load_audio_file(path: Path) -> dict:
    """ComfyUI AUDIO形式 ``{waveform: [1, C, S], sample_rate}`` で返す。"""
    import torch

    waveform = None
    sample_rate = None
    errors: list[str] = []

    try:
        import torchaudio
        waveform, sample_rate = torchaudio.load(str(path))
        waveform = waveform.to(dtype=torch.float32).unsqueeze(0)
    except Exception as exc:  # torchaudio無し・形式非対応時は次へ
        errors.append(f"torchaudio: {exc}")
        waveform = None

    if waveform is None:
        try:
            import soundfile as sf
            data, sample_rate = sf.read(str(path), always_2d=True,
                                        dtype="float32")
            # data: [samples, channels] -> [1, channels, samples]
            waveform = torch.tensor(data.T.tolist(), dtype=torch.float32)
            waveform = waveform.reshape(1, data.shape[1], data.shape[0])
        except Exception as exc:
            errors.append(f"soundfile: {exc}")
            waveform = None

    if waveform is None and path.suffix.lower() == ".wav":
        per_channel, sample_rate = _load_with_wave(path)
        frames = len(per_channel[0]) if per_channel else 0
        waveform = torch.tensor([per_channel], dtype=torch.float32)
        waveform = waveform.reshape(1, len(per_channel), frames)

    if waveform is not None and int(waveform.shape[2]) == 0:
        raise ValueError(f"音声ファイルが空です: {path.name}")
    if waveform is None:
        raise RuntimeError(
            f"音声ファイルを読み込めませんでした: {path.name} ({'; '.join(errors)})")
    return {"waveform": waveform, "sample_rate": int(sample_rate)}
