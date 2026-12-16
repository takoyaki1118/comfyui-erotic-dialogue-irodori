"""ComfyUIスタブでノード登録・スキーマ・実行経路を検証する。

torch / comfy_api が無い環境でも回るよう最小スタブを差し込む。
実ComfyUI・実モデルでの生成は未検証（README参照）。
"""
import importlib.util
import stat
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class _IOType:
    def __init__(self, kind):
        self.kind = kind

    def Input(self, name, **kwargs):
        return ("input", self.kind, name, kwargs)

    def Output(self, name, **kwargs):
        return ("output", self.kind, name, kwargs)


class _Schema:
    def __init__(self, node_id, display_name, category, description, inputs, outputs):
        self.node_id = node_id
        self.display_name = display_name
        self.category = category
        self.inputs = inputs
        self.outputs = outputs


class _NodeOutput(tuple):
    def __new__(cls, *args):
        return super().__new__(cls, args)


def _install_stubs():
    io = types.SimpleNamespace(
        Schema=_Schema, NodeOutput=_NodeOutput,
        Combo=_IOType("combo"), String=_IOType("string"),
        Int=_IOType("int"), Float=_IOType("float"),
        Boolean=_IOType("boolean"), Audio=_IOType("audio"))

    class ComfyNode:
        pass

    class ComfyExtension:
        pass

    io.ComfyNode = ComfyNode
    latest = types.ModuleType("comfy_api.latest")
    latest.io = io
    latest.ComfyExtension = ComfyExtension
    api = types.ModuleType("comfy_api")
    api.latest = latest
    sys.modules.setdefault("comfy_api", api)
    sys.modules["comfy_api.latest"] = latest

    # 最小torchスタブ（tensor/reshapeのみ）
    class FakeTensor:
        def __init__(self, data):
            self.data = data

        def reshape(self, *shape):
            self.shape = shape
            return self

    torch = types.ModuleType("torch")
    torch.tensor = lambda data, dtype=None: FakeTensor(data)
    torch.float32 = "float32"
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    sys.modules.setdefault("torch", torch)


def load_package():
    _install_stubs()
    spec = importlib.util.spec_from_file_location(
        "erotic_dialogue_irodori", ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["erotic_dialogue_irodori"] = pkg
    spec.loader.exec_module(pkg)
    return pkg


def test_registration_and_schema():
    pkg = load_package()
    assert set(pkg.NODE_CLASS_MAPPINGS) == {
        "EroticDialogueJA", "IrodoriTTSGenerateSlim", "EroticDialogueVoiceJA",
        "GeneratedAudioReferencePicker"}
    for node_id, cls in pkg.NODE_CLASS_MAPPINGS.items():
        schema = cls.define_schema()
        assert schema.node_id == node_id
        names = [i[2] for i in schema.inputs]
        assert len(names) == len(set(names)), f"duplicate inputs: {names}"
    dialogue_names = [i[2] for i in pkg.NODE_CLASS_MAPPINGS[
        "EroticDialogueJA"].define_schema().inputs]
    assert dialogue_names == ["play_id", "play", "phase", "duration_sec", "seed"]
    voice_names = [i[2] for i in pkg.NODE_CLASS_MAPPINGS[
        "EroticDialogueVoiceJA"].define_schema().inputs]
    assert voice_names == [
        "play_id", "play", "phase", "duration_sec", "seed",
        "reference_audio", "voice_caption", "style_caption", "backend"]


def test_dialogue_node_execute():
    pkg = load_package()
    out = pkg.NODE_CLASS_MAPPINGS["EroticDialogueJA"].execute(
        play_id="preset:vaginal_cowgirl@ph_main", seed=5)
    dialogue, tts_text, voice_caption, style_caption, status = out
    assert dialogue.strip() and tts_text.strip()
    assert voice_caption and style_caption and "seed=5" in status


def test_combined_node_with_fake_binary():
    pkg = load_package()
    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp) / "irodori-cpu"
        fake.write_text(
            "#!/usr/bin/env python3\n"
            "import sys, wave, struct\n"
            "args = sys.argv[1:]\n"
            "out = args[args.index('-o') + 1]\n"
            "w = wave.open(out, 'wb')\n"
            "w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000)\n"
            "w.writeframes(struct.pack('<9600h', *([500] * 9600)))\n"
            "w.close()\n")
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        out = pkg.NODE_CLASS_MAPPINGS["EroticDialogueVoiceJA"].execute(
            play_id="act:vaginal@ph_main", backend="cpu_binary",
            cpu_model="irodori-tts-v5", voice_caption="", style_caption="",
            reference_audio=None, seed=3, binary_path=str(fake),
            cpu_precision="int8", threads=2)
        audio, dialogue, tts_text, status = out
        assert audio["sample_rate"] == 48000
        assert len(audio["waveform"].data) == 9600
        assert dialogue.strip() and "cpu_binary" in status


def test_combined_node_minimal_kwargs():
    """ComfyUIは未接続optional入力を渡さない。最小kwargsでも動くこと（Colab実機で発見）。"""
    pkg = load_package()
    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp) / "irodori-cpu"
        fake.write_text(
            "#!/usr/bin/env python3\n"
            "import sys, wave, struct\n"
            "args = sys.argv[1:]\n"
            "out = args[args.index('-o') + 1]\n"
            "w = wave.open(out, 'wb')\n"
            "w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000)\n"
            "w.writeframes(struct.pack('<4800h', *([500] * 4800)))\n"
            "w.close()\n")
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        out = pkg.NODE_CLASS_MAPPINGS["EroticDialogueVoiceJA"].execute(
            play="vaginal", phase="ph_main", backend="cpu_binary",
            binary_path=str(fake), seed=3)
        audio, dialogue, tts_text, status = out
        assert audio["sample_rate"] == 48000 and dialogue.strip()



def test_reference_audio_picker():
    import importlib
    import os
    import struct
    import time
    import wave

    pkg = load_package()
    ref = importlib.import_module("erotic_dialogue_irodori.reference_audio")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        output = root / "output" / "audio"
        output.mkdir(parents=True)
        input_dir = root / "input"
        input_dir.mkdir()

        def write_wav(path, frames):
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(48000)
                wav.writeframes(struct.pack(f"<{frames}h", *([500] * frames)))

        old = output / "old.wav"
        new = output / "new.flac"
        write_wav(old, 4800)
        write_wav(new, 9600)  # 中身はWAVだが一覧の拡張子判定用
        (output / "ignore.txt").write_text("x")
        now = time.time()
        os.utime(old, (now - 100, now - 100))
        os.utime(new, (now, now))

        roots = {"output": root / "output", "input": input_dir}
        files = ref.list_audio_files(roots)
        assert [f["value"] for f in files] == [
            "output:audio/new.flac", "output:audio/old.wav"]

        # フォルダ外参照は拒否
        try:
            ref.resolve_audio_value("output:../secret.wav", roots)
            raise AssertionError("path traversal was not rejected")
        except ValueError:
            pass

        # ノード実行（default_rootsを差し替え）
        original = ref.default_roots
        ref.default_roots = lambda: roots
        try:
            picker = pkg.NODE_CLASS_MAPPINGS["GeneratedAudioReferencePicker"]
            audio, status = picker.execute(audio_file="output:audio/old.wav")
            assert audio["sample_rate"] == 48000
            assert audio["waveform"].shape == (1, 1, 4800)
            assert "reference=output:audio/old.wav" in status
            assert picker.fingerprint_inputs(
                audio_file="output:audio/old.wav").startswith(
                    "output:audio/old.wav:")
        finally:
            ref.default_roots = original

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all stub tests passed")


def test_reference_audio_picker():
    import importlib
    import os
    import struct
    import time
    import wave

    pkg = load_package()
    ref = importlib.import_module("erotic_dialogue_irodori.reference_audio")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        output = root / "output" / "audio"
        output.mkdir(parents=True)
        input_dir = root / "input"
        input_dir.mkdir()

        def write_wav(path, frames):
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(48000)
                wav.writeframes(struct.pack(f"<{frames}h", *([500] * frames)))

        old = output / "old.wav"
        new = output / "new.flac"
        write_wav(old, 4800)
        write_wav(new, 9600)  # 中身はWAVだが一覧の拡張子判定用
        (output / "ignore.txt").write_text("x")
        now = time.time()
        os.utime(old, (now - 100, now - 100))
        os.utime(new, (now, now))

        roots = {"output": root / "output", "input": input_dir}
        files = ref.list_audio_files(roots)
        assert [f["value"] for f in files] == [
            "output:audio/new.flac", "output:audio/old.wav"]

        # フォルダ外参照は拒否
        try:
            ref.resolve_audio_value("output:../secret.wav", roots)
            raise AssertionError("path traversal was not rejected")
        except ValueError:
            pass

        # ノード実行（default_rootsを差し替え）
        original = ref.default_roots
        ref.default_roots = lambda: roots
        try:
            picker = pkg.NODE_CLASS_MAPPINGS["GeneratedAudioReferencePicker"]
            audio, status = picker.execute(audio_file="output:audio/old.wav")
            assert audio["sample_rate"] == 48000
            assert audio["waveform"].shape == (1, 1, 4800)
            assert "reference=output:audio/old.wav" in status
            assert picker.fingerprint_inputs(
                audio_file="output:audio/old.wav").startswith(
                    "output:audio/old.wav:")
        finally:
            ref.default_roots = original
