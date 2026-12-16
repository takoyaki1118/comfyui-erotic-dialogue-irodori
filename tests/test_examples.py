"""examples ワークフローJSONの widgets_values 検証。

ComfyUIは widgets_values を位置依存で読むため、個数が合っていても
combo位置に数値が入っていると読み込み時に壊れる（実際に
codec_device 位置へ 3.0 が入っていた事例あり）。スキーマ順序を
ここに固定し、例JSONの値が型・候補に合うかを確認する。
実行: python3 tests/test_examples.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (入力名, 種別) 種別: combo候補タプル / "float" / "int" / "bool" / "str"
# seed は control_after_generate 値が直後に1個入る
DIALOGUE_WIDGETS = [
    ("play", "str"),
    ("phase", ("auto", "ph_intro", "ph_main", "ph_climax", "ph_after")),
    ("duration_sec", "float"),
    ("seed", "seed"),
]
VOICE_WIDGETS = [
    ("voice_caption", "str"),
    ("style_caption", "str"),
    ("backend", ("python", "cpu_binary")),
]
SCHEMAS = {
    "NSFWPromptBuilderJA": [
        ("play", "str"),
        ("phase", ("auto", "ph_intro", "ph_main", "ph_climax", "ph_after")),
        ("seed", "seed"),
    ],
    "EroticDialogueJA": DIALOGUE_WIDGETS,
    "IrodoriTTSGenerateSlim": [("text", "str"), ("seed", "seed")] + VOICE_WIDGETS,
    "EroticDialogueVoiceJA": DIALOGUE_WIDGETS + VOICE_WIDGETS,
    "GeneratedAudioReferencePicker": [("audio_file", "str")],
}

def check_widgets(node_type, values):
    schema = SCHEMAS[node_type]
    pos = 0
    for name, kind in schema:
        assert pos < len(values), f"{node_type}: {name} の値が不足"
        v = values[pos]
        pos += 1
        if kind == "seed":
            assert isinstance(v, int) and not isinstance(v, bool), \
                f"{node_type}.{name}: seed が int でない: {v!r}"
            assert pos < len(values) and values[pos] in (
                "fixed", "increment", "decrement", "randomize"), \
                f"{node_type}.{name}: control値が不正: {values[pos:pos+1]}"
            pos += 1
        elif isinstance(kind, tuple):
            assert v in kind, f"{node_type}.{name}: 候補外の値 {v!r} (候補 {kind})"
        elif kind == "bool":
            assert isinstance(v, bool), f"{node_type}.{name}: bool でない: {v!r}"
        elif kind == "int":
            assert isinstance(v, int) and not isinstance(v, bool), \
                f"{node_type}.{name}: int でない: {v!r}"
        elif kind == "float":
            assert isinstance(v, (int, float)) and not isinstance(v, bool), \
                f"{node_type}.{name}: 数値でない: {v!r}"
        elif kind == "str":
            assert isinstance(v, str), f"{node_type}.{name}: 文字列でない: {v!r}"
    assert pos == len(values), \
        f"{node_type}: widgets_values が {len(values)-pos} 個余っている"


def test_examples_widgets():
    files = sorted((ROOT / "examples").glob("*.json"))
    assert files, "examples/*.json がない"
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        for node in data.get("nodes", []):
            if node["type"] in SCHEMAS:
                try:
                    check_widgets(node["type"], node.get("widgets_values") or [])
                except AssertionError as e:
                    raise AssertionError(f"{f.name}: {e}") from None


if __name__ == "__main__":
    test_examples_widgets()
    print("test_examples: OK")
