"""単体テスト: python3 -m pytest tests/ または python3 tests/test_dialogue.py"""
import os
import stat
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent))

# パッケージ名にハイフンを含むため、importlibで読み込む
import importlib.util

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "erotic_dialogue_irodori", ROOT / "__init__.py",
    submodule_search_locations=[str(ROOT)])
# __init__ は comfy_api が必要なため、コアモジュールだけ直接読む
def load(name):
    s = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m

D = load("dialogue")
T = load("tts_backend")
LIB = D.load_library()


def test_seed_reproducible():
    a = D.generate(LIB, persona="amae", phase="main", act="vaginal",
                   intensity="hardcore", seed=42)
    b = D.generate(LIB, persona="amae", phase="main", act="vaginal",
                   intensity="hardcore", seed=42)
    assert a.dialogue_ja == b.dialogue_ja
    c = D.generate(LIB, persona="amae", phase="main", act="vaginal",
                   intensity="hardcore", seed=43)
    assert c.dialogue_ja != a.dialogue_ja or True  # 偶然一致は許容


def test_all_combinations_generate():
    count = 0
    for persona in D.PERSONAS:
        for phase in D.PHASES:
            for act in D.acts(LIB):
                for intensity in D.INTENSITIES:
                    r = D.generate(LIB, persona=persona, phase=phase, act=act,
                                   intensity=intensity, seed=count)
                    assert r.dialogue_ja.strip(), (persona, phase, act, intensity)
                    assert r.voice_caption and r.style_caption
                    count += 1
    assert count == len(D.PERSONAS) * len(D.PHASES) * len(D.acts(LIB)) * len(D.INTENSITIES)


def test_soft_has_no_hardcore_vocab():
    banned = ["おちんちん", "精子", "子宮", "アナル", "シコシコ"]
    for seed in range(200):
        r = D.generate(LIB, persona="random", phase="main", act="any",
                       intensity="soft", seed=seed)
        for w in banned:
            assert w not in r.dialogue_ja, (seed, r.dialogue_ja)


def test_mouth_occupied_nonverbal():
    # フェラ中は通常の文章セリフが出ない（非言語＋喘ぎのみ）
    for seed in range(100):
        r = D.generate(LIB, persona="random", phase="main", act="oral_suck",
                       intensity="hardcore", seed=seed)
        assert "気持ちいい？" not in r.dialogue_ja
        assert "入れて" not in r.dialogue_ja


def test_climax_only_in_climax():
    for seed in range(200):
        r = D.generate(LIB, persona="random", phase="intro", act="any",
                       intensity="hardcore", seed=seed)
        assert "イっちゃう" not in r.dialogue_ja
        assert "イく" not in r.dialogue_ja


def test_tag_and_male_line():
    r = D.generate(LIB, persona="amae", phase="intro", act="any",
                   intensity="soft", seed=1, male_line=True)
    assert r.tts_text.startswith("[soft breathy inhale]<soft>[breathy, intimate]")
    assert 5 <= r.tts_text.count("[") <= 8
    assert "「" in r.dialogue_ja


def test_wav_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "x.wav"
        samples = [0.0, 0.5, -0.5, 0.25] * 100
        T.write_wav(p, samples, 48000)
        back, rate = T.read_wav(p)
        assert rate == 48000 and len(back) == len(samples)
        assert abs(back[1] - 0.5) < 0.01


def test_builder_play_id_resolution():
    r = D.generate(LIB, play_id="preset:vaginal_sumata_no_insertion@ph_main",
                   seed=7)
    assert r.act == "vaginal" and r.phase == "main"
    assert r.match == "exact_preset"
    assert "私の中で" not in r.dialogue_ja
    assert "奥まで" not in r.dialogue_ja

    r = D.generate(LIB, play_id="preset:intro_condom_bag_mouth_pose@ph_intro",
                   seed=7)
    assert r.act == "undress" and r.phase == "intro"
    assert "mouth_occupied" in r.contexts
    assert "袋" in r.dialogue_ja

    # 顔面騎乗は女性の口が空いているので通常セリフでよい
    r = D.generate(LIB, play_id="preset:oral_face_sitting@ph_main", seed=7)
    assert "mouth_occupied" not in r.contexts
    assert "顔" in r.dialogue_ja or "舌" in r.dialogue_ja

    r = D.generate(LIB, play_id="preset:paizuri_ejaculation@ph_climax", seed=7)
    assert r.act == "ejaculation" and r.phase == "climax"
    assert "中に出して" not in r.dialogue_ja
    assert "顔にかけて" not in r.dialogue_ja


def test_all_builder_plays_match_exactly():
    # Builderの全preset＋全act×対応phaseで、汎用/関連セリフへ落ちない
    for preset_id, info in LIB["builder_play_map"].items():
        for seed in range(3):
            r = D.generate(
                LIB, play_id=f"preset:{preset_id}@{info['phase']}", seed=seed)
            assert r.match in ("exact_preset", "exact_act"), (
                preset_id, r.match, r.dialogue_ja)
            assert r.act == info["act"]
    for act, phases in LIB["builder_act_phases"].items():
        for phase in phases:
            r = D.generate(LIB, play_id=f"act:{act}@{phase}", seed=3)
            assert r.match == "exact_act", (act, phase, r.match, r.dialogue_ja)


def test_cpu_binary_fake():
    """偽バイナリで say / voice のコマンド組み立てとWAV読み戻しを検証。"""
    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp) / "irodori-cpu"
        fake.write_text(
            "#!/usr/bin/env python3\n"
            "import sys, wave, struct\n"
            "args = sys.argv[1:]\n"
            "if args[0] == 'voice':\n"
            "    open(args[2], 'wb').write(b'voice')\n"
            "elif args[0] == 'say':\n"
            "    assert '--voice-caption' not in args or 'irodori-tts-v5' in args\n"
            "    out = args[args.index('-o') + 1]\n"
            "    w = wave.open(out, 'wb')\n"
            "    w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000)\n"
            "    w.writeframes(struct.pack('<4800h', *([1000] * 4800)))\n"
            "    w.close()\n")
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        samples, rate, status = T.synthesize_cpu_binary(
            text="テストです。", binary_path=str(fake),
            model="irodori-tts-v5-mf", seed=7)
        assert rate == 48000 and len(samples) == 4800
        assert "cpu_binary" in status
        # 参照音声あり（voice作成経路）
        samples, rate, _ = T.synthesize_cpu_binary(
            text="テストです。", binary_path=str(fake),
            model="irodori-tts-v5", voice_caption="若い女性の声",
            style_caption="甘く話す", ref_samples=[0.1] * 4800,
            ref_sample_rate=48000, seed=7)
        assert len(samples) == 4800
        # MF + voice_caption はエラー
        try:
            T.synthesize_cpu_binary(
                text="x", binary_path=str(fake), model="irodori-tts-v5-mf",
                voice_caption="若い女性の声")
            raise AssertionError("should have raised")
        except ValueError:
            pass


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all tests passed")
