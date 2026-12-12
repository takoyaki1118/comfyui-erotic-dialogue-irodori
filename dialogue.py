"""エロいセリフ生成コア（依存なし）。

dialogue_library.json の自作テンプレートから、人格×フェーズ×行為×強度で
フィルタして seed 再現可能な抽選を行う。LLMは使わない。

構成は「喘ぎ + セリフ + 喘ぎ」を基本とし、目標秒数からモーラ数を
見積もって要素数を調整する（約4モーラ/秒）。
口が塞がる行為（フェラ等）では非言語系セリフのみを選ぶ。
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

LIBRARY_PATH = Path(__file__).resolve().parent / "dialogue_library.json"

PERSONAS = ["random", "amae", "chijo", "seiso", "queen", "maso"]
PHASES = ["intro", "foreplay", "main", "climax", "after"]
INTENSITIES = ["soft", "normal", "hardcore"]
_LEVEL = {"soft": 0, "normal": 1, "hardcore": 2}


def load_library(path: Path | None = None) -> dict:
    return json.loads((path or LIBRARY_PATH).read_text(encoding="utf-8"))


def acts(library: dict) -> list[str]:
    return list(library.get("acts", ["any"]))


def _mora(text: str) -> int:
    """ざっくりしたモーラ数（小さい仮名と記号を除く文字数）。"""
    t = re.sub(r"[ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ…、。！？\s\[\]a-zA-Z]", "", text)
    return max(1, len(t))


@dataclass
class DialogueResult:
    dialogue_ja: str
    tts_text: str
    voice_caption: str
    style_caption: str
    status: str
    seed: int


def _pick(rng: random.Random, items: list, fallback: list | None = None):
    pool = items or (fallback or [])
    return rng.choice(pool) if pool else None


def generate(library: dict, *, persona: str = "random", phase: str = "main",
             act: str = "any", intensity: str = "normal", seed: int = 0,
             duration_sec: float = 10.0, include_moan: bool = True,
             include_tag: bool = True, male_line: bool = False,
             extra_text: str = "") -> DialogueResult:
    rng = random.Random(f"dialogue:{seed}:{persona}:{phase}:{act}:{intensity}")
    personas = library["personas"]
    if persona == "random" or persona not in personas:
        persona = rng.choice(list(personas))
    if phase not in PHASES:
        phase = "main"
    level = _LEVEL.get(intensity, 1)
    occupied = act in set(library.get("mouth_occupied_acts", []))

    def matches(line: dict, *, relax_persona=False, relax_act=False,
                relax_level=False) -> bool:
        if phase not in line.get("phases", []):
            return False
        if not relax_persona and persona not in line.get("personas", []):
            return False
        if not relax_act and act != "any":
            line_acts = line.get("acts", ["any"])
            if act not in line_acts and "any" not in line_acts:
                return False
        if not relax_level and int(line.get("level", 0)) > level:
            return False
        mouth = line.get("mouth", "any")
        if occupied and mouth == "free":
            return False
        if occupied and act != "any" and mouth != "occupied":
            # 口が塞がる行為では非言語系のみ（ただし act=any 指定時は通常文も可）
            return False
        return True

    lines = library.get("lines", [])
    pool = [l for l in lines if matches(l)]
    if not pool:
        pool = [l for l in lines if matches(l, relax_persona=True)]
    if not pool:
        pool = [l for l in lines if matches(l, relax_persona=True, relax_act=True)]
    if not pool:
        pool = [l for l in lines if matches(l, relax_persona=True, relax_act=True,
                                            relax_level=True)]
    # 強度に近いものを優先（同レベルがあればそこから抽選）
    exact = [l for l in pool if int(l.get("level", 0)) == level]
    main_line = _pick(rng, exact, pool)
    main_text = main_line["text"] if main_line else "あんっ……"

    if occupied and act != "any":
        moans = library.get("moans_occupied", ["んぐっ……"])
    else:
        moans = library.get("moans", {}).get(phase, ["あんっ……"])
    target_mora = max(6, int(duration_sec * 4))
    parts: list[str] = []
    if include_moan:
        parts.append(rng.choice(moans))
    parts.append(main_text)
    # 尺が余る場合は喘ぎ／追加セリフで埋める（重複回避）
    used = {main_text}
    guard = 0
    while _mora("".join(parts)) < target_mora * 0.75 and guard < 8:
        guard += 1
        if include_moan and rng.random() < 0.6:
            m = rng.choice(moans)
            if m not in parts:
                parts.append(m)
            continue
        extra_pool = [l for l in pool if l["text"] not in used]
        if not extra_pool:
            break
        nxt = rng.choice(extra_pool)["text"]
        used.add(nxt)
        parts.append(nxt)
    if include_moan and phase in ("main", "climax") and rng.random() < 0.7:
        tail = rng.choice(moans)
        if tail not in parts:
            parts.append(tail)

    dialogue = "".join(parts)
    if male_line:
        male = rng.choice(library.get("male_lines", ["……"]))
        dialogue = f"「{male}」{dialogue}"
    if extra_text.strip():
        dialogue = dialogue + extra_text.strip()

    tag = library.get("tags", {}).get(phase, "") if include_tag else ""
    tts_text = f"{tag}{dialogue}" if tag else dialogue

    p = personas[persona]
    status = (f"persona={persona} phase={phase} act={act} intensity={intensity} "
              f"seed={seed} mora~{_mora(dialogue)} target~{target_mora}")
    return DialogueResult(
        dialogue_ja=dialogue,
        tts_text=tts_text,
        voice_caption=p.get("voice_caption", ""),
        style_caption=p.get("style_caption", ""),
        status=status,
        seed=int(seed),
    )
