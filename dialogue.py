"""エロいセリフ生成コア（依存なし）。

dialogue_library.json の自作テンプレートから、人格×フェーズ×行為×強度で
フィルタして seed 再現可能な抽選を行う。LLMは使わない。

構成は「喘ぎ + セリフ + 喘ぎ」を基本とし、目標秒数からモーラ数を
見積もって要素数を調整する（約3.6モーラ/秒）。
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
    # 強度上限は緩和しない（softで淫語レベルを出さないため）。
    # 候補が無い場合は喘ぎのみで構成する。
    # 強度に近いものを優先（同レベルがあればそこから抽選）
    exact = [l for l in pool if int(l.get("level", 0)) == level]
    main_line = _pick(rng, exact, pool)
    main_text = main_line["text"] if main_line else None

    if occupied and act != "any":
        moans = library.get("moans_occupied", ["んぐっ……"])
    else:
        moans = library.get("moans", {}).get(phase, ["あんっ……"])
    # タグと「……」の間も尺を取るため、素の発話より少なめに見積もる。
    target_mora = max(6, int(duration_sec * 3.6))
    # male_line / extra_text も尺に含める
    male_text = rng.choice(library.get("male_lines", ["……"])) if male_line else ""
    reserved = _mora(male_text) if male_text else 0
    if extra_text.strip():
        reserved += _mora(extra_text.strip())
    if main_text is None:
        main_text = rng.choice(moans)
    elif target_mora <= 12 and pool:
        # 短い尺では短い主セリフを選ぶ
        short_pool = [l for l in pool
                      if _mora(l["text"]) <= max(8, target_mora - reserved)]
        if short_pool:
            main_text = rng.choice(short_pool)["text"]
    parts: list[str] = []
    if include_moan and target_mora > 12:
        parts.append(rng.choice(moans))
    parts.append(main_text)
    # 目標モーラ数に最も近づく要素だけを足す（大きく超えない）。
    used = {main_text}
    guard = 0
    while _mora("".join(parts)) + reserved < target_mora * 0.9 and guard < 40:
        guard += 1
        current = _mora("".join(parts)) + reserved
        candidates: list[str] = []
        if include_moan:
            candidates += [m for m in moans if m != parts[-1]]
        fresh = [l["text"] for l in pool if l["text"] not in used]
        # 長い尺では候補が尽きたら再利用を許す（直前と同文は避ける）
        candidates += fresh or [l["text"] for l in pool
                                if l["text"] != parts[-1]]
        if not candidates:
            break
        rng.shuffle(candidates)
        # 目標を5%以上超える候補は避け、その中で目標に近いものを選ぶ。
        fitting = [c for c in candidates
                   if current + _mora(c) <= target_mora * 1.05]
        if not fitting:
            break
        nxt = min(fitting, key=lambda c: abs(target_mora - (current + _mora(c))))
        used.add(nxt)
        parts.append(nxt)
    # 主セリフ自体が長い場合は、追加要素を削って尺に寄せる。
    while len(parts) > 2 and _mora("".join(parts)) > target_mora * 1.15:
        parts.pop()

    dialogue = "".join(parts)
    if male_line:
        dialogue = f"「{male_text}」{dialogue}"
    if extra_text.strip():
        dialogue = dialogue + extra_text.strip()

    p = personas[persona]
    tts_text = dialogue
    if include_tag:
        # 公式ガイドの成人向け作法に合わせる:
        # - 先頭は音系タグ、その後にdeliveryタグ
        # - ほぼ全てのフレーズ間に喘ぎ・吐息系eventタグ
        # - 流暢な文ではなく「、」「……」で途切れる発話にする
        # - 末尾にも音系タグを置く
        # 10秒前後で7〜9個程度のfree-formタグを目標にする。
        events = list(library.get("event_tags", {}).get(phase, []))
        rng.shuffle(events)
        event_index = 0

        def next_event() -> str:
            nonlocal event_index
            if not events:
                return ""
            ev = events[event_index % len(events)]
            event_index += 1
            return ev

        # 句点を途切れに変え、読点・感嘆符・三点リーダ単位で分割する。
        # 公式目安（8〜15秒で10秒あたり4〜7タグ）に合わせ、
        # 全境界ではなく均等に選んだ境界へeventタグを置く。
        body = dialogue.replace("。", "……")
        segments = [
            seg for seg in re.findall(
                r"[^、！？…]+(?:……[！？]?|…[！？]?|[、！？])?", body
            ) if seg
        ]
        boundaries = [
            i for i, seg in enumerate(segments[:-1])
            if seg[-1] in "、！？…"
        ]
        target_total = max(5, min(10, round(duration_sec * 0.7)))
        internal_budget = max(1, target_total - 3)  # opening + delivery + closing
        if len(boundaries) > internal_budget:
            chosen = {
                boundaries[round((j + 0.5) * len(boundaries) / internal_budget - 0.5)]
                for j in range(internal_budget)
            }
        else:
            chosen = set(boundaries)
        out: list[str] = []
        for i, seg in enumerate(segments):
            out.append(seg)
            if i in chosen:
                out.append(next_event())
        body = "".join(out)

        delivery = (
            p.get("delivery_tags", {}).get(phase)
            or p.get("delivery_tag", "")
        )
        opening = library.get("opening_tags", {}).get(phase, "")
        closing = library.get("closing_tags", {}).get(phase, "")
        scope = library.get("tags", {}).get(phase, "")
        core = f"{delivery}{body}{closing}"
        if scope:
            core = f"<{scope}>{core}</{scope}>"
        tts_text = f"{opening}{core}"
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
