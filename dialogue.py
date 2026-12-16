"""エロいセリフ生成コア（依存なし）。

NSFW Prompt Builder の play_id（``act:<id>@<phase>`` /
``preset:<id>@<phase>``）を受け取り、行為・フェーズ・口占有・単体・
射精先などの文脈に合うセリフを優先して抽選する。LLMは使わない。

単体利用では act と Builder形式フェーズ（ph_intro等）だけでも指定できる。
構成は「喘ぎ + セリフ + 喘ぎ」を基本とし、目標秒数からモーラ数を
見積もって要素数を調整する（約3.6モーラ/秒）。
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

LIBRARY_PATH = Path(__file__).resolve().parent / "dialogue_library.json"

PERSONAS = ["random", "amae", "chijo", "seiso", "queen", "maso"]
PHASES = ["intro", "foreplay", "main", "climax", "after"]
BUILDER_PHASES = ["auto", "ph_intro", "ph_main", "ph_climax", "ph_after"]
INTENSITIES = ["auto", "soft", "normal", "hardcore"]
_LEVEL = {"soft": 0, "normal": 1, "hardcore": 2}
_AUTO_LEVEL = {"intro": 1, "foreplay": 1, "main": 2, "climax": 2, "after": 1}
# Builderの導入フェーズでも、刺激が始まっている行為は前戯として扱う。
_FOREPLAY_INTRO_ACTS = {
    "breast_grope", "nipple_suck", "nipple_play", "fingering",
    "cunnilingus", "clit_play", "toy_play", "spanking", "face_sitting",
    "sixty_nine",
}


def load_library(path: Path | None = None) -> dict:
    return json.loads((path or LIBRARY_PATH).read_text(encoding="utf-8"))


def acts(library: dict) -> list[str]:
    return list(library.get("acts", ["any"]))


def play_options(library: dict) -> list[str]:
    """簡素化UI用。Builder接続時はplay_idがこちらを上書きする。"""
    return ["random"] + [a for a in acts(library) if a != "any"]


def random_play(library: dict, seed: int = 0) -> tuple[str, str]:
    """単体利用のrandom用に、成立する行為＋Builderフェーズを選ぶ。"""
    act_phases = library.get("builder_act_phases") or {}
    choices = [(act, phase) for act, phases in act_phases.items()
               for phase in phases]
    if not choices:
        return "any", "ph_main"
    return random.Random(f"dialogue-random-play:{seed}").choice(choices)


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
    play_id: str = ""
    act: str = "any"
    phase: str = "main"
    builder_phase: str = ""
    match: str = "generic"
    contexts: list = field(default_factory=list)


@dataclass
class ResolvedPlay:
    play_id: str
    preset_id: str
    act: str
    builder_phase: str
    phase: str
    contexts: set


def _dialogue_phase(builder_phase: str, act: str) -> str:
    if builder_phase == "ph_intro":
        return "foreplay" if act in _FOREPLAY_INTRO_ACTS else "intro"
    return {
        "ph_main": "main",
        "ph_climax": "climax",
        "ph_after": "after",
    }.get(builder_phase, "main")


def resolve_play(library: dict, *, play_id: str = "", act: str = "any",
                 phase: str = "auto") -> ResolvedPlay:
    """Builderのplay_id、または単体のact/phase指定を内部形式へ解決する。"""
    raw = (play_id or "").strip()
    preset_id = ""
    resolved_act = (act or "any").strip() or "any"
    builder_phase = ""
    contexts: set[str] = set()

    if raw:
        body, sep, phase_part = raw.partition("@")
        if sep and phase_part in BUILDER_PHASES[1:]:
            builder_phase = phase_part
        elif sep and phase_part in PHASES:
            # 手入力された内部フェーズも受ける
            builder_phase = {
                "intro": "ph_intro", "foreplay": "ph_intro", "main": "ph_main",
                "climax": "ph_climax", "after": "ph_after",
            }[phase_part]
        if body.startswith("preset:"):
            preset_id = body.split(":", 1)[1]
        elif body.startswith("act:"):
            resolved_act = body.split(":", 1)[1]
        elif body in (library.get("builder_play_map") or {}):
            preset_id = body
        else:
            resolved_act = body

    if preset_id:
        info = (library.get("builder_play_map") or {}).get(preset_id)
        if info is None:
            raise ValueError(f"未知のBuilder preset play_id: {preset_id}")
        resolved_act = info["act"]
        builder_phase = builder_phase or info.get("phase", "")
        contexts.update(info.get("contexts") or [])
        canonical = f"preset:{preset_id}@{builder_phase}"
    else:
        if resolved_act != "any" and resolved_act not in acts(library):
            raise ValueError(f"未知のact/play_id: {resolved_act}")
        canonical = raw if raw.startswith("act:") else ""

    requested = (phase or "auto").strip()
    if requested in BUILDER_PHASES[1:]:
        builder_phase = requested
        dialogue_phase = _dialogue_phase(builder_phase, resolved_act)
    elif requested in PHASES:
        dialogue_phase = requested
        builder_phase = builder_phase or {
            "intro": "ph_intro", "foreplay": "ph_intro", "main": "ph_main",
            "climax": "ph_climax", "after": "ph_after",
        }[requested]
    elif builder_phase:
        dialogue_phase = _dialogue_phase(builder_phase, resolved_act)
    else:
        builder_phase = "ph_main"
        dialogue_phase = "main"

    if resolved_act in set(library.get("mouth_occupied_acts", [])):
        contexts.add("mouth_occupied")
    if not canonical and resolved_act != "any":
        canonical = f"act:{resolved_act}@{builder_phase}"
    return ResolvedPlay(
        play_id=canonical,
        preset_id=preset_id,
        act=resolved_act,
        builder_phase=builder_phase,
        phase=dialogue_phase,
        contexts=contexts,
    )


def generate(library: dict, *, persona: str = "random", phase: str = "auto",
             act: str = "any", play_id: str = "", intensity: str = "auto",
             seed: int = 0, duration_sec: float = 10.0,
             include_moan: bool = True, include_tag: bool = True,
             male_line: bool = False, extra_text: str = "") -> DialogueResult:
    resolved = resolve_play(library, play_id=play_id, act=act, phase=phase)
    act = resolved.act
    phase = resolved.phase
    occupied = "mouth_occupied" in resolved.contexts
    rng = random.Random(
        f"dialogue:{seed}:{persona}:{resolved.play_id}:{act}:{phase}:{intensity}")
    personas = library["personas"]
    requested_persona = persona if persona in personas else "random"
    if intensity in _LEVEL:
        level_cap = _LEVEL[intensity]
        target_level = level_cap
    else:
        intensity = "auto"
        level_cap = 2
        target_level = _AUTO_LEVEL.get(phase, 1)
    related = set((library.get("related_acts") or {}).get(act, []))

    def score(line: dict):
        """Noneは除外。数値が大きいほどプレイ文脈に合う。"""
        if phase not in line.get("phases", []):
            return None, "phase_mismatch"
        line_level = int(line.get("level", 0))
        if line_level > level_cap:
            return None, "level_mismatch"
        mouth = line.get("mouth", "any")
        if occupied and mouth != "occupied":
            return None, "mouth_mismatch"
        if not occupied and mouth == "occupied":
            return None, "mouth_mismatch"

        line_play_ids = set(line.get("play_ids") or [])
        if line_play_ids and resolved.preset_id not in line_play_ids:
            return None, "preset_only"
        line_contexts = set(line.get("contexts") or [])
        # 文脈専用セリフは、同じ文脈のときだけ使う。
        if line_contexts and not line_contexts.issubset(resolved.contexts):
            return None, "context_mismatch"
        if "no_insertion" in resolved.contexts and not line.get("play_ids"):
            if any(word in line.get("text", "") for word in (
                    "中、", "中で", "奥まで", "深く", "入って", "入れ", "突いて", "子宮")):
                return None, "no_insertion_mismatch"

        value = 0
        match = "generic"
        if resolved.preset_id and resolved.preset_id in line_play_ids:
            value += 100
            match = "exact_preset"
        line_acts = set(line.get("acts") or ["any"])
        if act != "any" and act in line_acts:
            value += 50
            if match == "generic":
                match = "exact_act"
        elif act != "any" and line_acts & related:
            value += 25
            match = "related_act"
        elif "any" in line_acts:
            value += 5
        elif act != "any":
            return None, "act_mismatch"
        if line_contexts:
            value += 20
        if requested_persona != "random":
            if requested_persona in line.get("personas", []):
                value += 15
            else:
                value -= 10
        # 強度は上限を守りつつ、フェーズに合う濃さを優先する。
        value += 10 - abs(target_level - line_level) * 4
        return value, match

    scored = []
    for line in library.get("lines", []):
        value, match = score(line)
        if value is not None:
            scored.append((value, match, line))
    if not scored:
        # フェーズだけ緩める。行為・口占有・文脈の不一致は緩めない。
        for line in library.get("lines", []):
            if occupied and line.get("mouth", "any") != "occupied":
                continue
            if int(line.get("level", 0)) > level_cap:
                continue
            line_acts = set(line.get("acts") or ["any"])
            if act != "any" and act not in line_acts and "any" not in line_acts:
                continue
            if line.get("play_ids") and resolved.preset_id not in line["play_ids"]:
                continue
            if set(line.get("contexts") or []) - resolved.contexts:
                continue
            scored.append((0, "phase_fallback", line))

    main_line = None
    match = "moan_only"
    scored_pool: list[tuple[int, dict]] = []
    if scored:
        best = max(value for value, _match, _line in scored)
        # 主セリフは最上位帯だけから選ぶ。汎用セリフが行為専用セリフを
        # 押しのけない。追加セリフは下位帯も候補に残し、同じ文の反復を避ける。
        top = [(value, m, line) for value, m, line in scored
               if value >= best - 4]
        _value, match, main_line = rng.choice(top)
        scored_pool = [(value, line) for value, _m, line in scored]

    if requested_persona != "random":
        persona = requested_persona
    elif main_line and main_line.get("personas"):
        persona = rng.choice(main_line["personas"])
    else:
        persona = rng.choice(list(personas))
    # 追加セリフも同じ人格で話せるものに寄せる。
    persona_pool = [(value, line) for value, line in scored_pool
                    if persona in line.get("personas", [])]
    if persona_pool:
        scored_pool = persona_pool
    pool = [line for _value, line in scored_pool]

    if occupied:
        moans = library.get("moans_occupied", ["んぐっ……"])
    else:
        moans = library.get("moans", {}).get(phase, ["あんっ……"])
    target_mora = max(6, int(duration_sec * 3.6))
    male_text = rng.choice(library.get("male_lines", ["……"])) if male_line else ""
    reserved = _mora(male_text) if male_text else 0
    if extra_text.strip():
        reserved += _mora(extra_text.strip())

    main_text = main_line["text"] if main_line else rng.choice(moans)
    if target_mora <= 12 and scored_pool:
        best = max(value for value, _line in scored_pool)
        short_pool = [line for value, line in scored_pool
                      if value >= best - 4
                      and _mora(line["text"]) <= max(8, target_mora - reserved)]
        if short_pool:
            main_text = rng.choice(short_pool)["text"]

    parts: list[str] = []
    if include_moan and target_mora > 12:
        parts.append(rng.choice(moans))
    parts.append(main_text)
    used = {main_text}
    guard = 0
    while _mora("".join(parts)) + reserved < target_mora * 0.9 and guard < 40:
        guard += 1
        current = _mora("".join(parts)) + reserved
        candidates: list[tuple[int, str]] = []
        if include_moan:
            candidates += [(45, m) for m in moans if m != parts[-1]]
        fresh = [(value, line["text"]) for value, line in scored_pool
                 if line["text"] not in used]
        candidates += fresh or [(value, line["text"])
                                for value, line in scored_pool
                                if line["text"] != parts[-1]]
        if not candidates:
            break
        rng.shuffle(candidates)
        fitting = [(value, c) for value, c in candidates
                   if current + _mora(c) <= target_mora * 1.05]
        if not fitting:
            break
        # 文脈適合度が高い候補を優先し、その中で尺に近いものを選ぶ。
        best_candidate = max(value for value, _c in fitting)
        fitting = [(value, c) for value, c in fitting
                   if value >= best_candidate - 15]
        _value, nxt = min(
            fitting,
            key=lambda item: abs(target_mora - (current + _mora(item[1]))))
        used.add(nxt)
        parts.append(nxt)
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
        internal_budget = max(1, target_total - 3)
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

        delivery = p.get("delivery_tags", {}).get(phase) or p.get("delivery_tag", "")
        opening = library.get("opening_tags", {}).get(phase, "")
        closing = library.get("closing_tags", {}).get(phase, "")
        scope = library.get("tags", {}).get(phase, "")
        core = f"{delivery}{body}{closing}"
        if scope:
            core = f"<{scope}>{core}</{scope}>"
        tts_text = f"{opening}{core}"

    contexts_text = ",".join(sorted(resolved.contexts)) or "-"
    status = (
        f"play_id={resolved.play_id or '-'} act={act} "
        f"builder_phase={resolved.builder_phase} phase={phase} "
        f"persona={persona} intensity={intensity} match={match} "
        f"contexts={contexts_text} seed={seed} "
        f"mora~{_mora(dialogue)} target~{target_mora}")
    return DialogueResult(
        dialogue_ja=dialogue,
        tts_text=tts_text,
        voice_caption=p.get("voice_caption", ""),
        style_caption=p.get("style_caption", ""),
        status=status,
        seed=int(seed),
        play_id=resolved.play_id,
        act=act,
        phase=phase,
        builder_phase=resolved.builder_phase,
        match=match,
        contexts=sorted(resolved.contexts),
    )
