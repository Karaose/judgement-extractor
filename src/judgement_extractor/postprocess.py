from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RawNote:
    pitch: int
    start: float
    end: float
    confidence: float = 1.0


def clean_monophonic_judgements(
    notes: list[RawNote],
    *,
    min_midi: int = 40,
    max_midi: int = 95,
    min_dur: float = 0.07,
    merge_gap: float = 0.045,
    absorb_blip: float = 0.10,
    time_offset: float = -0.1,
) -> list[dict[str, float | int]]:
    """
    Convert raw note events into clean, strictly non-overlapping monophonic
    Karaose judgements: [{"n": int, "s": float, "e": float}, ...].
    """
    filtered = [
        RawNote(
            pitch=int(round(n.pitch)),
            start=max(0.0, float(n.start)),
            end=max(0.0, float(n.end)),
            confidence=float(n.confidence),
        )
        for n in notes
        if min_midi <= int(round(n.pitch)) <= max_midi and n.end > n.start
    ]
    if not filtered:
        return []

    filtered.sort(key=lambda x: (x.start, -x.confidence, -(x.end - x.start)))

    # Resolve polyphonic overlaps into a clean single vocal melody line
    mono: list[RawNote] = []
    for cur in filtered:
        if not mono:
            mono.append(cur)
            continue

        prev = mono[-1]
        if cur.start < prev.end:
            # If cur is completely inside prev, keep higher-confidence note
            if cur.end <= prev.end:
                if cur.confidence > prev.confidence + 0.15 and (cur.end - cur.start) >= min_dur:
                    prev.end = cur.start
                    if prev.end - prev.start < min_dur:
                        mono.pop()
                    mono.append(cur)
                continue
            # Partial overlap: trim previous note cleanly at cur.start
            prev.end = cur.start
            if prev.end - prev.start < min_dur:
                mono.pop()
        mono.append(cur)

    # Drop notes shorter than min_dur
    mono = [n for n in mono if (n.end - n.start) >= min_dur]
    if not mono:
        return []

    # Absorb brief 1-semitone vibrato/portamento blips between identical pitches
    absorbed: list[RawNote] = []
    i = 0
    while i < len(mono):
        cur = mono[i]
        if (
            absorbed
            and i + 1 < len(mono)
            and (cur.end - cur.start) <= absorb_blip
            and absorbed[-1].pitch == mono[i + 1].pitch
            and abs(cur.pitch - absorbed[-1].pitch) == 1
            and (cur.start - absorbed[-1].end) <= 0.05
            and (mono[i + 1].start - cur.end) <= 0.05
        ):
            absorbed[-1].end = mono[i + 1].end
            i += 2
            continue
        absorbed.append(cur)
        i += 1

    # Merge adjacent notes of the same pitch separated by <= merge_gap
    merged: list[RawNote] = []
    for cur in absorbed:
        if (
            merged
            and merged[-1].pitch == cur.pitch
            and (cur.start - merged[-1].end) <= merge_gap
        ):
            merged[-1].end = max(merged[-1].end, cur.end)
        else:
            merged.append(cur)

    # Final formatting, time offset shift, and strict non-overlap guarantee after 3-decimal rounding
    result: list[dict[str, float | int]] = []
    for cur in merged:
        s = max(0.0, round(cur.start + time_offset, 3))
        e = round(cur.end + time_offset, 3)
        if result and s < float(result[-1]["e"]):
            s = float(result[-1]["e"])
        if e - s < min_dur * 0.5 or e <= s:
            continue
        result.append({"n": cur.pitch, "s": s, "e": e})

    return result
