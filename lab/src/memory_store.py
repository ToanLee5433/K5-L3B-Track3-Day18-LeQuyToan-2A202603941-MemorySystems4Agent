from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from config import DEFAULT_CONFIDENCE_THRESHOLD
from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_SAFE_USER_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_NOISE_LOCATION_MARKERS = (
    "nơi đi họp",
    "đi họp",
    "bay ra họp",
    "công tác",
    "không sống ở",
    "không còn ở",
    "không phải nơi ở",
    "du lịch",
    "ghé qua",
    "ví dụ cũ",
    "đừng lấy",
)
_NEGATED_LOC_PREFIX = (
    "không còn ở",
    "không ở",
    "không sống ở",
    "rời",
    "từ ",
    "lúc đầu",
    "trước đó",
    "đừng nói",
    "ví dụ cũ",
)
_POSITIVE_LOC_PREFIX = (
    "chuyển sang sống ở",
    "chuyển sang ở",
    "sang sống ở",
    "chuyển sang",
    "sang ",
    "hiện tại ở",
    "hiện tại là",
    "hiện ở",
    "đang sống ở",
    "làm việc ở",
    "vẫn ở",
    "mình ở",
)
_HEDGE_MARKERS = (
    "có lẽ",
    "hình như",
    "không chắc",
    "chắc là",
    "có thể sẽ",
    "đang cân nhắc",
    "tạm thời nghĩ",
    "nghe đồn",
)
_QUESTION_ENDINGS = ("?", "phải không", "đúng không", "không nhỉ")


def estimate_tokens(text: str) -> int:
    """Deterministic character-based token estimator shared by both agents."""
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent per-user storage backed by `<root_dir>/<safe_user>/User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        raw = (user_id or "").strip()
        if not raw:
            raise ValueError("user_id must not be empty")
        if ".." in raw or "/" in raw or "\\" in raw or ":" in raw or "\x00" in raw:
            raise ValueError(f"Unsafe user_id path traversal attempt: {user_id!r}")
        if _SAFE_USER_RE.fullmatch(raw):
            folder = raw
        else:
            slug = re.sub(r"[^A-Za-z0-9_-]+", "_", normalize_text(raw)).strip("_") or "user"
            digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:6]
            folder = f"{slug}_{digest}"
        candidate = (self.root_dir / folder / "User.md").resolve()
        if not candidate.is_relative_to(self.root_dir.resolve()):
            raise ValueError(f"Resolved path escapes root_dir: {candidate}")
        return candidate

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return updated != current

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0


def _is_question(sentence: str) -> bool:
    s = normalize_text(sentence).casefold()
    if not s:
        return True
    if s.endswith("?") or any(s.endswith(end) for end in _QUESTION_ENDINGS):
        return True
    q_phrases = (
        "tên mình là gì",
        "mình tên gì",
        "đang ở đâu",
        "làm nghề gì",
        "yêu thích là gì",
        "nuôi con gì",
        "có biết ",
        "có còn ",
        "có sống ở ",
    )
    return any(q in s for q in q_phrases) and not any(
        w in s for w in ("nhắc lại giúp", "tên mình là ", "hiện tại là ", "mình ở ", "mình sống ở ")
    )


def _sentence_confidence(sentence: str) -> float:
    low = normalize_text(sentence).casefold()
    if any(h in low for h in _HEDGE_MARKERS):
        return 0.45
    if any(k in low for k in ("đính chính", "chuyển sang", "cập nhật", "nhắc lại", "vẫn là", "vẫn ở")):
        return 0.96
    return 0.90


def _extract_location(sentence: str) -> tuple[str, float] | None:
    low = sentence.casefold()
    if any(m in low for m in ("ví dụ cũ", "đừng lấy", "không phải nơi ở")):
        return None
    if ("nơi đi họp" in low or "bay ra họp" in low) and "nhưng" not in low and "còn " not in low:
        return None

    locs = find_known_locations(sentence)
    if locs:
        chosen: tuple[str, int] | None = None
        best_score = -999
        for name, pos in locs:
            window = low[max(0, pos - 28):pos]
            after = low[pos:min(len(low), pos + len(name) + 28)]
            if any(neg in window for neg in _NEGATED_LOC_PREFIX) or "chỉ là nơi" in after:
                continue
            score = pos  # later correction naturally wins if tie
            if any(pos_kw in window for pos_kw in _POSITIVE_LOC_PREFIX):
                score += 1000
            if score > best_score:
                best_score = score
                chosen = (name, pos)
        if chosen is not None:
            return chosen[0], _sentence_confidence(sentence)

    # Generic fallback for unseen cities not listed in KNOWN_LOCATIONS
    m = re.search(
        r"(?:chuyển sang sống ở|đang sống ở|hiện ở|nơi ở hiện tại là|mình ở)\s+([A-ZÀ-Ỹ][A-Za-zÀ-ỹ.\s]{1,30}?)(?=[,.!?]|$|\s+(?:và|nhưng|chứ|để|vài|nên))",
        sentence,
    )
    if m and "không" not in low[max(0, m.start() - 15):m.start()]:
        cand = m.group(1).strip()
        if cand and "đó" not in cand.casefold():
            return cand, _sentence_confidence(sentence)
    return None


def _extract_profession(sentence: str) -> tuple[str, float] | None:
    low = sentence.casefold()
    if "câu đùa" in low or "đùa với" in low:
        # Check whether a later clause re-asserts the real job
        tail_m = re.search(r"(?:nghề[^,.!?]*vẫn là|nghề nghiệp hiện tại[^,.!?]*là)\s+([^,.!?]+)", sentence, re.I)
        if tail_m:
            return tail_m.group(1).strip(), _sentence_confidence(sentence)
        return None
    if any(neg in low for neg in ("đừng nói", "thông tin cũ")):
        return None

    patterns = (
        r"(?:giờ chuyển sang|chuyển sang làm|chuyển sang|nghề nghiệp hiện tại(?: vẫn)? là|nghề(?: của mình)?(?: hiện tại)?(?: vẫn)? là|nghề:\s*)\s*([A-Za-zÀ-ỹ0-9][A-Za-zÀ-ỹ0-9\s/-]{2,40}?)(?=[,.!?]|$|\s+(?:chứ|nữa|cho|ở|nhé|và|còn))",
        r"(?:đang làm|mình làm)\s+([A-Za-zÀ-ỹ0-9][A-Za-zÀ-ỹ0-9\s/-]{2,40}?)(?=[,.!?]|$|\s+(?:chứ|nữa|cho|tại|ở|nhé|và))",
        r"\btên\s+[^,.!?]+,\s*nghề\s+([A-Za-zÀ-ỹ0-9][A-Za-zÀ-ỹ0-9\s/-]{2,40}?)(?=[,.!?]|$)",
    )
    for pat in patterns:
        for m in re.finditer(pat, sentence, re.I):
            prefix = low[max(0, m.start() - 20):m.start()]
            if "không còn" in prefix or "không phải" in prefix:
                continue
            job = m.group(1).strip()
            # Filter false positives and meta-mentions
            job_low = job.casefold()
            if any(bad in job_low for bad in ("việc", "sạch", "benchmark", "code", "câu đùa", "gì", "nghiệp", "ổn định", "hỏi")):
                continue
            if len(job.split()) <= 5:
                return job, _sentence_confidence(sentence)
    return None


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract candidate profile facts paired with confidence scores in [0.0, 1.0]."""
    updates: dict[str, tuple[str, float]] = {}
    for sent in split_sentences(message):
        if _is_question(sent):
            continue
        low = sent.casefold()
        conf = _sentence_confidence(sent)

        # 1. Name
        name_m = re.search(
            r"(?:mình tên là|tên mình là|tên đầy đủ là|tên)\s+([A-ZÀ-Ỹa-zà-ỹ0-9][A-Za-zÀ-ỹ0-9\s]{1,35}?)(?=[,.!?]|$|\s+(?:và|hiện|đang|nghề|nơi|còn))",
            sent,
            re.I,
        )
        if name_m and "tên Bơ" not in sent:
            name_val = name_m.group(1).strip()
            if name_val and len(name_val.split()) <= 4 and "nhắc lại" not in name_val.casefold():
                updates["name"] = (name_val, conf)

        # 2. Location
        loc_hit = _extract_location(sent)
        if loc_hit is not None:
            updates["location"] = loc_hit

        # 3. Profession
        prof_hit = _extract_profession(sent)
        if prof_hit is not None:
            updates["profession"] = prof_hit

        # 4. Response style
        if any(
            k in low
            for k in (
                "style trả lời",
                "kiểu trả lời",
                "trả lời ngắn gọn",
                "trả lời thành",
                "3 bullet",
                "ví dụ thực tế",
                "ví dụ thực chiến",
                "so sánh trade-off",
                "bullet ngắn",
            )
        ):
            style_parts = []
            for marker, label in (
                ("ngắn gọn", "ngắn gọn"),
                ("3 bullet", "3 bullet ngắn"),
                ("bullet", "bullet ngắn"),
                ("rõ ý", "rõ ý"),
                ("có cấu trúc", "có cấu trúc"),
                ("ví dụ thực tế", "có ví dụ thực tế"),
                ("ví dụ thực chiến", "có ví dụ thực chiến"),
                ("trade-off", "nhấn trade-off"),
            ):
                if marker in low and label not in style_parts:
                    style_parts.append(label)
            if style_parts:
                if "3 bullet ngắn" in style_parts and "bullet ngắn" in style_parts:
                    style_parts.remove("bullet ngắn")
                updates["response_style"] = (", ".join(style_parts), conf)

        # 5. Favorite drink
        drink_m = re.search(
            r"(?:đồ uống yêu thích(?:\s+của mình)?\s+là|vẫn uống|thích[^.]*?\bvà\s+)(cà phê[^,.!?]*|trà[^,.!?]*|matcha[^,.!?]*)",
            sent,
            re.I,
        )
        if drink_m:
            drink = re.split(r"\s+(?:như cũ|nhưng|mỗi ngày)\b", drink_m.group(1).strip(), flags=re.I)[0].strip()
            if drink:
                updates["favorite_drink"] = (drink, conf)

        # 6. Favorite food
        food_m = re.search(
            r"(?:món ăn yêu thích(?:\s+của mình)?\s+là|buổi trưa mình ăn)\s+([A-Za-zÀ-ỹ\s]{2,30}?)(?=[,.!?]|$|\s+(?:và thấy|nhưng))",
            sent,
            re.I,
        )
        if food_m:
            food = food_m.group(1).strip()
            if food:
                updates["favorite_food"] = (food, conf)

        # 7. Pet
        pet_m = re.search(
            r"(?:nuôi một bé|nuôi|con)\s+(corgi(?:\s+tên\s+\w+)?|mèo(?:\s+tên\s+\w+)?|chó(?:\s+tên\s+\w+)?)",
            sent,
            re.I,
        )
        if pet_m:
            updates["pet"] = (pet_m.group(1).strip(), conf)

        # 8. Technical interests
        if any(k in low for k in ("thích python", "quan tâm nhiều đến", "vẫn thích python", "dài hạn: mình thích")):
            tech_m = re.search(
                r"(?:thích|quan tâm nhiều đến)\s+([A-Za-zÀ-ỹ0-9,\s]+?)(?=[.!?]|$|\s+và\s+(?:cà phê|cách trình bày|cách giải thích))",
                sent,
                re.I,
            )
            if tech_m:
                raw_int = tech_m.group(1).strip(" ,")
                if raw_int:
                    updates["interests"] = (raw_int, conf)

    return updates


def extract_profile_updates(
    message: str,
    min_confidence: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict[str, str]:
    """Convert raw user text into confident stable profile facts."""
    scored = extract_profile_updates_with_confidence(message)
    return {k: v for k, (v, conf) in scored.items() if conf >= min_confidence}


def parse_profile_markdown(text: str) -> dict[str, str]:
    """Parse structured `- **key**: value` lines from User.md back into a dict."""
    out: dict[str, str] = {}
    for line in (text or "").splitlines():
        m = re.match(r"^\s*-\s*\*\*([a-zA-Z0-9_]+)\*\*:\s*(.+?)\s*$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def format_profile_markdown(user_id: str, fields: dict[str, str], meta: dict | None = None) -> str:
    lines = [f"# User Profile: {user_id}", ""]
    order = list(PROFILE_FIELDS.keys()) + [k for k in sorted(fields) if k not in PROFILE_FIELDS]
    for k in order:
        if k in fields and fields[k].strip():
            lines.append(f"- **{k}**: {fields[k].strip()}")
    if meta:
        lines.extend(["", f"<!-- meta: {json.dumps(meta, ensure_ascii=False)} -->"])
    return "\n".join(lines).strip() + "\n"


def apply_memory_decay(
    fields: dict[str, str],
    turns_meta: dict[str, dict[str, int]],
    current_turn: int,
    ttl_turns: int = 20,
    min_reinforcements: int = 2,
) -> tuple[dict[str, str], list[str]]:
    """Bonus B2: expire stale low-reinforcement secondary facts after `ttl_turns` idle turns."""
    pinned = {"name", "location", "profession", "response_style"}
    kept: dict[str, str] = {}
    dropped: list[str] = []
    for k, v in fields.items():
        if k in pinned:
            kept[k] = v
            continue
        info = turns_meta.get(k, {})
        age = current_turn - info.get("last_turn", current_turn)
        hits = info.get("hits", 1)
        if age > ttl_turns and hits < min_reinforcements:
            dropped.append(k)
        else:
            kept[k] = v
    return kept, dropped


def _merge_style(old_style: str, new_style: str) -> str:
    parts = [p.strip() for p in (old_style or "").split(",") if p.strip()]
    for p in (new_style or "").split(","):
        p_clean = p.strip()
        if p_clean and p_clean not in parts:
            if p_clean == "3 bullet ngắn" and "bullet ngắn" in parts:
                parts.remove("bullet ngắn")
            parts.append(p_clean)
    return ", ".join(parts)


def merge_profile_updates(
    existing_text: str,
    user_id: str,
    updates: dict[str, str],
    turn_index: int | None = None,
    ttl_turns: int | None = None,
) -> str:
    """Merge extracted updates cleanly into existing User.md markdown."""
    if not updates and ttl_turns is None:
        return existing_text
    current = parse_profile_markdown(existing_text)
    meta_m = re.search(r"<!--\s*meta:\s*(\{.*?\})\s*-->", existing_text or "")
    meta = json.loads(meta_m.group(1)) if meta_m else {}
    turns_meta: dict[str, dict[str, int]] = meta.get("turns", {})

    for k, v in updates.items():
        if k == "response_style" and k in current:
            current[k] = _merge_style(current[k], v)
        elif k == "pet" and k in current and len(current[k]) > len(v) and v.casefold() in current[k].casefold():
            pass
        elif k == "interests" and k in current and v.casefold() not in current[k].casefold():
            current[k] = f"{current[k]}, {v}"
        else:
            current[k] = v
        if turn_index is not None:
            prev = turns_meta.get(k, {"hits": 0, "last_turn": turn_index})
            turns_meta[k] = {"hits": prev["hits"] + 1, "last_turn": turn_index}

    if ttl_turns is not None and turn_index is not None:
        current, _ = apply_memory_decay(current, turns_meta, turn_index, ttl_turns=ttl_turns)
    if turns_meta:
        meta["turns"] = turns_meta
    return format_profile_markdown(user_id, current, meta=meta or None)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a concise, deduplicated summary preserving stable user facts from older turns."""
    fact_store: dict[str, str] = {}
    highlights: list[str] = []
    seen_prefixes: set[str] = set()

    for msg in messages:
        role = msg.get("role", "user")
        content = normalize_text(msg.get("content", ""))
        if not content:
            continue
        if role == "user":
            facts = extract_profile_updates(content, min_confidence=0.6)
            for k, v in facts.items():
                if k == "response_style" and k in fact_store:
                    fact_store[k] = _merge_style(fact_store[k], v)
                else:
                    fact_store[k] = v
        # Keep first short sentence/snippet, deduplicating repeated boilerplate
        first = split_sentences(content)[0] if split_sentences(content) else content
        snippet = first[:110].rstrip()
        prefix = snippet[:36].casefold()
        if role == "user" and prefix not in seen_prefixes:
            seen_prefixes.add(prefix)
            highlights.append(snippet)

    parts: list[str] = []
    if fact_store:
        fact_line = "; ".join(f"{k}={v}" for k, v in fact_store.items())
        parts.append(f"Facts: {fact_line}")
    if highlights:
        parts.append("Notes: " + " | ".join(highlights[-max_items:]))
    return " ; ".join(parts)


def _merge_summaries(prev_summary: str, new_summary: str, max_chars: int = 420) -> str:
    """Carry forward earlier pinned Facts while bounding repeated Notes growth."""
    if not prev_summary:
        return new_summary[:max_chars]
    if not new_summary:
        return prev_summary[:max_chars]

    def _split_parts(text: str) -> tuple[dict[str, str], list[str]]:
        facts: dict[str, str] = {}
        notes: list[str] = []
        for chunk in text.split(" ; "):
            chunk = chunk.strip()
            if chunk.startswith("Facts:"):
                for item in chunk[6:].split(";"):
                    if "=" in item:
                        k, v = item.strip().split("=", 1)
                        facts[k.strip()] = v.strip()
            elif chunk.startswith("Notes:"):
                for n in chunk[6:].split("|"):
                    nc = n.strip()
                    if nc:
                        notes.append(nc)
            elif chunk:
                notes.append(chunk)
        return facts, notes

    f1, n1 = _split_parts(prev_summary)
    f2, n2 = _split_parts(new_summary)
    merged_facts = {**f1, **f2}
    if "response_style" in f1 and "response_style" in f2:
        merged_facts["response_style"] = _merge_style(f1["response_style"], f2["response_style"])

    merged_notes: list[str] = []
    seen: set[str] = set()
    for note in n1 + n2:
        key = note[:36].casefold()
        if key not in seen:
            seen.add(key)
            merged_notes.append(note)

    out_parts: list[str] = []
    if merged_facts:
        out_parts.append("Facts: " + "; ".join(f"{k}={v}" for k, v in merged_facts.items()))
    # Keep newest notes bounded so summary shrinks long repetitive histories
    tail_notes = merged_notes[-4:]
    if tail_notes:
        notes_str = " | ".join(tail_notes)
        budget = max(80, max_chars - sum(len(p) for p in out_parts) - 10)
        if len(notes_str) > budget:
            notes_str = notes_str[-budget:]
        out_parts.append("Notes: " + notes_str)
    return " ; ".join(out_parts)


@dataclass
class CompactMemoryManager:
    """Per-thread sliding window with iterative summary compaction."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {"messages": [], "summary": "", "compactions": 0}
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        entry = self._ensure(thread_id)
        msgs: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        msgs.append({"role": role, "content": content})

        summary = str(entry["summary"])
        total = estimate_tokens(summary) + sum(estimate_tokens(m["content"]) for m in msgs)
        if total > self.threshold_tokens and len(msgs) > self.keep_messages:
            split_idx = len(msgs) - max(0, self.keep_messages)
            older = msgs[:split_idx]
            recent = msgs[split_idx:]
            if older:
                chunk_summary = summarize_messages(older)
                entry["summary"] = _merge_summaries(summary, chunk_summary)
                entry["messages"] = recent
                entry["compactions"] = int(entry["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        entry = self._ensure(thread_id)
        return {
            "messages": [dict(m) for m in entry["messages"]],  # type: ignore[attr-defined]
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),  # type: ignore[arg-type]
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])  # type: ignore[arg-type]


def build_offline_reply(
    question: str,
    profile_fields: dict[str, str],
    raw_profile_text: str = "",
    summary_text: str = "",
    recent_messages: list[dict[str, str]] | None = None,
) -> str:
    """Shared deterministic offline responder reading strictly from the caller's allowed scope."""
    q = normalize_text(question).casefold()
    facts = dict(profile_fields)

    # Allow summary facts ONLY as fallback when missing from primary profile_fields
    if summary_text:
        for chunk in summary_text.split(" ; "):
            if chunk.strip().startswith("Facts:"):
                for item in chunk.strip()[6:].split(";"):
                    if "=" in item:
                        k, v = item.strip().split("=", 1)
                        facts.setdefault(k.strip(), v.strip())

    # If custom plain text was written directly into User.md without `- **key**: val`
    if not facts and raw_profile_text.strip():
        for sent in split_sentences(raw_profile_text):
            for k, v in extract_profile_updates(sent, min_confidence=0.6).items():
                facts[k] = v

    wants: list[str] = []
    if any(k in q for k in ("tên", "là ai", "nhắc lại tên")):
        wants.append("name")
    if any(k in q for k in ("ở đâu", "nơi ở", "còn ở", "sống ở", "đang sống", "nơi mình")):
        wants.append("location")
    if any(k in q for k in ("nghề", "công việc")):
        wants.append("profession")
    if any(k in q for k in ("style", "kiểu trả lời")):
        wants.append("response_style")
    if any(k in q for k in ("mối quan tâm", "kỹ thuật", "quan tâm")):
        wants.append("interests")
    if any(k in q for k in ("đồ uống", "uống gì")):
        wants.append("favorite_drink")
    if any(k in q for k in ("món ăn", "ăn gì")):
        wants.append("favorite_food")
    if any(k in q for k in ("nuôi con", "thú cưng", "corgi", "chó", "mèo")):
        wants.append("pet")

    # Summary-all prompt ("nhắc ngắn gọn mình là ai", "tóm tắt")
    if any(k in q for k in ("tóm tắt", "mô tả ngắn gọn mình là ai")) and not wants:
        wants = ["name", "profession", "location", "interests", "response_style"]

    parts: list[str] = []
    labels = {
        "name": lambda v: f"Tên bạn là {v}.",
        "location": lambda v: f"Hiện tại bạn đang ở {v}.",
        "profession": lambda v: f"Nghề nghiệp hiện tại của bạn là {v}.",
        "response_style": lambda v: f"Style trả lời bạn thích là {v}.",
        "interests": lambda v: f"Mối quan tâm kỹ thuật chính của bạn gồm {v}.",
        "favorite_drink": lambda v: f"Đồ uống yêu thích của bạn là {v}.",
        "favorite_food": lambda v: f"Món ăn yêu thích của bạn là {v}.",
        "pet": lambda v: f"Bạn đang nuôi một bé {v}.",
    }

    for key in dict.fromkeys(wants):
        if key in facts and facts[key]:
            parts.append(labels[key](facts[key]))

    if parts:
        return " ".join(parts)

    # Check if caller asked a recall question but memory lacks those fields
    if wants or "?" in q:
        # Check recent_messages only if user explicitly asked about an unschema'd recent note
        if raw_profile_text.strip() and not facts:
            return f"Thông tin đã lưu: {normalize_text(raw_profile_text)[:220]}"
        return "Mình chưa có thông tin này trong bộ nhớ hiện tại."

    if recent_messages:
        return "Đã ghi nhận thông tin của bạn trong phiên hiện tại."
    return "Mình đã ghi nhận."
