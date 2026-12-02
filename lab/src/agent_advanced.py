from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    build_offline_reply,
    estimate_tokens,
    extract_profile_updates_with_confidence,
    merge_profile_updates,
    parse_profile_markdown,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: within-session recent messages + compact summary + persistent User.md."""

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        decay_ttl_turns: int | None = None,
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.decay_ttl_turns = decay_ttl_turns
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_keys: dict[str, set[str]] = {}
        self._user_turns: dict[str, int] = {}
        self.langchain_agent = None

    def _thread_key(self, user_id: str, thread_id: str) -> str:
        return f"{user_id}::{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline deterministic mode and optional live mode."""
        if self.langchain_agent is not None and not self.force_offline:
            pass
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        keys = self._thread_keys.get(thread_id)
        if not keys:
            return 0
        return sum(self.compact_memory.compaction_count(k) for k in keys)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        tkey = self._thread_key(user_id, thread_id)
        self._thread_keys.setdefault(thread_id, set()).add(tkey)
        turn_idx = self._user_turns.get(user_id, 0) + 1
        self._user_turns[user_id] = turn_idx

        # 1. Extract confident profile updates (Bonus B1 threshold enforced)
        scored = extract_profile_updates_with_confidence(message)
        confident_updates = {
            k: v for k, (v, conf) in scored.items() if conf >= self.config.confidence_threshold
        }

        # 2. Persist into per-user User.md (supporting optional Bonus B2 decay)
        existing_profile = self.profile_store.read_text(user_id)
        if confident_updates or self.decay_ttl_turns is not None:
            updated_profile = merge_profile_updates(
                existing_profile,
                user_id,
                confident_updates,
                turn_index=turn_idx,
                ttl_turns=self.decay_ttl_turns,
            )
            if updated_profile != existing_profile:
                self.profile_store.write_text(user_id, updated_profile)

        # 3. Append user message to thread compact memory
        self.compact_memory.append(tkey, "user", message)

        # 4. Measure prompt context (User.md + summary + recent messages, user msg included once)
        turn_prompt = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Generate response from persistent User.md + thread summary + recent messages
        reply_text = self._offline_response(user_id, thread_id, message)

        # 6. Append assistant reply and update token accounting
        self.compact_memory.append(tkey, "assistant", reply_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(reply_text)
        )
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt
        return {"response": reply_text, "prompt_tokens": turn_prompt, "mode": "offline"}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        tkey = self._thread_key(user_id, thread_id)
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(tkey)
        summary = str(ctx["summary"])
        recent_tokens = sum(estimate_tokens(m["content"]) for m in ctx["messages"])  # type: ignore[attr-defined]
        return estimate_tokens(profile_text) + estimate_tokens(summary) + recent_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        tkey = self._thread_key(user_id, thread_id)
        profile_text = self.profile_store.read_text(user_id)
        fields = parse_profile_markdown(profile_text)
        ctx = self.compact_memory.context(tkey)
        return build_offline_reply(
            message,
            profile_fields=fields,
            raw_profile_text=profile_text,
            summary_text=str(ctx["summary"]),
            recent_messages=ctx["messages"],  # type: ignore[arg-type]
        )

    def _maybe_build_langchain_agent(self):
        return build_chat_model(self.config.model)
