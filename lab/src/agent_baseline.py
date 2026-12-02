from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    _merge_style,
    build_offline_reply,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only (per thread_id, no persistent User.md)."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = (
            self._maybe_build_langchain_agent()
            if (not force_offline and self.config.live_mode)
            else None
        )

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return agent response and token accounting for this thread."""
        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Baseline re-processes full thread history every turn
        turn_prompt = sum(estimate_tokens(m["content"]) for m in session.messages)

        # Build ephemeral facts ONLY from messages inside this single thread
        session_facts: dict[str, str] = {}
        for m in session.messages:
            if m["role"] != "user":
                continue
            for k, v in extract_profile_updates(m["content"], min_confidence=self.config.confidence_threshold).items():
                if k == "response_style" and k in session_facts:
                    session_facts[k] = _merge_style(session_facts[k], v)
                else:
                    session_facts[k] = v

        reply_text = build_offline_reply(
            message,
            profile_fields=session_facts,
            recent_messages=session.messages,
        )
        session.messages.append({"role": "assistant", "content": reply_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(reply_text)
        session.prompt_tokens_processed += turn_prompt
        return {"response": reply_text, "prompt_tokens": turn_prompt, "mode": "offline"}

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        result = self.langchain_agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": thread_id}},
        )
        tmsgs = turn_messages(result["messages"])
        reply_text = message_text(tmsgs[-1]) if tmsgs else ""
        provider_in = input_tokens_from_usage(tmsgs)
        turn_prompt = (
            provider_in
            if provider_in is not None
            else sum(estimate_tokens(m["content"]) for m in session.messages)
        )

        session.messages.append({"role": "assistant", "content": reply_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(reply_text)
        session.prompt_tokens_processed += turn_prompt
        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt,
            "provider_input_tokens": provider_in,
            "mode": "live",
        }

    def _maybe_build_langchain_agent(self):
        from langchain.agents import create_agent
        from langgraph.checkpoint.memory import InMemorySaver

        return create_agent(
            model=build_chat_model(self.config.model),
            system_prompt=(
                "Bạn là trợ lý AI hữu ích. Chỉ trả lời dựa trên thông tin có trong "
                "phiên hội thoại hiện tại; nếu không thấy trong phiên này thì nói rõ là chưa biết."
            ),
            checkpointer=InMemorySaver(),
        )
