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
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages

try:
    from langchain.agents.middleware import ModelRequest
    from langchain.tools import ToolRuntime
except ImportError:  # pragma: no cover - optional live dependencies
    ModelRequest = Any  # type: ignore[assignment]
    ToolRuntime = Any  # type: ignore[assignment]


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
        self.langchain_agent = (
            self._maybe_build_langchain_agent()
            if (not force_offline and self.config.live_mode)
            else None
        )

    def _thread_key(self, user_id: str, thread_id: str) -> str:
        return f"{user_id}::{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline deterministic mode and optional live mode."""
        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(user_id, thread_id, message)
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

        scored = extract_profile_updates_with_confidence(message)
        confident_updates = {
            k: v for k, (v, conf) in scored.items() if conf >= self.config.confidence_threshold
        }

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

        self.compact_memory.append(tkey, "user", message)
        turn_prompt = self._estimate_prompt_context_tokens(user_id, thread_id)
        reply_text = self._offline_response(user_id, thread_id, message)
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

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        tkey = self._thread_key(user_id, thread_id)
        self._thread_keys.setdefault(thread_id, set()).add(tkey)
        turn_idx = self._user_turns.get(user_id, 0) + 1
        self._user_turns[user_id] = turn_idx

        result = self.langchain_agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": tkey}},
            context=AgentContext(
                user_id=user_id,
                memory_path=str(self.profile_store.path_for(user_id)),
            ),
        )
        tmsgs = turn_messages(result["messages"])
        reply_text = message_text(tmsgs[-1]) if tmsgs else ""
        provider_in = input_tokens_from_usage(tmsgs)
        turn_prompt = (
            provider_in
            if provider_in is not None
            else estimate_tokens(self.profile_store.read_text(user_id)) + estimate_tokens(message)
        )
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(reply_text)
        )
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt
        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt,
            "provider_input_tokens": provider_in,
            "mode": "live",
        }

    def _maybe_build_langchain_agent(self):
        from langchain.agents import create_agent
        from langchain.agents.middleware import SummarizationMiddleware, dynamic_prompt
        from langchain.tools import tool
        from langgraph.checkpoint.memory import InMemorySaver

        store = self.profile_store
        store_turns = self._user_turns
        decay_ttl = self.decay_ttl_turns

        @tool
        def read_user_profile(runtime: ToolRuntime[AgentContext]) -> str:
            """Đọc toàn bộ hồ sơ User.md hiện tại của người dùng."""
            return store.read_text(runtime.context.user_id) or "(hồ sơ trống)"

        @tool
        def update_user_profile(
            runtime: ToolRuntime[AgentContext],
            name: str = "",
            location: str = "",
            profession: str = "",
            response_style: str = "",
            interests: str = "",
            favorite_drink: str = "",
            favorite_food: str = "",
            pet: str = "",
        ) -> str:
            """Lưu hoặc cập nhật một hoặc nhiều fact ổn định vào User.md trong một lần gọi (ghi đè giá trị cũ nếu đính chính)."""
            raw_fields = {
                "name": name,
                "location": location,
                "profession": profession,
                "response_style": response_style,
                "interests": interests,
                "favorite_drink": favorite_drink,
                "favorite_food": favorite_food,
                "pet": pet,
            }
            updates = {k: v.strip() for k, v in raw_fields.items() if v and v.strip()}
            if not updates:
                return "Không có field mới nào để lưu."
            uid = runtime.context.user_id
            existing = store.read_text(uid)
            updated = merge_profile_updates(
                existing,
                uid,
                updates,
                turn_index=store_turns.get(uid, 1),
                ttl_turns=decay_ttl,
            )
            store.write_text(uid, updated)
            summary = ", ".join(f"{k}={v}" for k, v in updates.items())
            return f"Đã lưu {summary}."

        @dynamic_prompt
        def profile_prompt(request: ModelRequest[AgentContext]) -> str:
            profile_text = store.read_text(request.runtime.context.user_id) or "(chưa có hồ sơ)"
            return (
                "Bạn là trợ lý AI tiếng Việt có bộ nhớ dài hạn lưu trong User.md.\n"
                "Quy tắc BẮT BUỘC trước khi trả lời mỗi lượt:\n"
                "1. Nếu tin nhắn chứa bất kỳ fact ổn định mới hoặc bị đính chính nào (`name`, `location`, "
                "`profession`, `response_style`, `interests`, `favorite_drink`, `favorite_food`, `pet`), "
                "hãy gọi `update_user_profile` MỘT LẦN và truyền ĐẦY ĐỦ mọi tham số tương ứng có mặt trong tin nhắn.\n"
                "2. Khi user đính chính (ví dụ 'chuyển ra X, không ở Y nữa'), truyền `location='X'` để ghi đè giá trị mới.\n"
                "3. TUYỆT ĐỐI KHÔNG gọi `update_user_profile` cho chuyến công tác/họp ngắn ngày, câu hỏi, câu đùa, hay tin đồn thiếu chắc chắn.\n"
                "4. Chỉ trả lời dựa trên các key có trong `Hồ sơ hiện tại` hoặc ngữ cảnh phiên hiện tại; "
                "không coi ID trong dòng tiêu đề `# User Profile: ...` là tên thật của người dùng.\n\n"
                f"Hồ sơ hiện tại:\n{profile_text}"
            )

        llm = build_chat_model(self.config.model)
        return create_agent(
            model=llm,
            tools=[read_user_profile, update_user_profile],
            middleware=[
                profile_prompt,
                SummarizationMiddleware(
                    model=llm,
                    trigger=("tokens", self.config.compact_threshold_tokens),
                    keep=("messages", self.config.compact_keep_messages),
                ),
            ],
            context_schema=AgentContext,
            checkpointer=InMemorySaver(),
        )
