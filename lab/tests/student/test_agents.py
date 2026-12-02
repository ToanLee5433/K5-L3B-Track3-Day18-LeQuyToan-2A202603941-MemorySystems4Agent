from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates_with_confidence,
)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated config for tests pointing `state_dir` into `tmp_path`."""
    root = Path(__file__).resolve().parents[3]
    cfg = load_config(root)
    return replace(
        cfg,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, edited once, and isolated per user."""
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    path = store.write_text("alice", "# Profile\n- location: Cần Thơ\n- backup: Cần Thơ\n")
    assert path.exists()
    assert store.file_size("alice") > 0

    assert store.edit_text("alice", "Cần Thơ", "Vũng Tàu") is True
    updated = store.read_text("alice")
    assert updated.count("Vũng Tàu") == 1
    assert updated.count("Cần Thơ") == 1
    assert store.edit_text("alice", "không có chuỗi này", "x") is False
    assert store.read_text("bob") == ""


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent turns and earlier facts."""
    cfg = make_config(tmp_path)
    manager = CompactMemoryManager(
        threshold_tokens=cfg.compact_threshold_tokens,
        keep_messages=cfg.compact_keep_messages,
    )
    manager.append("t1", "user", "Mình tên là Bảo Trâm.")
    for i in range(10):
        manager.append("t1", "user", f"Nhật ký kỹ thuật số {i}: " + ("chi tiết dài " * 18))
    manager.append("t1", "user", "Tin nhắn gần áp cuối")
    manager.append("t1", "assistant", "Tin nhắn gần cuối cùng")

    ctx = manager.context("t1")
    assert manager.compaction_count("t1") >= 2
    assert ctx["compactions"] == manager.compaction_count("t1")
    assert [m["content"] for m in ctx["messages"]] == [
        "Tin nhắn gần áp cuối",
        "Tin nhắn gần cuối cùng",
    ]
    assert "bảo trâm" in _norm(str(ctx["summary"]))
    assert manager.compaction_count("t2") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced remembers unseen profiles across instances while Baseline forgets."""
    cfg = make_config(tmp_path)
    base = BaselineAgent(cfg, force_offline=True)
    adv = AdvancedAgent(cfg, force_offline=True)

    train_turns = [
        "Chào bạn, mình tên là Thu Thảo.",
        "Mình đang sống ở Quy Nhơn và làm data scientist.",
        "Mình không còn ở Quy Nhơn nữa, giờ mình chuyển sang sống ở Nha Trang.",
        "Thái Nguyên chỉ là nơi đi họp, mình không sống ở đó.",
        "Product manager chỉ là câu đùa, nghề của mình vẫn là data scientist.",
    ]
    for msg in train_turns:
        base.reply("thu_thao", "session_1", msg)
        adv.reply("thu_thao", "session_1", msg)

    q = "Hiện tại mình tên gì, đang ở đâu và làm nghề gì?"
    base_ans = _norm(base.reply("thu_thao", "session_2", q)["response"])
    adv_restarted = AdvancedAgent(cfg, force_offline=True)
    adv_ans = _norm(adv_restarted.reply("thu_thao", "session_2", q)["response"])

    assert "thu thảo" not in base_ans
    assert "thu thảo" in adv_ans and "nha trang" in adv_ans and "data scientist" in adv_ans
    assert "quy nhơn" not in adv_ans and "thái nguyên" not in adv_ans and "product manager" not in adv_ans


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare cumulative prompt load of Baseline vs Advanced on a long thread."""
    cfg = make_config(tmp_path)
    base = BaselineAgent(cfg, force_offline=True)
    adv = AdvancedAgent(cfg, force_offline=True)

    for i in range(30):
        text = f"Đoạn bối cảnh số {i}: " + ("phân tích kiến trúc bộ nhớ agent và tối ưu context " * 8)
        base.reply("stress_user", "long_thread", text)
        adv.reply("stress_user", "long_thread", text)

    assert adv.compaction_count("long_thread") > 0
    assert base.compaction_count("long_thread") == 0
    assert 0 < adv.prompt_token_usage("long_thread") < base.prompt_token_usage("long_thread")


def test_bonus_b1_confidence_threshold_filters_uncertain_claims(tmp_path: Path) -> None:
    """Low-confidence hedged text is blocked at threshold=0.7 but accepted at 0.4."""
    hedged = "Hình như mình đang sống ở Cần Thơ, chắc là vậy."
    scored = extract_profile_updates_with_confidence(hedged)
    assert "location" in scored and scored["location"][1] < 0.7

    strict_cfg = replace(make_config(tmp_path / "strict"), confidence_threshold=0.7)
    strict_adv = AdvancedAgent(strict_cfg, force_offline=True)
    strict_adv.reply("u1", "t1", "Mình đang sống ở Đà Nẵng.")
    strict_adv.reply("u1", "t2", hedged)
    ans_strict = _norm(strict_adv.reply("u1", "t3", "Hiện tại mình đang ở đâu?")["response"])
    assert "đà nẵng" in ans_strict and "cần thơ" not in ans_strict

    lax_cfg = replace(make_config(tmp_path / "lax"), confidence_threshold=0.4)
    lax_adv = AdvancedAgent(lax_cfg, force_offline=True)
    lax_adv.reply("u1", "t1", "Mình đang sống ở Đà Nẵng.")
    lax_adv.reply("u1", "t2", hedged)
    ans_lax = _norm(lax_adv.reply("u1", "t3", "Hiện tại mình đang ở đâu?")["response"])
    assert "cần thơ" in ans_lax


def test_bonus_b2_controlled_memory_decay_for_stale_unreinforced_facts(tmp_path: Path) -> None:
    """Stale unreinforced secondary facts decay after ttl_turns; pinned and repeated facts stay."""
    cfg = make_config(tmp_path)
    adv = AdvancedAgent(cfg, force_offline=True, decay_ttl_turns=5)

    adv.reply("u2", "t1", "Mình tên là Minh Quân. Đồ uống yêu thích là matcha.")
    adv.reply("u2", "t2", "Món ăn yêu thích là mì Quảng.")
    adv.reply("u2", "t2", "Món ăn yêu thích là mì Quảng.")  # reinforced (hits=2)

    for i in range(6):
        adv.reply("u2", f"idle_{i}", "Hôm nay mình chỉ chào nhẹ.")

    ans_name = _norm(adv.reply("u2", "check1", "Mình tên gì?")["response"])
    ans_food = _norm(adv.reply("u2", "check2", "Món ăn yêu thích là gì?")["response"])
    ans_drink = _norm(adv.reply("u2", "check3", "Đồ uống yêu thích là gì?")["response"])

    assert "minh quân" in ans_name       # core identity stays pinned
    assert "mì quảng" in ans_food        # reinforced >= 2 stays
    assert "matcha" not in ans_drink     # 1-hit non-pinned fact decayed after ttl_turns=5
    assert estimate_tokens(ans_drink) > 0


def test_force_offline_overrides_live_config_and_filters_business_trip(tmp_path: Path) -> None:
    """force_offline=True must bypass live LangChain even if live_mode=True, and skip short công tác trips."""
    cfg = replace(make_config(tmp_path), live_mode=True)
    base = BaselineAgent(cfg, force_offline=True)
    adv = AdvancedAgent(cfg, force_offline=True)

    assert base.langchain_agent is None
    assert adv.langchain_agent is None

    adv.reply("u3", "s1", "Mình tên Minh, đang sống ở Đà Nẵng và làm kỹ sư dữ liệu.")
    adv.reply("u3", "s1", "Mình mới chuyển ra Hà Nội rồi. À mình cũng thích uống trà ô long.")
    adv.reply("u3", "s1", "Mai mình đi công tác Cần Thơ hai ngày rồi về.")
    res = adv.reply("u3", "s2", "Mình tên gì, ở đâu, làm nghề gì và thích uống gì?")
    ans = _norm(res["response"])

    assert res["mode"] == "offline"
    assert "minh" in ans and "hà nội" in ans and "kỹ sư dữ liệu" in ans and "trà ô long" in ans
    assert "cần thơ" not in ans and "đà nẵng" not in ans
