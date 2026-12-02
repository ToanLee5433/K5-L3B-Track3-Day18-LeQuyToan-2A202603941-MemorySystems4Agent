from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk using UTF-8."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0.0, 0.5, or 1.0 depending on how many expected strings appear (NFC + casefold)."""
    if not expected:
        return 0.0
    ans_norm = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in ans_norm)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight deterministic heuristic quality score in [0.0, 5.0] for offline mode.

    Formula:
      - 0.0 for blank answers
      - 3.5 * recall_points(answer, expected)
      - +0.5 if len(stripped) >= 12 (else +0.2)
      - +0.5 if len(stripped) <= 400 (concise, else +0.2)
      - +0.5 if expected is non-empty and answer does not report missing memory
    """
    cleaned = (answer or "").strip()
    if not cleaned:
        return 0.0
    base = 3.5 * recall_points(cleaned, expected)
    completeness = 0.5 if len(cleaned) >= 12 else 0.2
    conciseness = 0.5 if len(cleaned) <= 400 else 0.2
    direct = 0.5 if (expected and "chưa có thông tin" not in _norm(cleaned)) else 0.0
    return round(min(5.0, max(0.0, base + completeness + conciseness + direct)), 2)


def run_agent_benchmark(
    agent_name: str,
    agent,
    conversations: list[dict[str, Any]],
    config,
) -> BenchmarkRow:
    """Evaluate one agent over conversations using isolated fresh threads for recall."""
    seen_threads: list[str] = []
    users = sorted({conv["user_id"] for conv in conversations})
    before_bytes = sum(agent.memory_file_size(u) for u in users)

    recalls: list[float] = []
    qualities: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = conv["user_id"]
        train_tid = f"{conv['id']}__train_{conv_idx}"
        seen_threads.append(train_tid)
        for turn in conv["turns"]:
            agent.reply(user_id, train_tid, turn)

        for q_idx, rq in enumerate(conv["recall_questions"]):
            recall_tid = f"{conv['id']}__recall_{conv_idx}_{q_idx}"
            seen_threads.append(recall_tid)
            res = agent.reply(user_id, recall_tid, rq["question"])
            ans = res["response"]
            expected = rq["expected_contains"]
            recalls.append(recall_points(ans, expected))
            qualities.append(heuristic_quality(ans, expected))

    after_bytes = sum(agent.memory_file_size(u) for u in users)
    agent_tokens = sum(agent.token_usage(tid) for tid in seen_threads)
    prompt_tokens = sum(agent.prompt_token_usage(tid) for tid in seen_threads)
    compactions = sum(agent.compaction_count(tid) for tid in seen_threads)
    avg_recall = round(sum(recalls) / len(recalls), 4) if recalls else 0.0
    avg_quality = round(sum(qualities) / len(qualities), 2) if qualities else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens,
        prompt_tokens_processed=prompt_tokens,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=after_bytes - before_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format BenchmarkRow list as a Markdown table with the 6 required columns."""
    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            r.agent_name,
            str(r.agent_tokens_only),
            str(r.prompt_tokens_processed),
            f"{r.recall_score:.2f}",
            f"{r.response_quality:.2f}",
            str(r.memory_growth_bytes),
            str(r.compactions),
        ]
        for r in rows
    ]
    widths = [max([len(headers[i])] + [len(row[i]) for row in table_data]) for i in range(len(headers))]
    fmt_row = lambda cells: "| " + " | ".join(cells[i].ljust(widths[i]) for i in range(len(headers))) + " |"
    sep = "|-" + "-|-".join("-" * widths[i] for i in range(len(headers))) + "-|"
    return "\n".join([fmt_row(headers), sep, *[fmt_row(r) for r in table_data]])


def main() -> None:
    """Run Standard and Long-Context Stress suites cleanly inside isolated temp state."""
    root = Path(__file__).resolve().parents[2]
    base_cfg = load_config(root)
    standard = load_conversations(root / "lab/raw-data/conversations.json")
    stress = load_conversations(root / "lab/raw-data/advanced_long_context.json")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        std_cfg = replace(base_cfg, state_dir=tmp_path / "standard")
        stress_cfg = replace(base_cfg, state_dir=tmp_path / "stress")

        std_rows = [
            run_agent_benchmark("Baseline", BaselineAgent(std_cfg, force_offline=True), standard, std_cfg),
            run_agent_benchmark("Advanced", AdvancedAgent(std_cfg, force_offline=True), standard, std_cfg),
        ]
        stress_rows = [
            run_agent_benchmark("Baseline", BaselineAgent(stress_cfg, force_offline=True), stress, stress_cfg),
            run_agent_benchmark("Advanced", AdvancedAgent(stress_cfg, force_offline=True), stress, stress_cfg),
        ]

    print("## Standard Benchmark (10 conversations, 101 turns, 14 recall questions)")
    print(format_rows(std_rows))
    print("\n## Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)")
    print(format_rows(stress_rows))


if __name__ == "__main__":
    main()
