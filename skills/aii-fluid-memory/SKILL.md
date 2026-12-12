# Skill Name: Aii Fluid SQLite Memory & Fail-Closed Verifier

## When to Use
Use this skill whenever the agent needs to:
1. Recall persistent user personality traits, operating preferences, ongoing goals, or prior episodic facts (`brain.db`),
2. Ground factual/multi-hop questions locally against the compressed `645k` SQLite FTS5 knowledge base + writable web/session `fluid_facts`,
3. Persist newly discovered web facts or user preference updates without modifying model weights, or
4. Verify tool-call numbers, dates, and candidate answers fail-closed before acting or sending money/messages.

## Instructions
1. **Start of task / personalization:** Call `mcp_aii-fluid-memory_recall_user_memory` (or `recall_user_memory`) with the current topic to load pinned user rules (`tone`, `budget`, `hardware`) plus recent episodic context.
2. **Factual retrieval before guessing:** Call `mcp_aii-fluid-memory_ground_fact` (`two_hop=true` for multi-entity chains) before answering encyclopedic, scientific, or code-domain questions from memory.
3. **Web discovery caching:** Whenever Hermes fetches useful public information via its browser/web tools, persist crisp factual summaries using `mcp_aii-fluid-memory_upsert_knowledge_fact` so repeat lookups stay instant and offline.
4. **User memory updates:** Store new preferences or goals via `mcp_aii-fluid-memory_remember_user_fact` (`replace_topic=true` when updating an existing topic), and honor deletions cleanly via `mcp_aii-fluid-memory_forget_user_memory`.
5. **Pre-execution guard:** Before calling financial, date, calculation, or custom action tools with model-generated numbers/dates, pass the proposed payload through `mcp_aii-fluid-memory_verify_tool_action`.

## Required Tools
- `mcp_aii-fluid-memory_ground_fact`
- `mcp_aii-fluid-memory_verify_tool_action`
- `mcp_aii-fluid-memory_remember_user_fact`
- `mcp_aii-fluid-memory_recall_user_memory`
- `mcp_aii-fluid-memory_forget_user_memory`
- `mcp_aii-fluid-memory_upsert_knowledge_fact`
- `mcp_aii-fluid-memory_offline_grounded_qa` (for zero-quota background summarization / factual QA via local Qwen3-0.6B GGUF)
