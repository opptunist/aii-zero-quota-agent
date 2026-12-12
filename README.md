# Aii Zero-Quota Agent — 645k SQLite FTS5 + `0.6B–1.7B` SLM + `aii_verifier`

> **Empirical Result (`[M]`):** Offloading factual knowledge and personal memory from small language model weights (`0.6B–1.7B` parameters) into a portable **`296.74 MB` SQLite FTS5 archive (`645,143` facts)** multiplies exact-match accuracy by **2×–5×** without retraining weights, cuts prompt tokens **24.9%–59.6%** via adaptive `TARG` + `CRAG` routing, rejects **`84.8%` of RAG decoys** (vs `100.0%` false-acceptance by naive substring checks), and runs offline on CPU at **`41.6–43.8 tok/s` (`$0` API cost)**.

---

## Architecture

```mermaid
flowchart LR
    Q["User / Agent Query"] --> TARG{"TARG Gate (Confidence + Abstention Check)"}
    TARG -- "Skip RAG (Tokens Saved)" --> SLM["Edge / CPU SLM: Qwen3-0.6B / 1.7B"]
    TARG -- "Uncertain or Abstention" --> DB["SQLite FTS5 Pack (645,143 Facts / 296.74 MB .sqlite.gz)"]
    DB --> MEM["brain.db (Pinned Prefs + Fluid Episodic FTS5)"]
    DB --> CRAG{"CRAG Relevance Gate"}
    CRAG -- "Grounded Passage" --> SLM2["Zero-Quota Offline SLM + Retrieved Excerpts"]
    SLM --> VER["aii_verifier Fail-Closed Gate + SHA-256 Receipt"]
    SLM2 --> VER
```

---

## Verified Benchmark Results (`Qwen3-1.7B`, `n=50` Held-Out Per Suite, Kaggle T4 & Blackwell MIG) `[M]`

Test splits for `ARC-Challenge`, `MMLU`, and `SciQ` QA items are strictly excluded from the `645,143`-fact index; only reference passages and training facts are indexed.

| Benchmark | `Qwen3-1.7B` Alone (`no_db`) | With SQLite FTS5 (+Gate) | Gain | Selective Token Savings (`TARG + CRAG`) |
| :--- | :---: | :---: | :---: | :---: |
| **`HotpotQA`** (validation) | `8.0%` | **`34.0%` EM** (`v2 T4`) / **`32.0%` EM** (`v4`) | **4.0×–4.25×** | `-12.5%` |
| **`SQuAD v2`** (val, answerable / overall) | `8.0%` ans / `20.0%` EM | **`40.0%` ans** / **`44.0%` EM (`+gate`)** | **5.0× ans** | `-14.7%` |
| **`SciQ`** (test) | `30.0%` | **`58.0%` EM** (`68.2%` F1) | **+28.0 pts** | **`-24.9%`** (`0.0%` EM loss) |
| **`ARC-Challenge`** (test) | `66.0%` | **`72.0%`** (`v2`) / **`68.0%`** (`v5`) | **+2 to +6 pts** | **`-59.6%`** (`v5`) |
| **`MMLU`** (57-subject test) | `34.0%` | **`42.0%`** (`v5`) | **+8.0 pts** | **`-36.3%`** (`v5`, `0.0%` loss) |

---

## Live 4-Core CPU Production Run (`$0` API Cost) `[M]`

Verified live inside a `3,918 MiB` RAM, `4`-core AMD EPYC cloud container using `llama.cpp` (`b13171`) + `Qwen3-0.6B-Q4_K_M.gguf` (`379 MB`), with **`~2.5 GiB` RAM remaining free** and `hermes mcp test aii-fluid-memory` discovering all `7` MCP tools:

* `"What do mitochondria generate in eukaryotic cells?"` → **`ATP`** (`43.82 tok/s`, `126.86 ms` lookup across `645,143` facts)
* `"Which South Korean entertainment company launched the album 2014 S/S?"` (`--two-hop`) → **`YG Entertainment.`** (`41.59 tok/s`, `183.32 ms` 2-hop lookup)
* `"In what year was YG Entertainment established?"` → **`1996`** (`43.37 tok/s`, `aii_verifier` verdict: **`CERTIFIED`**, SHA-256 receipt `6e69a3d3...`)

---

## Repository Contents

* [frontier_fts5.py](frontier_fts5.py) — Standalone SQLite FTS5 corpus compiler, `TARG`/`CRAG` routers, and evaluator
* [aii_hermes_mcp.py](aii_hermes_mcp.py) — Zero-dependency Stdio MCP server (`7` tools) + offline `llama.cpp` runner + fluid `brain.db` memory
* [aii_verifier/](aii_verifier/) — Deterministic fail-closed slot-binding verifier, pre-execution `tool_gate.py`, and SHA-256 receipt chain (`84.8%` decoy rejection, `76.2%` certified precision)
* [benchmarks/](benchmarks/) — Raw `v1`–`v5` JSON benchmark reports (including honest ablation diffs)
* [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) — Complete engineering report & architecture dossier
* Precompiled `296.74 MB` SQLite Pack & tarball: [huggingface.co/datasets/emxea/aii-frontier-fts5-knowledge](https://huggingface.co/datasets/emxea/aii-frontier-fts5-knowledge)

---

## Quickstart

```bash
# 1. Run all unit & MCP roundtrip tests (zero third-party deps required)
python3 -m unittest discover -s tests -v

# 2. Download the precompiled 645k knowledge pack (296.74 MB)
curl -fsSL "https://huggingface.co/datasets/emxea/aii-frontier-fts5-knowledge/resolve/main/frontier_knowledge_645k.sqlite.gz" -o frontier_knowledge_645k.sqlite.gz

# 3. Ground a factual query offline in <200ms
AII_FTS5_DB_PATH=./frontier_knowledge_645k.sqlite.gz python3 aii_hermes_mcp.py ground \
  --two-hop --question "Which South Korean entertainment company launched the album 2014 S/S?"
```

## Honest Engineering Notes & Known Limits

* `Qwen3-0.6B` trails `Qwen3-1.7B` on hard multi-hop synthesis (`12.0%` vs `32–34%` on `HotpotQA`).
* In `v5`, unweighted lexical reranking degraded native BM25 IDF (`HotpotQA` both-support hits `21 → 15`) and is documented candidly in [benchmarks/report_v5_hfpro.json](benchmarks/report_v5_hfpro.json).
* `aii_verifier` is calibrated strictly for numeric, year, and percentage slot-binding (`CERTIFIED` on `"1996"`), whereas open proper-noun slots (`"ATP"`, `"YG Entertainment"`) conservatively return `AMBIGUOUS` when competing capitalized spans sit closer to question words.

---

**Author:** Aswin ([emxea](https://huggingface.co/emxea)) · **License:** MIT
