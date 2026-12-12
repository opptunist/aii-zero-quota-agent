"""Offline unit tests for Frontier multi-dataset SQLite FTS5 compiler & verifier gate."""

import gzip
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontier_fts5 import (
    EvalItem,
    FrontierFTS5Store,
    _format_arc_fact,
    _format_chat_prompt,
    _format_mmlu_fact,
    compute_token_f1,
    crag_relevance_score,
    extract_relevant_excerpt,
    gate_verify_span,
    measure_fts5_latency,
    normalize_answer,
    select_adaptive_rag_route,
)


class TestFrontierFTS5(unittest.TestCase):
    def test_disk_backed_ingestion_dedup_weighted_retrieval_and_latency(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "test_frontier.sqlite")
            store = FrontierFTS5Store(db_path)
            docs = [
                (f"Filler {i}", f"General background paragraph number {i} about rivers and geography.", "filler")
                for i in range(25)
            ] + [
                ("2014 S/S", "2014 S/S is the debut album of South Korean group Winner under YG Entertainment.", "hotpotqa:train"),
                ("YG Entertainment", "YG Entertainment formed Winner before releasing 2014 S/S.", "hotpotqa:train"),
                ("Science Textbook", "Mitochondria generate most of the cell's supply of adenosine triphosphate (ATP).", "sciq:train_support"),
            ]
            inserted = store.ingest_docs(docs)
            store.optimize()
            self.assertEqual(inserted, 28)
            self.assertGreater(store.db_file_bytes(), 0)

            ev_hp, titles_hp = store.retrieve_context(
                "2014 S/S is the debut album of a South Korean boy group formed by who?",
                two_hop=True,
            )
            self.assertIn("2014 S/S", titles_hp)
            self.assertIn("YG Entertainment", titles_hp)
            self.assertIn("YG Entertainment", ev_hp)

            ev_sc, _ = store.retrieve_context("What molecule do mitochondria generate as cellular energy?", two_hop=False)
            self.assertIn("ATP", ev_sc)

            lat = measure_fts5_latency(
                store,
                [
                    EvalItem(
                        benchmark="hotpotqa_val",
                        question="2014 S/S debut album South Korean boy group formed by who?",
                        gold="YG Entertainment",
                        support_titles=["2014 S/S", "YG Entertainment"],
                    )
                ],
            )
            self.assertEqual(lat["hotpotqa_both_support_hits"], 1)
            self.assertGreaterEqual(lat["p50_ms"], 0.0)
            store.close()

            reopened = FrontierFTS5Store(db_path, reset=False)
            try:
                self.assertEqual(reopened.total_facts, 28)
                ev_re, _ = reopened.retrieve_context("What molecule do mitochondria generate?", two_hop=False)
                self.assertIn("ATP", ev_re)
            finally:
                reopened.close()

    def test_arc_mmlu_converters_and_gate_abstention(self):
        arc_row = {
            "question": "Which organ pumps blood through the human circulatory system?",
            "choices": {"label": ["A", "B", "C", "D"], "text": ["Lungs", "Heart", "Liver", "Kidney"]},
            "answerKey": "B",
        }
        title_a, note_a, src_a = _format_arc_fact(arc_row, "arc_easy:train")
        self.assertEqual(src_a, "arc_easy:train")
        self.assertIn("Heart", note_a)

        mmlu_row = {
            "subject": "high_school_biology",
            "question": "What carries genetic code from nucleus to ribosomes?",
            "choices": ["tRNA", "mRNA", "rRNA", "siRNA"],
            "answer": 1,
        }
        title_m, note_m, src_m = _format_mmlu_fact(mmlu_row, "mmlu:aux")
        self.assertEqual(src_m, "mmlu:aux")
        self.assertIn("mRNA", note_m)

        self.assertTrue(gate_verify_span("What did Winner release?", "2014 S/S is the debut album of Winner.", "2014 S/S"))
        self.assertFalse(gate_verify_span("What did Winner release?", "2014 S/S is the debut album of Winner.", "Dark Side of the Moon"))
        self.assertEqual(normalize_answer("The Heart."), "heart")
        self.assertGreater(compute_token_f1("the mRNA strand", "mRNA"), 0.5)

    def test_targ_crag_gating_chat_template_and_gzip_export(self):
        good_ev = "[Mitochondria] Mitochondria generate cellular adenosine triphosphate (ATP) energy."
        bad_ev = "[Roman Senate] The Roman Republic elected two consuls annually."
        q = "What molecule do mitochondria generate for cellular energy?"
        self.assertGreaterEqual(crag_relevance_score(q, good_ev), 0.5)
        self.assertLess(crag_relevance_score(q, bad_ev), 0.2)

        self.assertEqual(select_adaptive_rag_route(0.91, 0.9, is_mc=True), "targ_confident_skip")
        self.assertEqual(
            select_adaptive_rag_route(0.99, 0.70, is_mc=False, no_db_pred="UNANSWERABLE"),
            "fts5_grounded_use",
        )
        self.assertEqual(
            select_adaptive_rag_route(0.99, 0.70, is_mc=False, no_db_pred="France"),
            "targ_confident_skip",
        )
        self.assertEqual(select_adaptive_rag_route(0.55, 0.9, is_mc=True), "fts5_grounded_use")
        self.assertEqual(select_adaptive_rag_route(0.10, 0.15, is_mc=True), "crag_irrelevant_skip")
        self.assertEqual(select_adaptive_rag_route(0.10, 0.65, is_mc=True), "fts5_grounded_use")

        long_sq = (
            "The city expanded rapidly during the nineteenth century with new rail lines. "
            "Agriculture remained steady along the river valley throughout the decade. "
            "After the 1906 treaty, the Huguenots settled the southern harbor district in 1908. "
            "Subsequent census records show steady population growth into the modern era."
        )
        excerpt = extract_relevant_excerpt("When did the Huguenots settle the southern harbor district?", long_sq, 150)
        self.assertIn("1908", excerpt)

        class _Qwen3Tok:
            chat_template = "dummy"
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
                return f"thinking={enable_thinking}:{msgs[0]['content']}"

        class _LegacyTok:
            chat_template = "dummy"
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                return f"legacy:{msgs[0]['content']}"

        self.assertEqual(_format_chat_prompt(_Qwen3Tok(), "hi"), "thinking=False:hi")
        self.assertEqual(_format_chat_prompt(_LegacyTok(), "hi"), "legacy:hi")

        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "src.sqlite")
            gz_path = str(Path(tmp) / "src.sqlite.gz")
            out_db = str(Path(tmp) / "restored.sqlite")
            store = FrontierFTS5Store(db_path)
            store.ingest_docs([("ATP", "Mitochondria produce ATP.", "sciq:train")])
            store.optimize()
            meta = store.export_gzip(gz_path)
            store.close()
            self.assertTrue(meta["exported"])
            self.assertGreater(meta["gz_bytes"], 0)
            with gzip.open(gz_path, "rb") as f_in, open(out_db, "wb") as f_out:
                f_out.write(f_in.read())
            conn = sqlite3.connect(out_db)
            hit = conn.execute('SELECT note FROM facts WHERE facts MATCH \'"ATP"\'').fetchone()
            conn.close()
            self.assertIn("Mitochondria", hit[0])


if __name__ == "__main__":
    unittest.main()
