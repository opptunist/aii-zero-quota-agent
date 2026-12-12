"""End-to-end unit & subprocess stdio MCP tests for Aii Hermes Nous Portal bundle."""

import gzip
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aii_hermes_mcp import AiiHermesRuntime, handle_jsonrpc_message


def _make_sample_fts_gz(db_path: Path, gz_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE VIRTUAL TABLE facts USING fts5(title, note, source UNINDEXED, tokenize='porter unicode61')"
    )
    rows = [
        (
            "Middle Stock Band",
            "Low stocks are bottom 30%, medium stocks are the middle 40%, and high stocks are top 30%.",
            "finance:test",
        ),
        (
            "Normans",
            "The Normans in Normandy gave their name to the region in the 10th and 11th centuries.",
            "squad_v2:test",
        ),
    ]
    conn.executemany("INSERT INTO facts(title, note, source) VALUES (?, ?, ?)", rows)
    conn.execute("INSERT INTO facts(facts) VALUES('optimize')")
    conn.commit()
    conn.close()
    with open(db_path, "rb") as f_in, gzip.open(gz_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


class TestHermesDropInBundle(unittest.TestCase):
    def test_runtime_memory_fluid_and_grounding_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            gz_path = tpath / "pack.sqlite.gz"
            _make_sample_fts_gz(tpath / "raw.sqlite", gz_path)

            rt = AiiHermesRuntime(
                brain_db_path=str(tpath / "brain.db"),
                fts5_db_path=str(gz_path),
            )
            try:
                rt.remember_user_fact(
                    topic="tone",
                    fact="Be direct with [M]/[I] tags; never spend money without confirmation.",
                    pin_key="operating_style",
                    replace_topic=True,
                )
                recalled = rt.recall_user_memory("operating style")
                self.assertEqual(len(recalled["pinned_prefs"]), 1)
                self.assertIn("direct", recalled["memory_context"])

                cert = rt.ground_fact(
                    question="What percentage is the middle stock band?",
                    answer="40",
                    gold="40",
                )
                self.assertEqual(cert["status"], "CERTIFIED")
                self.assertTrue(cert["ok"])
                self.assertEqual(cert["grounding"]["source_layer"], "645k_sqlite_fts5")

                wrong = rt.ground_fact(
                    question="What percentage is the middle stock band?",
                    answer="30",
                    gold="40",
                )
                self.assertEqual(wrong["status"], "AMBIGUOUS")
                self.assertTrue(wrong["caught_containment_false_positive"])

                rt.upsert_knowledge_fact(
                    "Hermes Portal Plan",
                    "Nous Portal Plus plan runs 1 container with 4 GB RAM and 25 GB disk.",
                    source="hermes_web",
                )
                fluid = rt.ground_fact(
                    question="How much RAM does Nous Portal Plus provide?",
                    answer="",
                )
                self.assertIn("4 GB RAM", fluid["evidence"])

                tool_bad = rt.verify_tool_action(
                    question="What is the percent change from 480 to 612?",
                    tool="finance",
                    args={"kind": "percent_change", "old_value": 480, "new_value": 132},
                )
                self.assertEqual(tool_bad["status"], "UNGROUNDED")

                forgot = rt.forget_user_memory("operating_style")
                self.assertEqual(forgot["prefs_deleted"], 1)
            finally:
                rt.close()

    def test_offline_grounded_qa_mock_llama(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            gz_path = tpath / "pack.sqlite.gz"
            _make_sample_fts_gz(tpath / "raw.sqlite", gz_path)
            fake_gguf = tpath / "Qwen3-0.6B-Q4_K_M.gguf"
            fake_gguf.write_bytes(b"GGUF")
            fake_cli = tpath / "fake_llama.py"
            fake_cli.write_text(
                "import sys; argv = sys.argv[1:]; "
                "assert '--special' in argv and '-no-cnv' in argv, argv; "
                "sys.stdout.write('<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n40<|im_end|> [end of text]'); "
                "sys.stderr.write('llama_perf_context_print: prompt eval time = 317.30 ms / 65 tokens ( 4.88 ms per token, 204.85 tokens per second)\\n'); "
                "sys.stderr.write('llama_perf_context_print: eval time = 100.0 ms / 2 runs ( 50.0 ms per token, 20.00 tokens per second)\\n')",
                encoding="utf-8",
            )
            fake_bin = tpath / ("fake_llama.bat" if os.name == "nt" else "fake_llama.sh")
            if os.name == "nt":
                fake_bin.write_text(f'@"{sys.executable}" "{fake_cli}" %*\n', encoding="utf-8")
            else:
                fake_bin.write_text(f'#!/usr/bin/env sh\n"{sys.executable}" "{fake_cli}" "$@"\n', encoding="utf-8")
                fake_bin.chmod(0o755)

            rt = AiiHermesRuntime(brain_db_path=str(tpath / "brain.db"), fts5_db_path=str(gz_path))
            rt.llama_bin = str(fake_bin)
            rt.gguf_model = str(fake_gguf)
            try:
                res = rt.offline_grounded_qa("What percentage is the middle stock band?")
                self.assertEqual(res["answer"], "40")
                self.assertTrue(res["offline_zero_quota"])
                self.assertEqual(res["tok_per_sec"], 20.0)
                self.assertEqual(res["verification"]["status"], "CERTIFIED")

                captured = {}

                def _fake_run(cmd, **kwargs):
                    captured["cmd"] = cmd
                    captured["kwargs"] = kwargs
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout="40<|im_end|> [end of text]",
                        stderr=(
                            "prompt eval time = 317.30 ms / 65 tokens ( 4.88 ms per token, 204.85 tokens per second)\n"
                            "eval time = 114.83 ms / 6 runs ( 19.14 ms per token, 52.25 tokens per second)\n"
                        ),
                    )

                with mock.patch("aii_hermes_mcp.subprocess.run", side_effect=_fake_run):
                    res2 = rt.offline_grounded_qa("What percentage is the middle stock band?")
                self.assertEqual(res2["answer"], "40")
                self.assertEqual(res2["tok_per_sec"], 52.25)
                self.assertIn("--special", captured["cmd"])
                self.assertIn("-no-cnv", captured["cmd"])
                self.assertIn("/no_think<|im_end|>", captured["cmd"][captured["cmd"].index("-p") + 1])
                self.assertIs(captured["kwargs"]["stdin"], subprocess.DEVNULL)
                self.assertIn(str(Path(fake_bin).resolve().parent), captured["kwargs"]["env"]["LD_LIBRARY_PATH"])

                from aii_verifier.gate import required_type, canon
                self.assertEqual(required_type("Which South Korean entertainment company launched the album 2014 S/S?"), "any")
                self.assertEqual(canon("YG Entertainment."), "yg entertainment")
                self.assertEqual(canon("0.5"), "0.5")
            finally:
                rt.close()

    def test_stdio_mcp_subprocess_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            gz_path = tpath / "pack.sqlite.gz"
            _make_sample_fts_gz(tpath / "raw.sqlite", gz_path)

            env = dict(os.environ)
            env["AII_BRAIN_DB_PATH"] = str(tpath / "brain.db")
            env["AII_FTS5_DB_PATH"] = str(gz_path)
            env["AII_FTS5_CACHE_DIR"] = str(tpath / "cache")

            msgs = [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "hermes", "version": "1"}},
                },
                {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "remember_user_fact",
                        "arguments": {"topic": "chip", "fact": "Target phone SoC is Snapdragon Hexagon HTP0.", "pin_key": "target_soc"},
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "ground_fact",
                        "arguments": {"question": "When were the Normans in Normandy?", "answer": "10th and 11th centuries"},
                    },
                },
            ]
            stdin_payload = "\n".join(json.dumps(m) for m in msgs) + "\n"
            proc = subprocess.run(
                [sys.executable, str(ROOT / "aii_hermes_mcp.py"), "mcp-stdio"],
                input=stdin_payload,
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
            self.assertEqual(len(lines), 4)
            self.assertEqual(lines[0]["id"], 1)
            tool_names = [t["name"] for t in lines[1]["result"]["tools"]]
            self.assertIn("ground_fact", tool_names)
            self.assertIn("remember_user_fact", tool_names)
            self.assertIn("verify_tool_action", tool_names)
            self.assertFalse(lines[2]["result"]["isError"])
            self.assertEqual(lines[3]["result"]["structuredContent"]["status"], "CERTIFIED")


if __name__ == "__main__":
    unittest.main()
