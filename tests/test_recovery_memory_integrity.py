"""Recovery regression tests (R-03/R-05/R-06/R-07/R-09).

Each test pins a proven data-integrity defect:
- corrupt store files must never be overwritten by a write derived from
  the fail-soft empty load (bytes preserved, failure reported);
- exact character-memory delete removes only the first identical row and
  the websocket handler never falls back to overlap delete;
- attachment read-modify-write transactions are serialised (no lost
  update) and a failed session cascade reports -1, not 0;
- attachment summaries map by their declared index, not array position;
- re-sending a duplicate image in a new session moves the record's
  session_uid so deleting the old history cannot cascade it away;
- purge/delete/clear through one agent invalidates another agent's
  cached attachment selection (shared generation counter).
"""

import asyncio
import hashlib
import json
import os
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import src.open_llm_vtuber.attachment_memory as am
import src.open_llm_vtuber.websocket_handler as wh_mod
from src.open_llm_vtuber.agent.agents.basic_memory_agent import BasicMemoryAgent
from src.open_llm_vtuber.attachment_memory import (
    append_attachment_memory,
    clear_attachment_memories,
    content_hash_for,
    delete_attachment_memories_for_session,
    describe_and_store_attachments,
    load_attachment_memories,
    parse_attachment_summary,
)
from src.open_llm_vtuber.character_state import (
    CharacterState,
    add_character_memory,
    load_character_state,
    remove_character_memory_count,
    reset_character_memory,
    save_character_state,
)
from src.open_llm_vtuber.chat_history_manager import create_new_history
from src.open_llm_vtuber.config_manager import TTSPreprocessorConfig

CONF = "recoverytest"
DATA_URL = "data:image/png;base64,iVBORw0KGgo="
DATA_URL_2 = "data:image/jpeg;base64,/9j/4AAQSkZJRg=="


def record(name="kucing.png", data=DATA_URL, session="sess-a", summary="Kucing oranye."):
    return {
        "filename": name,
        "mime_type": "image/png",
        "source": "upload",
        "content_hash": content_hash_for(data),
        "received_at": "2026-12-28T00:00:00+00:00",
        "session_uid": session,
        "request_id": "req-1",
        "status": "processed",
        "summary": summary,
        "summary_model": "test-model",
        "tz": "Asia/Jakarta",
    }


class TmpCwdTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old = os.getcwd()
        os.chdir(self._tmp.name)

    def tearDown(self):
        os.chdir(self._old)
        self._tmp.cleanup()


class CorruptCharacterStateTest(TmpCwdTestCase):
    def _write_corrupt(self, payload=b"{not json, memories inside"):
        os.makedirs("character_state", exist_ok=True)
        path = os.path.join("character_state", f"{CONF}.json")
        with open(path, "wb") as handle:
            handle.write(payload)
        return path

    def test_add_memory_preserves_corrupt_bytes_and_fails(self):
        path = self._write_corrupt()
        # Read path stays fail-soft.
        self.assertEqual(load_character_state(CONF).memories, [])
        # Write path fails closed instead of wiping the only copy.
        self.assertIsNone(add_character_memory(CONF, "fakta baru"))
        with open(path, "rb") as handle:
            self.assertEqual(handle.read(), b"{not json, memories inside")

    def test_save_and_reset_refuse_corrupt_file(self):
        path = self._write_corrupt(b'{"memories": "bukan list"}')
        self.assertFalse(save_character_state(CONF, CharacterState()))
        self.assertIsNone(reset_character_memory(CONF))
        with open(path, "rb") as handle:
            self.assertEqual(handle.read(), b'{"memories": "bukan list"}')

    def test_non_dict_state_is_corrupt_for_writes(self):
        path = self._write_corrupt(b'["bukan", "dict"]')
        self.assertIsNone(add_character_memory(CONF, "fakta"))
        with open(path, "rb") as handle:
            self.assertEqual(handle.read(), b'["bukan", "dict"]')


class CorruptAttachmentStoreTest(TmpCwdTestCase):
    def _write_corrupt(self, payload=b"{rusak total"):
        os.makedirs("attachment_memory", exist_ok=True)
        path = os.path.join("attachment_memory", f"{CONF}.json")
        with open(path, "wb") as handle:
            handle.write(payload)
        return path

    def test_append_preserves_corrupt_bytes_and_fails(self):
        path = self._write_corrupt()
        self.assertEqual(load_attachment_memories(CONF), [])
        self.assertIsNone(append_attachment_memory(CONF, record()))
        with open(path, "rb") as handle:
            self.assertEqual(handle.read(), b"{rusak total")

    def test_clear_and_cascade_report_minus_one_on_corrupt(self):
        path = self._write_corrupt()
        self.assertEqual(clear_attachment_memories(CONF), -1)
        self.assertEqual(delete_attachment_memories_for_session(CONF, "sess-a"), -1)
        with open(path, "rb") as handle:
            self.assertEqual(handle.read(), b"{rusak total")


class ExactDeleteTest(TmpCwdTestCase):
    def test_exact_delete_removes_only_first_identical_row(self):
        os.makedirs("character_state", exist_ok=True)
        rows = [
            {"text": "Kopi Susu.", "added_at": "1", "explicit": True, "kind": ""},
            {"text": "kopi susu", "added_at": "2", "explicit": True, "kind": ""},
            {"text": "teh manis", "added_at": "3", "explicit": True, "kind": ""},
        ]
        with open(f"character_state/{CONF}.json", "w", encoding="utf-8") as handle:
            json.dump({"memories": rows}, handle)
        state, removed = remove_character_memory_count(CONF, "kopi susu", exact=True)
        self.assertIsNotNone(state)
        self.assertEqual(removed, 1)
        remaining = [row["text"] for row in load_character_state(CONF).memories]
        self.assertEqual(remaining, ["kopi susu", "teh manis"])

    def test_websocket_exact_delete_never_falls_back_to_overlap(self):
        calls = []

        def legacy_remove(text):  # facade without exact kwarg
            calls.append(text)
            return True

        handler = wh_mod.WebSocketHandler.__new__(wh_mod.WebSocketHandler)
        handler.client_contexts = {
            "c1": SimpleNamespace(
                history_uid="hist-1",
                character_config=SimpleNamespace(conf_uid=CONF),
                agent_engine=SimpleNamespace(remove_character_memory=legacy_remove),
            )
        }
        handler._pause_proactive_for_maintenance = AsyncMock()
        handler._resume_proactive_after_maintenance = AsyncMock()
        sent = []

        class Socket:
            async def send_text(self, payload):
                sent.append(json.loads(payload))

        asyncio.run(
            handler._handle_delete_character_memory(
                Socket(), "c1", {"text": "nantii"}
            )
        )
        # The TypeError from the exact call must NOT retry in overlap mode.
        self.assertEqual(calls, [])
        self.assertFalse(sent[0]["success"])


class AttachmentTransactionTest(TmpCwdTestCase):
    def test_concurrent_appends_lose_nothing(self):
        errors = []

        def append_one(index):
            try:
                rec = record(
                    name=f"img{index}.png",
                    data=f"data:image/png;base64,img{index}",
                    summary=f"Gambar nomor {index}.",
                )
                rec["content_hash"] = hashlib.sha256(
                    f"img{index}".encode()
                ).hexdigest()
                if append_attachment_memory(CONF, rec) is None:
                    errors.append(index)
            except Exception as error:  # pragma: no cover
                errors.append((index, repr(error)))

        threads = [threading.Thread(target=append_one, args=(i,)) for i in range(24)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(load_attachment_memories(CONF)), 24)

    def test_session_cascade_save_failure_reports_minus_one(self):
        self.assertIsNotNone(append_attachment_memory(CONF, record()))
        with patch.object(am, "save_attachment_memories", return_value=False):
            self.assertEqual(
                delete_attachment_memories_for_session(CONF, "sess-a"), -1
            )
        # Record still there: the failed cascade deleted nothing.
        self.assertEqual(len(load_attachment_memories(CONF)), 1)


class SummaryIndexMappingTest(TmpCwdTestCase):
    def test_parse_maps_by_index_not_position(self):
        items, reason = parse_attachment_summary(
            json.dumps(
                {
                    "items": [
                        {"index": 1, "visible": True, "summary": "Motor merah."},
                        {"index": 0, "visible": True, "summary": "Kucing oranye."},
                    ]
                }
            ),
            2,
        )
        self.assertIsNone(reason)
        self.assertEqual(items[0]["summary"], "Kucing oranye.")
        self.assertEqual(items[1]["summary"], "Motor merah.")

    def test_describe_stores_summary_on_the_right_image(self):
        response = json.dumps(
            {
                "items": [
                    {"index": 1, "visible": True, "summary": "Motor merah."},
                    {"index": 0, "visible": True, "summary": "Kucing oranye."},
                ]
            }
        )

        class FakeLLM:
            async def chat_completion(self, messages, system=None, tools=None):
                yield response

        stored = asyncio.run(
            describe_and_store_attachments(
                FakeLLM().chat_completion,
                CONF,
                [
                    {
                        "name": "kucing.png",
                        "mime_type": "image/png",
                        "source": "upload",
                        "data": DATA_URL,
                    },
                    {
                        "name": "motor.jpg",
                        "mime_type": "image/jpeg",
                        "source": "upload",
                        "data": DATA_URL_2,
                    },
                ],
                "lihat ini",
                "sess-a",
                "req-1",
                datetime(2026, 12, 28, tzinfo=timezone.utc),
                "Asia/Jakarta",
            )
        )
        by_name = {row["filename"]: row["summary"] for row in stored}
        self.assertEqual(by_name["kucing.png"], "Kucing oranye.")
        self.assertEqual(by_name["motor.jpg"], "Motor merah.")


class DuplicateSessionRefreshTest(TmpCwdTestCase):
    def test_duplicate_in_new_session_moves_session_uid(self):
        first = append_attachment_memory(CONF, record(session="sess-old"))
        self.assertIsNotNone(first)
        # Same bytes re-sent from a new session: still a duplicate (None),
        # but the record must now belong to the live session.
        self.assertIsNone(
            append_attachment_memory(CONF, record(session="sess-new"))
        )
        rows = load_attachment_memories(CONF)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["session_uid"], "sess-new")
        self.assertEqual(rows[0]["summary"], "Kucing oranye.")
        # Deleting the old history no longer cascades the live memory away.
        self.assertEqual(delete_attachment_memories_for_session(CONF, "sess-old"), 0)
        self.assertEqual(len(load_attachment_memories(CONF)), 1)


class FakeLive2D:
    def extract_emotion(self, _text):
        return []


class FakeLLM:
    model = "test-model"
    max_tokens = None

    async def chat_completion(self, messages, system=None, tools=None):
        yield ""


def make_agent(history_uid):
    agent = BasicMemoryAgent(
        llm=FakeLLM(),
        system="persona",
        live2d_model=FakeLive2D(),
        tts_preprocessor_config=TTSPreprocessorConfig(
            remove_special_char=True,
            translator_config={
                "translate_audio": False,
                "translate_provider": "deeplx",
            },
        ),
        context_window_override=2200,
    )
    agent.set_memory_from_history(CONF, history_uid)
    return agent


class CrossClientCacheInvalidationTest(TmpCwdTestCase):
    def test_purge_by_other_agent_drops_cached_selection(self):
        stored = append_attachment_memory(CONF, record(session="sess-a"))
        self.assertIsNotNone(stored)
        agent_a = make_agent(create_new_history(CONF))
        agent_b = make_agent(create_new_history(CONF))
        agent_a._episodic_query = "kucing oranye"
        self.assertEqual(len(agent_a._attachment_selection()), 1)
        # Client B purges; client A's cache must not serve the deleted row.
        status = agent_b.purge_attachment_memory(stored["id"])
        self.assertTrue(status["attachment_removed"])
        self.assertEqual(agent_a._attachment_selection(), [])

    def test_clear_by_other_agent_drops_cached_selection(self):
        append_attachment_memory(CONF, record(session="sess-a"))
        agent_a = make_agent(create_new_history(CONF))
        agent_b = make_agent(create_new_history(CONF))
        agent_a._episodic_query = "kucing oranye"
        self.assertEqual(len(agent_a._attachment_selection()), 1)
        self.assertEqual(agent_b.clear_attachment_memories(), 1)
        self.assertEqual(agent_a._attachment_selection(), [])


if __name__ == "__main__":
    unittest.main()
