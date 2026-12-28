"""R-15: group member turns must persist with a stable msg_id and emit
the canonical ai-final frame, like the single-conversation path.

Regression: handle_group_member_turn stored full_response with no msg_id
(retries duplicated the row), never emitted ai-final (group bubbles never
reconciled), and its for/else always logged "skipping storing" even after
storing. skip_history was ignored entirely.
"""

import asyncio
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.open_llm_vtuber.agent.output_types import (
    Actions,
    DisplayText,
    SentenceOutput,
)
from src.open_llm_vtuber.chat_history_manager import get_history
from src.open_llm_vtuber.conversations import conversation_utils as cu_mod
from src.open_llm_vtuber.conversations.group_conversation import (
    handle_group_member_turn,
)
from src.open_llm_vtuber.conversations.tts_manager import TTSTaskManager
from src.open_llm_vtuber.conversations.types import GroupConversationState


class FakeAgent:
    async def chat(self, input_data):
        yield SentenceOutput(
            display_text=DisplayText(text="Balasan grup.", name="Mili", avatar=""),
            tts_text="Balasan grup.",
            actions=Actions(),
        )


class FakeSocket:
    def __init__(self):
        self.sent = []

    async def send_text(self, payload):
        self.sent.append(payload)

    def frames(self, frame_type):
        out = []
        for payload in self.sent:
            try:
                frame = json.loads(payload)
            except (TypeError, ValueError):
                continue
            if frame.get("type") == frame_type:
                out.append(frame)
        return out


def make_context(conf_uid, history_uid):
    return SimpleNamespace(
        history_uid=history_uid,
        user_timezone="Asia/Jakarta",
        voice_output_enabled=False,
        asr_engine=None,
        live2d_model=None,
        tts_engine=None,
        translate_engine=None,
        character_config=SimpleNamespace(
            conf_uid=conf_uid,
            character_name="Mili",
            avatar="",
            human_name="Human",
        ),
        agent_engine=FakeAgent(),
    )


class GroupAiFinalTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old = os.getcwd()
        os.chdir(self._tmp.name)
        for conf in ("conf-a", "conf-b"):
            os.makedirs(os.path.join("chat_history", conf), exist_ok=True)
            for uid in ("hist-a", "hist-b"):
                with open(
                    os.path.join("chat_history", conf, f"{uid}.json"), "w"
                ) as handle:
                    json.dump(
                        [{"role": "metadata", "timestamp": "2026-12-28T00:00:00+00:00"}],
                        handle,
                    )

    def tearDown(self):
        os.chdir(self._old)
        self._tmp.cleanup()

    async def _run_turn(self, skip_history=False):
        contexts = {
            "member-a": make_context("conf-a", "hist-a"),
            "member-b": make_context("conf-b", "hist-b"),
        }
        sockets = {"member-a": FakeSocket(), "member-b": FakeSocket()}
        state = GroupConversationState(group_id="g1")
        state.conversation_history = ["Human: halo"]
        state.memory_index = {"member-a": 0, "member-b": 0}
        state.group_queue = []

        async def _broadcast(*args):
            return None

        with patch.object(cu_mod, "PLAYBACK_COMPLETE_TIMEOUT_S", 0.05):
            await handle_group_member_turn(
                current_member_uid="member-a",
                state=state,
                client_contexts=contexts,
                client_connections=sockets,
                broadcast_func=_broadcast,
                group_members=["member-a", "member-b"],
                images=None,
                tts_manager=TTSTaskManager(),
                metadata={"latency_request_id": "req-1"},
                skip_history=skip_history,
            )
        return sockets

    async def test_persists_with_stable_msg_id_and_emits_ai_final(self):
        sockets = await self._run_turn()
        rows_a = [r for r in get_history("conf-a", "hist-a") if r.get("role") == "ai"]
        rows_b = [r for r in get_history("conf-b", "hist-b") if r.get("role") == "ai"]
        self.assertEqual(len(rows_a), 1)
        self.assertEqual(len(rows_b), 1)
        self.assertTrue(rows_a[0].get("msg_id"))
        self.assertEqual(rows_a[0]["msg_id"], rows_b[0]["msg_id"])
        self.assertEqual(rows_a[0]["content"], "Balasan grup.")

        for uid, history_uid in (("member-a", "hist-a"), ("member-b", "hist-b")):
            finals = sockets[uid].frames("ai-final")
            self.assertEqual(len(finals), 1, f"{uid} finals: {finals}")
            self.assertEqual(finals[0]["history_uid"], history_uid)
            self.assertEqual(finals[0]["request_id"], "req-1")
            self.assertEqual(finals[0]["msg_id"], rows_a[0]["msg_id"])
            self.assertEqual(finals[0]["text"], "Balasan grup.")

    async def test_skip_history_stores_nothing_and_emits_no_final(self):
        sockets = await self._run_turn(skip_history=True)
        self.assertEqual(
            [r for r in get_history("conf-a", "hist-a") if r.get("role") == "ai"],
            [],
        )
        self.assertEqual(sockets["member-a"].frames("ai-final"), [])
        self.assertEqual(sockets["member-b"].frames("ai-final"), [])


if __name__ == "__main__":
    unittest.main()
