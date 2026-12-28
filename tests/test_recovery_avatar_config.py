"""Recovery R-29/R-30/R-26: avatar None guards, config-switch atomicity,
voice-toggle persistence honesty.

A bad Live2D model name must fail soft everywhere (not crash the first
WebSocket connect), a failed config switch must restore the previous
state exactly, and a voice-output toggle whose disk write fails must
not be broadcast as durably persisted.
"""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch


def _bare_context():
    from src.open_llm_vtuber.service_context import ServiceContext

    context = ServiceContext.__new__(ServiceContext)
    context.config = None
    context.system_config = None
    context.character_config = SimpleNamespace(live2d_model_name="mao_pro")
    context.live2d_model = SimpleNamespace(model_info={"name": "old"})
    context.asr_engine = object()
    context.tts_engine = object()
    context.vad_engine = None
    context.agent_engine = object()
    context.translate_engine = None
    context.mcp_server_registery = None
    context.tool_adapter = None
    context.tool_manager = None
    context.mcp_client = None
    context.tool_executor = None
    context.system_prompt = None
    context.mcp_prompt = ""
    context.history_uid = ""
    context.send_text = None
    context.client_uid = None
    context.voice_output_enabled = True
    context.user_timezone = None
    return context


class AvatarNoneGuardTest(unittest.TestCase):
    def test_failed_init_live2d_clears_stale_model(self):
        context = _bare_context()
        context.init_live2d("model-yang-tidak-ada")
        self.assertIsNone(context.live2d_model)

    def test_shipped_character_references_resolve(self):
        # R-31: every non-commented live2d_model_name in characters/
        # must exist in model_dict.json.
        import glob
        import re

        with open("model_dict.json", encoding="utf-8") as fh:
            known = {entry["name"] for entry in json.load(fh)}
        for path in glob.glob("characters/*.yaml"):
            for line in open(path, encoding="utf-8"):
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                match = re.match(r'live2d_model_name:\s*"?([\w-]+)"?', stripped)
                if match:
                    self.assertIn(match.group(1), known, f"{path}: {match.group(1)}")


class ConfigSwitchAtomicityTest(unittest.IsolatedAsyncioTestCase):
    async def test_failed_load_restores_previous_state(self):
        context = _bare_context()
        old_asr = context.asr_engine
        old_model = context.live2d_model

        fake_character = MagicMock()
        fake_character.live2d_model_name = "mao_pro"
        fake_config = MagicMock()
        fake_config.character_config = fake_character
        fake_config.system_config = MagicMock()

        # ASR init explodes mid-sequence, after live2d was replaced.
        with patch.object(
            context, "init_asr", side_effect=RuntimeError("asr boom")
        ):
            with self.assertRaises(RuntimeError):
                await context.load_from_config(fake_config)

        self.assertIs(context.asr_engine, old_asr)
        self.assertIs(context.live2d_model, old_model)
        self.assertIsNone(context.config)


class VoiceToggleHonestyTest(unittest.IsolatedAsyncioTestCase):
    def _handler(self, context):
        from src.open_llm_vtuber.websocket_handler import WebSocketHandler

        handler = WebSocketHandler.__new__(WebSocketHandler)
        handler.client_contexts = {"c1": context}
        handler.client_connections = {}
        handler.default_context_cache = None
        return handler

    async def test_failed_persist_is_reported_not_claimed(self):
        context = SimpleNamespace(
            voice_output_enabled=True,
            character_config=SimpleNamespace(conf_uid="id_mili_01"),
        )
        handler = self._handler(context)
        sent = []

        class _WS:
            async def send_text(self, payload):
                sent.append(json.loads(payload))

        with patch(
            "src.open_llm_vtuber.websocket_handler.set_character_voice_output_enabled",
            return_value=None,
        ):
            await handler._handle_voice_output_toggle(
                _WS(), "c1", {"enabled": False}
            )
        self.assertFalse(context.voice_output_enabled)
        self.assertEqual(sent[-1]["type"], "voice-output-state")
        self.assertFalse(sent[-1]["enabled"])
        self.assertFalse(sent[-1]["persisted"])

    async def test_string_false_is_not_truthy(self):
        context = SimpleNamespace(
            voice_output_enabled=True,
            character_config=SimpleNamespace(conf_uid="id_mili_01"),
        )
        handler = self._handler(context)
        sent = []

        class _WS:
            async def send_text(self, payload):
                sent.append(json.loads(payload))

        with patch(
            "src.open_llm_vtuber.websocket_handler.set_character_voice_output_enabled",
            return_value=object(),
        ):
            await handler._handle_voice_output_toggle(
                _WS(), "c1", {"enabled": "false"}
            )
        self.assertFalse(context.voice_output_enabled)
        self.assertTrue(sent[-1]["persisted"])


if __name__ == "__main__":
    unittest.main()
