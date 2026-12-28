"""R-18 (minimal subset): proactive budget integrity.

- The persisted budget file is per-character, so the in-memory cache must be
  keyed by conf_uid: two tabs of the same character previously held separate
  copies and last-persist-wins rewound the other's counts.
- save_proactive_state used one fixed temp path with no lock: concurrent
  saves could interleave/truncate each other.
"""

import json
import os
import tempfile
import threading
import unittest
from types import SimpleNamespace

from src.open_llm_vtuber.proactive_gate import (
    ProactiveBudgetState,
    load_proactive_state,
    save_proactive_state,
    state_path,
)
from src.open_llm_vtuber.websocket_handler import WebSocketHandler

CONF = "budgetchar"


def make_handler():
    handler = WebSocketHandler.__new__(WebSocketHandler)
    handler._proactive_budget_state = {}
    handler.client_contexts = {}
    return handler


def ctx(conf=CONF):
    return SimpleNamespace(character_config=SimpleNamespace(conf_uid=conf))


class BudgetCacheKeyTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old = os.getcwd()
        os.chdir(self._tmp.name)

    def tearDown(self):
        os.chdir(self._old)
        self._tmp.cleanup()

    def test_two_clients_same_character_share_one_budget(self):
        handler = make_handler()
        handler.client_contexts = {"tab-a": ctx(), "tab-b": ctx()}
        a = handler._budget_state("tab-a", CONF)
        b = handler._budget_state("tab-b", CONF)
        self.assertIs(a, b)

        a.daily_request_count = 5
        handler._persist_budget("tab-a", CONF)
        # Tab B must see tab A's count, not a stale private copy.
        self.assertEqual(handler._budget_state("tab-b", CONF).daily_request_count, 5)
        b.daily_request_count = 6
        handler._persist_budget("tab-b", CONF)
        self.assertEqual(load_proactive_state(CONF).daily_request_count, 6)

    def test_different_characters_do_not_share(self):
        handler = make_handler()
        a = handler._budget_state("tab-a", CONF)
        other = handler._budget_state("tab-a", "otherchar")
        self.assertIsNot(a, other)

    def test_evict_only_after_last_client_of_character(self):
        handler = make_handler()
        handler.client_contexts = {"tab-a": ctx(), "tab-b": ctx()}
        state = handler._budget_state("tab-a", CONF)
        state.daily_request_count = 7

        # Tab A leaves but tab B remains: shared object must stay.
        handler.client_contexts.pop("tab-a")
        handler._evict_budget_if_unused("tab-a", CONF)
        self.assertIs(handler._budget_state("tab-b", CONF), state)

        # Last client leaves: persisted, then evicted; reload sees the count.
        handler.client_contexts.pop("tab-b")
        handler._evict_budget_if_unused("tab-b", CONF)
        self.assertEqual(handler._proactive_budget_state, {})
        self.assertEqual(
            handler._budget_state("tab-c", CONF).daily_request_count, 7
        )


class BudgetSaveAtomicityTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old = os.getcwd()
        os.chdir(self._tmp.name)

    def tearDown(self):
        os.chdir(self._old)
        self._tmp.cleanup()

    def test_concurrent_saves_never_tear_the_file(self):
        errors = []

        def save_many(start):
            try:
                for i in range(30):
                    state = ProactiveBudgetState(
                        daily_request_count=start + i,
                        total_proactive_count=start + i,
                    )
                    if not save_proactive_state(CONF, state):
                        errors.append("save returned False")
            except Exception as error:  # pragma: no cover
                errors.append(repr(error))

        threads = [threading.Thread(target=save_many, args=(n * 1000,)) for n in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        with open(state_path(CONF), encoding="utf-8") as handle:
            data = json.load(handle)  # whole JSON, never torn
        self.assertEqual(data["daily_request_count"], data["total_proactive_count"])
        leftovers = [
            name
            for name in os.listdir(os.path.dirname(state_path(CONF)))
            if name.endswith(".tmp")
        ]
        self.assertEqual(leftovers, [])


if __name__ == "__main__":
    unittest.main()
