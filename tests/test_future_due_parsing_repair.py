"""R-20: due-parsing integrity for future intentions.

Proven defects pinned here:
- duration "selama 2 jam" became a relative due delta
- bare quantity "beli 3 buku" became hour 03:00
- "minggu depan" resolved to next Sunday + 7 instead of +7 days
- invalid "jam 25:99" silently clamped to 23:59
- "tahun depan" had no due date
- invalid/None tz fell back to server-local time
- due plans stayed pending/upcoming forever
- pending ordering compared ISO strings across UTC offsets
"""

import unittest
from datetime import datetime, timedelta, timezone

from src.open_llm_vtuber.future_intentions import (
    STATUS_EXPIRED,
    STATUS_PENDING,
    add_future_intention,
    build_future_intention_context,
    detect_any_future_intention,
    detect_future_plan,
    expire_due_plans,
    parse_relative_delta,
    pending_intentions,
)

JKT = "Asia/Jakarta"
# Monday 2026-12-28 12:00 WIB.
NOW = datetime(2026, 12, 28, 5, 0, tzinfo=timezone.utc)


def due(text, tz=JKT):
    found = detect_any_future_intention(text, now=NOW, tz=tz)
    return found.due_at if found else None


class RelativeDeltaTest(unittest.TestCase):
    def test_duration_is_not_a_delta(self):
        self.assertIsNone(parse_relative_delta("selama 2 jam"))
        self.assertIsNone(parse_relative_delta("aku tidur 2 jam"))
        self.assertIsNone(parse_relative_delta("kerja sejam penuh"))
        self.assertIsNone(parse_relative_delta("for 2 hours"))

    def test_explicit_offsets_still_parse(self):
        self.assertEqual(parse_relative_delta("dalam 2 jam"), timedelta(hours=2))
        self.assertEqual(parse_relative_delta("2 jam lagi"), timedelta(hours=2))
        self.assertEqual(parse_relative_delta("sejam lagi"), timedelta(hours=1))
        self.assertEqual(parse_relative_delta("in 30 minutes"), timedelta(minutes=30))


class ClockParsingTest(unittest.TestCase):
    def test_bare_quantity_is_not_an_hour(self):
        # besok 07:00 WIB default, not 03:00 from "3 buku".
        self.assertEqual(
            due("besok aku mau beli 3 buku"),
            "2026-12-29T00:00:00+00:00",
        )

    def test_explicit_clock_still_works(self):
        self.assertEqual(
            due("besok aku mau beli buku jam 9"),
            "2026-12-29T02:00:00+00:00",
        )

    def test_invalid_clock_is_undated_not_clamped(self):
        self.assertIsNone(due("besok aku ada acara jam 25:99"))
        self.assertIsNone(due("tolong ingetin aku jam 25:99 buat minum obat"))


class RelativeDayTest(unittest.TestCase):
    def test_minggu_depan_is_plus_seven_days(self):
        # Monday + 7 days at 07:00 WIB, not Sunday + 7.
        self.assertEqual(
            due("minggu depan aku ada ujian"),
            "2027-01-04T00:00:00+00:00",
        )

    def test_hari_minggu_depan_is_next_weeks_sunday(self):
        # Sunday 2027-01-10 07:00 WIB.
        self.assertEqual(
            due("hari minggu depan aku ada acara keluarga"),
            "2027-01-10T00:00:00+00:00",
        )

    def test_tahun_depan_is_plus_one_year(self):
        self.assertEqual(
            due("tahun depan aku mau belajar gitar"),
            "2027-12-28T00:00:00+00:00",
        )


class TimezoneFallbackTest(unittest.TestCase):
    def test_invalid_and_none_tz_use_jakarta_not_server_local(self):
        expected = "2026-12-29T00:00:00+00:00"  # besok 07:00 WIB
        self.assertEqual(due("besok aku ada ujian", tz=None), expected)
        self.assertEqual(due("besok aku ada ujian", tz="Bukan/Zona"), expected)

    def test_context_rendering_invalid_tz_uses_jakarta(self):
        stored = [
            {
                "id": "a",
                "text": "besok aku ada ujian",
                "due_at": "2026-12-29T00:00:00+00:00",
                "created_at": "2026-12-28T05:00:00+00:00",
                "status": "pending",
                "kind": "plan",
            }
        ]
        block = build_future_intention_context(stored, tz="Bukan/Zona")
        self.assertIn("07:00", block)
        self.assertIn("WIB", block)


class PlanLifecycleTest(unittest.TestCase):
    def _plan(self, due_at, status=STATUS_PENDING, kind="plan", row_id="p1"):
        return {
            "id": row_id,
            "text": "aku ada ujian",
            "due_at": due_at,
            "created_at": "2026-12-20T05:00:00+00:00",
            "status": status,
            "kind": kind,
        }

    def test_long_past_due_plan_expires(self):
        rows, changed = expire_due_plans(
            [self._plan("2026-12-25T00:00:00+00:00")], now=NOW
        )
        self.assertTrue(changed)
        self.assertEqual(rows[0]["status"], STATUS_EXPIRED)
        self.assertEqual(pending_intentions(rows), [])

    def test_recently_due_plan_stays_pending_within_grace(self):
        rows, changed = expire_due_plans(
            [self._plan("2026-12-28T00:00:00+00:00")], now=NOW
        )
        self.assertFalse(changed)
        self.assertEqual(rows[0]["status"], STATUS_PENDING)

    def test_reminders_and_undated_plans_never_expire(self):
        rows, changed = expire_due_plans(
            [
                self._plan(
                    "2026-12-20T00:00:00+00:00", kind="reminder", row_id="r1"
                ),
                self._plan(None, row_id="p2"),
            ],
            now=NOW,
        )
        self.assertFalse(changed)
        self.assertTrue(all(r["status"] == STATUS_PENDING for r in rows))

    def test_capture_path_sweeps_expired_plans(self):
        detected = detect_future_plan("besok aku ada lomba", now=NOW, tz=JKT)
        rows = add_future_intention(
            [self._plan("2026-12-20T00:00:00+00:00")], detected
        )
        by_id = {row["id"]: row for row in rows}
        self.assertEqual(by_id["p1"]["status"], STATUS_EXPIRED)

    def test_past_due_plan_not_rendered_upcoming(self):
        block = build_future_intention_context(
            [self._plan("2020-01-01T00:00:00+00:00")], tz=JKT
        )
        self.assertIn("past-due", block)
        self.assertNotIn("(upcoming user plan", block)


class PendingOrderingTest(unittest.TestCase):
    def test_orders_by_instant_not_iso_string(self):
        # 07:00+07:00 == 00:00Z is EARLIER than 01:00Z, but sorts later
        # as a string.
        stored = [
            {
                "id": "later",
                "text": "acara kedua",
                "due_at": "2026-12-29T01:00:00+00:00",
                "created_at": "2026-12-28T05:00:00+00:00",
                "status": "pending",
                "kind": "plan",
            },
            {
                "id": "earlier",
                "text": "acara pertama",
                "due_at": "2026-12-29T07:00:00+07:00",
                "created_at": "2026-12-28T05:00:00+00:00",
                "status": "pending",
                "kind": "plan",
            },
            {
                "id": "undated",
                "text": "acara tanpa tanggal",
                "due_at": None,
                "created_at": "2026-12-28T05:00:00+00:00",
                "status": "pending",
                "kind": "plan",
            },
        ]
        self.assertEqual(
            [row["id"] for row in pending_intentions(stored)],
            ["earlier", "later", "undated"],
        )


if __name__ == "__main__":
    unittest.main()
