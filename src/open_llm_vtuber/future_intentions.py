"""Future intentions — reminder requests AND natural future plans.

Two capture paths share one bounded store (same ``character_state`` file —
NOT a new memory system):

- ``reminder``: explicit request ("tolong ingetin aku besok jam 7 ...").
  Narrow verb + anchor grammar (unchanged).
- ``plan`` (Phase 7): natural first-person future declaration ("besok aku
  ada ujian", "Selasa aku bakal nanya lagi soal bug websocket").
  Narrow subject + marker grammar; hypotheticals, questions, general
  statements and stage-direction roleplay are rejected. False positive is
  worse than false negative, so the grammar stays small on purpose.

Layer separation:
- episodic memory: something that already happened (past only by design).
- character memories: durable facts ("ingat ...") — transient tasks rejected.
- interaction preferences: HOW Mili talks.
- future intentions (this module): WHAT the user will do / must be reminded
  about, WHEN (absolute UTC ``due_at``, or None when undated).

No LLM call, no scheduler, no background work. Relative labels ("besok",
"Selasa", "nanti") are resolved ONCE at capture into ``due_at`` and never
persisted as truth. Undated plans (``due_at=None``) are recallable but never
proactively due.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence
from zoneinfo import ZoneInfo

from loguru import logger

from .time_provider import (
    ensure_aware as _now_aware,
    parse_iso as _parse_iso,
    resolve_tz as _resolve_tz,
    user_now,
    utc_iso as _utc_iso,
    utc_now,
)

STATUS_PENDING = "pending"
STATUS_DONE = "done"
STATUS_CANCELLED = "cancelled"
STATUS_EXPIRED = "expired"

# A dated plan whose moment passed stays visible briefly (it may still be
# delivered/consumed, and "gimana ujiannya?" context is useful), then it must
# leave pending instead of rendering as upcoming forever.
_PLAN_EXPIRY_GRACE = timedelta(hours=24)

# Fallback when no/invalid user timezone is known. Matches
# BasicMemoryAgent._effective_user_timezone; never the server-local zone
# (``astimezone(None)``), which silently shifts due times by the VPS offset.
_DEFAULT_TZ = "Asia/Jakarta"

KIND_REMINDER = "reminder"
KIND_PLAN = "plan"

_MAX_INTENTION_CHARS = 220
_MAX_PENDING = 20
_MIN_PLAN_CHARS = 12

# Reminder verbs: the user asks Mili to remind them or take on a scheduled task.
_REMINDER_VERB = re.compile(
    r"\b(?:"
    r"ingetin|ingetkan|ingatkan|ingatkah|jangan\s+lupa|jgn\s+lupa|"
    r"reminder|remind|tolong\s+ingat|catat\s+buat\s+besok|"
    r"bangunin|bangunkan|"
    r"tanyakan|tanya|tanyain|tanya(?:kan)?\s+(?:ke\s+aku|sama\s+aku|apakah)|"
    r"kabari|kabarin|kasih\s+tahu|kasih\s+tau|beritahu|beritahu\s+aku|"
    r"cek|periksa|follow\s*up|"
    r"bilang(?:in)?(?:\s+(?:ke\s+aku|sama\s+aku|padaku))?"
    r")\b",
    re.IGNORECASE,
)

# Indonesian & English number words for relative time intervals
_NUMBER_WORDS = {
    "seperempat": 0.25,
    "setengah": 0.5,
    "tiga perempat": 0.75,
    "se": 1.0,
    "satu": 1.0,
    "dua": 2.0,
    "tiga": 3.0,
    "empat": 4.0,
    "lima": 5.0,
    "enam": 6.0,
    "tujuh": 7.0,
    "delapan": 8.0,
    "sembilan": 9.0,
    "sepuluh": 10.0,
    "sebelas": 11.0,
    "dua belas": 12.0,
    "duabelas": 12.0,
    "lima belas": 15.0,
    "limabelas": 15.0,
    "dua puluh": 20.0,
    "duapuluh": 20.0,
    "dua puluh lima": 25.0,
    "tiga puluh": 30.0,
    "tigapuluh": 30.0,
    "empat puluh": 40.0,
    "lima puluh": 50.0,
}

_RELATIVE_RE = re.compile(
    r"(?:dalam\s+)?(?P<val>\d+(?:\.\d+)?|seperempat|setengah|tiga\s*perempat|se|satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh|sebelas|dua\s*belas|duabelas|lima\s*belas|limabelas|dua\s*puluh|duapuluh|tiga\s*puluh|tigapuluh|empat\s*puluh|lima\s*puluh)\s*(?P<unit>detik|menit|jam|hari|minggu|seconds?|minutes?|hours?|days?|weeks?)(?:\s+lagi)?",
    re.IGNORECASE,
)

_SHORTHAND_RE = re.compile(
    r"(?:dalam\s+)?(?P<short>setengah\s+jam|seperempat\s+jam|sejam|semenit|sehari|seminggu)(?:\s+lagi)?",
    re.IGNORECASE,
)


_DURATION_PREFIX = re.compile(r"\b(?:selama|for)\s*$", re.IGNORECASE)


def _is_relative_context(text: str, match: "re.Match") -> bool:
    """True when a quantity+unit is a future offset, not a duration.

    "dalam 2 jam" / "2 jam lagi" / "in 2 hours" / "2 hours from now" are
    offsets. A bare quantity ("tidur 2 jam", "selama 2 jam", "kerja sejam")
    is a duration and must never become a due time.
    """
    before = text[: match.start()]
    after = text[match.end() :]
    if _DURATION_PREFIX.search(before):
        return False
    matched = match.group(0).lower()
    if matched.startswith(("dalam", "in ")):
        return True
    if re.search(r"\b(?:dalam|in)\s+$", before, re.IGNORECASE):
        return True
    if re.match(r"\s+(?:lagi|kemudian|from\s+now)\b", after, re.IGNORECASE):
        return True
    # The regexes already swallow a trailing "lagi" when present.
    return matched.rstrip().endswith("lagi")


def parse_relative_delta(text: str) -> Optional[timedelta]:
    """Parse relative time intervals in Indonesian and English.

    Only explicit future offsets count (see :func:`_is_relative_context`);
    durations such as "selama 2 jam" return None.
    """
    for m_short in _SHORTHAND_RE.finditer(text):
        if not _is_relative_context(text, m_short):
            continue
        s = m_short.group("short").lower().replace(" ", "")
        if s == "setengahjam":
            return timedelta(minutes=30)
        if s == "seperempatjam":
            return timedelta(minutes=15)
        if s == "sejam":
            return timedelta(hours=1)
        if s == "semenit":
            return timedelta(minutes=1)
        if s == "sehari":
            return timedelta(days=1)
        if s == "seminggu":
            return timedelta(days=7)
    for m in _RELATIVE_RE.finditer(text):
        if not _is_relative_context(text, m):
            continue
        val_str = m.group("val").lower().strip()
        unit = m.group("unit").lower().strip()
        val = (
            float(val_str)
            if val_str.replace(".", "", 1).isdigit()
            else _NUMBER_WORDS.get(val_str)
        )
        if val is not None:
            if unit in ("detik", "second", "seconds"):
                return timedelta(seconds=val)
            if unit in ("menit", "minute", "minutes"):
                return timedelta(minutes=val)
            if unit in ("jam", "hour", "hours"):
                return timedelta(minutes=int(val * 60)) if val < 1.0 else timedelta(hours=val)
            if unit in ("hari", "day", "days"):
                return timedelta(days=val)
            if unit in ("minggu", "week", "weeks"):
                return timedelta(days=val * 7)
    return None


# Future anchors: when. Kept explicit; relative intervals, specific times,
# days of the week, or broad day words. Anything without a resolvable time
# stores with due_at=None (triggers clarification receipt).
_FUTURE_ANCHOR = re.compile(
    r"\b(?:"
    r"besok|lusa|nanti|sore\s+ini|malam\s+ini|hari\s+ini|pagi\s+ini|siang\s+ini|"
    r"minggu\s+depan|bulan\s+depan|tahun\s+depan|"
    r"tomorrow|tonight|next\s+week|next\s+month|next\s+year|"
    r"(?:senin|selasa|rabu|kamis|jumat|sabtu|minggu)\s+depan|"
    r"next\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"hari\s+(?:senin|selasa|rabu|kamis|jumat|sabtu|minggu)|"
    r"senin|selasa|rabu|kamis|jumat|sabtu|minggu|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"jam\s*\d{1,2}(?:[:.]\d{2})?|pukul\s*\d{1,2}(?:[:.]\d{2})?|"
    r"\b\d{1,2}[:.]\d{2}\b|"
    r"(?:dalam\s+)?(?:\d+|seperempat|setengah|tiga\s*perempat|se|satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh|sebelas|dua\s*belas|duabelas|lima\s*belas|limabelas|dua\s*puluh|duapuluh|tiga\s*puluh|tigapuluh)\s*(?:detik|menit|jam|hari|minggu)\s+lagi|"
    r"dalam\s+(?:\d+|seperempat|setengah|tiga\s*perempat|se|satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh|sebelas|dua\s*belas|duabelas|lima\s*belas|limabelas|dua\s*puluh|duapuluh|tiga\s*puluh|tigapuluh)\s*(?:detik|menit|jam|hari|minggu)|"
    r"(?:dalam\s+)?(?:setengah\s+jam|seperempat\s+jam|sejam|semenit|sehari|seminggu)(?:\s+lagi)?|"
    r"pagi|siang|sore|malam"
    r")\b",
    re.IGNORECASE,
)

# First-person subject: plans are statements about the USER's own future.
# Third-person/general narration ("orang biasanya kerja besok") has no
# subject here and is rejected. Fiction with a first-person narrator is a
# documented residual risk; verbatim recall (never invented detail) bounds it.
_PLAN_SUBJECT = re.compile(
    r"\b(?:aku|gw|gue|gua|saya|ane)\b",
    re.IGNORECASE,
)

# Strong plan markers: an explicit future anchor or a strong intent verb.
# These are enough with a first-person subject. "mau" is deliberately NOT
# here: bare "aku mau ..." is also how people ask for things or describe an
# immediate desire, so it needs a separate substance check below.
_PLAN_STRONG_MARKER = re.compile(
    r"\b(?:besok|lusa|nanti|minggu\s+depan|bulan\s+depan|tahun\s+depan|"
    r"senin|selasa|rabu|kamis|jumat|sabtu|minggu|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"tomorrow|next\s+week|next\s+month|next\s+year|"
    r"bakal|akan|rencana|berencana|planning|will\b|going\s+to|"
    r"jam\s*\d{1,2}(?:[:.]\d{2})?|pukul\s*\d{1,2}(?:[:.]\d{2})?)\b",
    re.IGNORECASE,
)

# "mau" is a weak marker. It is accepted only when the clause is a concrete
# plan, not a request for help or a vague immediate desire.
_PLAN_MAU = re.compile(r"\bmau\b", re.IGNORECASE)

# Requests / vague desire clauses that must never be stored as plans.
# Examples: "aku mau minta tolong anu", "mau yang enak enak", "mau itu lagi".
_PLAN_MAU_REJECT = re.compile(
    r"\bmau\s+(?:yang|itu|ini|anu|apa|sih|dong|deh|aja|saja|juga|lagi|yg)\b|"
    r"\bmau\s+(?:minta|mohon)\b|"
    r"\bmau\s+(?:tolong|bantuan|dibantu)\b|"
    r"\bmau\s+(?:kamu|lu|loe|anda)\b",
    re.IGNORECASE,
)

# Reject casual banter, emotional outbursts, complaints, sexual/intimate talk,
# roleplay framing, or teasing from being stored as plans.
_CASUAL_BANTER_REJECT = re.compile(
    r"\b(?:"
    r"gak\s+sabar|tidak\s+sabar|penasaran|kangen|rindu|senang|sedih|takut|kecewa|marah|kesal|"
    r"capek|lelah|bingung|pusing|mager|ngantuk|sange|nafsu|betah|santai|"
    r"minta\s+jatah|peluk(?:an)?|cium(?:an)?|nenen|remes|desah|crot|basah|ngaceng|"
    r"kontol|memek|pepek|itil|hantam|telanjang|binal|cabul|manjain|"
    r"ronde\s+\d+|ronde\s+kedua|ronde\s+ketiga|ronde\s+keempat|lubang|"
    r"kucing\s+yang\s+penurut|tendang\s+istri|"
    r"asik\b|wah\b|aduh\b|haha\b|hehe\b|wkwk\b|lol\b|canda\b|bercanda\b|"
    r"seru\b|serunya\b|deg-degan|degdegan"
    r")\b",
    re.IGNORECASE,
)

# Mandatory action verbs for natural plans. A true plan requires a concrete
# future action/task, not just emotion or chatter.
_PLAN_ACTION_VERBS = re.compile(
    r"\b(?:"
    r"belajar|mempelajari|nanya|bertanya|tanya|"
    r"pergi|berangkat|datang|pulang|bikin|membuat|kerjakan|mengerjakan|"
    r"selesai|menyelesaikan|ikut|mengikuti|ambil|mengambil|beli|membeli|"
    r"pesan|memesan|masak|memasak|latihan|berlatih|nulis|menulis|"
    r"baca|membaca|kerja|bekerja|kuliah|sekolah|olahraga|gym|workout|"
    r"buka|membuka|daftar|mendaftar|cari|mencari|revisi|ngoding|coding|"
    r"meeting|presentasi|jalan-jalan|liburan|pindah|istirahat|tidur|bangun|"
    r"cek|periksa|mengecek|evaluasi|diskusi|telepon|hubungi|chat|kirim|unggah|upload|"
    r"download|install|deploy|tes|testing|uji|"
    r"ingat(?:kan)?|inget(?:in)?|"
    r"makan|minum|kunjung|mengunjungi|ketemu|bertemu|nonton|menonton|belanja|main|bermain|push\s*up"
    r")\b",
    re.IGNORECASE,
)

# A request for help is not a plan, even when the sentence has a strong
# future marker ("aku akan minta tolong ...").
_PLAN_REQUEST = re.compile(
    r"\b(?:minta\s+(?:tolong|bantuan)|mohon)\b",
    re.IGNORECASE,
)

# Concrete actions that make a bare "aku mau ..." a future plan even without
# an explicit time. Kept narrow; false negatives are acceptable here.
_PLAN_MAU_ACTION = re.compile(
    r"\bmau\b[^.!?]{0,80}?\b(?:mulai|memulai|belajar|nanya|bertanya|"
    r"pergi|berangkat|datang|pulang|bikin|membuat|kerjakan|mengerjakan|"
    r"selesai|menyelesaikan|ikut|mengikuti|ambil|mengambil|beli|membeli|"
    r"pesan|memesan|masak|memasak|latihan|berlatih|nulis|menulis|"
    r"baca|membaca|kerja|bekerja|kuliah|sekolah|olahraga|pindah|"
    r"buka|membuka|daftar|mendaftar|cari|mencari|revisi|ngoding|coding|"
    r"meeting|presentasi|jalan-jalan)\b",
    re.IGNORECASE,
)

# Uncertainty / conditional: a plan that might not happen is not a plan.
_HYPOTHETICAL = re.compile(
    r"\b(?:kalau|kalo|jika|jikalau|bila|mungkin|misalnya|misal|seandainya|"
    r"andaikan|kayaknya|barangkali|siapa\s+tahu|maybe|if\b|perhaps)\b",
    re.IGNORECASE,
)

# Habitual statements describe routine, not a dated future intention.
_HABITUAL = re.compile(
    r"\b(?:biasanya|selalu|sering|setiap\s+(?:hari|pagi|minggu|bulan)|"
    r"tiap\s+(?:hari|pagi)|kebiasaan|usually|always|every\s+day)\b",
    re.IGNORECASE,
)

# Stage directions / quoted speech: roleplay framing, not a certain plan.
_ROLEPLAY_FRAME = re.compile(r"^\s*[\*\(>]|[\*]$")

# Questions that are pure recall checks, not reminder requests.
_RECALL_QUESTION = re.compile(
    r"^(?:kamu|lu|mili)?\s*(?:masih\s+)?(?:ingat|inget)\b.*\?\s*$",
    re.IGNORECASE,
)

# Delivery verbs: the user tells Mili WHAT to say, without naming the product
# word "reminder". Only combined with a context reference below, so ordinary
# "nanti jam 7 bilang ke ibu" is not captured.
_DELIVERY_VERB = re.compile(
    r"\b(?:bilang(?:in)?|ucapin|ucapkan|sampaikan|kirim|sebutin|sebutkan|"
    r"ulangi|ulang|katakan)\b",
    re.IGNORECASE,
)

# Direction guard: "aku akan ingatkan kamu" / "nanti aku bilang kaya tadi"
# describes the USER as the actor, not a request for Mili. Requests that
# contain "minta/tolong" or an addressee before the verb stay valid, and a
# first-person object immediately after the verb ("ingetin aku bilang ...")
# is not treated as the actor.
_FIRST_PERSON_SUBJECT = re.compile(
    r"\b(?:aku|gw|gue|gua|saya|ane)\b",
    re.IGNORECASE,
)
_ACTOR_REQUEST_OR_ADDRESSEE = re.compile(
    r"\b(?:minta|mohon|tolong|kamu|kau|lu|loe|kalian)\b",
    re.IGNORECASE,
)
_OBJECT_VERB_SUFFIX = re.compile(
    r"\b(?:"
    r"ingetin|ingetkan|ingatkan|ingatkah|remind|"
    r"bangunin|bangunkan|tanyakan|tanya|tanyain|kabari|kabarin|beritahu|"
    r"bilang(?:in)?|ucapin|ucapkan|sampaikan|kirim|sebutin|sebutkan|"
    r"ulangi|ulang|katakan"
    r")\s*$",
    re.IGNORECASE,
)

# Context references: the payload lives in the previous conversation turn.
# This is the narrow bridge between "bilang kaya tadi lagi ya" and the earlier
# explicit reminder ("... dengan bilang 'TES PENGINGAT BERHASIL'").
_CONTEXT_REFERENCE = re.compile(
    r"\b(?:kaya(?:k)?\s+tadi|seperti\s+tadi|sama\s+(?:kaya(?:k)?|seperti)\s+tadi|"
    r"yang\s+tadi|tadi\s+lagi|lagi\s+kaya(?:k)?\s+tadi|ulangi|ulang)\b",
    re.IGNORECASE,
)

# Quoted payload: the literal words to deliver.
_QUOTED_PAYLOAD = re.compile(
    r"['\"\u201c\u201d\u2018\u2019]([^'\"\u201c\u201d\u2018\u2019]{2,200})"
    r"['\"\u201c\u201d\u2018\u2019]"
)

# Unquoted "bilang <payload>" form, used only when reading EARLIER turns.
_SAY_PAYLOAD = re.compile(
    r"\b(?:bilang(?:in)?|ucapin|ucapkan|sampaikan|kirim|sebutin|sebutkan|"
    r"katakan)\s+(?:dengan\s+)?(?:bahwa\s+)?(.{2,160})",
    re.IGNORECASE,
)

_TRAILING_FILLER = re.compile(
    r"(?:\s+(?:ya|yah|dong|deh|sih|oke|ok|nanti|lagi)\b[\s.!?]*)+$",
    re.IGNORECASE,
)

# A clock time needs clock context: "jam 7", "pukul 07.30", or a bare
# "07:30". A bare number is a quantity ("beli 3 buku"), never an hour.
_JAM = re.compile(
    r"\b(?:jam|pukul)\s*(\d{1,2})(?:[:.](\d{2}))?\b"
    r"|\b(\d{1,2})[:.](\d{2})\b",
    re.IGNORECASE,
)


def _clock_time(text: str) -> Optional[tuple]:
    """Explicit clock in ``text`` as ``(hour, minute)``.

    Returns None when there is no clock context. Raises ValueError when a
    clock is present but impossible ("jam 25:99"): silently clamping to
    23:59 would schedule a reminder the user never asked for, so callers
    treat it as undated instead.
    """
    match = _JAM.search(text)
    if not match:
        return None
    hour = int(match.group(1) or match.group(3))
    minute = int(match.group(2) or match.group(4) or 0)
    if hour > 23 or minute > 59:
        raise ValueError(f"invalid clock time {hour}:{minute:02d}")
    return hour, minute


def _first_person_is_actor(text: str, verb_pattern: re.Pattern) -> bool:
    """True when a first-person subject is the actor of ``verb_pattern``.

    The helper is intentionally conservative: a first-person object directly
    after a reminder/delivery verb ("ingetin aku bilang ...") is skipped, and
    a request marker or addressee between the subject and verb keeps the turn
    as a request ("aku minta tolong ingetin aku", "aku mau kamu bilang ...").
    """
    for subject in _FIRST_PERSON_SUBJECT.finditer(text):
        before = text[: subject.start()]
        if _OBJECT_VERB_SUFFIX.search(before):
            continue
        tail = text[subject.end() :]
        match = verb_pattern.search(tail)
        if not match:
            continue
        prefix = tail[: match.start()]
        if len(prefix) > 60 or re.search(r"[.!?]", prefix):
            continue
        if _ACTOR_REQUEST_OR_ADDRESSEE.search(prefix):
            continue
        return True
    return False


@dataclass(frozen=True)
class FutureIntention:
    """One detected reminder request or future plan (pure data)."""

    text: str
    due_at: Optional[str]  # UTC ISO-8601 or None (undated plan)
    created_at: str  # UTC ISO-8601
    kind: str = KIND_REMINDER  # KIND_REMINDER | KIND_PLAN
    tz: Optional[str] = None  # user tz name at capture (audit only)
    delivery_text: Optional[str] = None  # resolved payload for referential reminders


# Weekday (full names only — shorts are ambiguous) → Python weekday().
_WEEKDAYS = {
    "senin": 0, "monday": 0,
    "selasa": 1, "tuesday": 1,
    "rabu": 2, "wednesday": 2,
    "kamis": 3, "thursday": 3,
    "jumat": 4, "friday": 4,
    "sabtu": 5, "saturday": 5,
    "minggu": 6, "sunday": 6,
}


def _normalize(text: Any) -> str:
    return " ".join(str(text or "").split()).strip()


def _zone_or_default(tz: Any) -> ZoneInfo:
    """Resolve a tz name/ZoneInfo, defaulting to Asia/Jakarta.

    Invalid/None must never fall back to server-local time. Asia/Jakarta is
    the product default (``_effective_user_timezone``), so a missing tz
    renders/parses exactly as the rest of the prompt does.
    """
    if isinstance(tz, ZoneInfo):
        return tz
    return _resolve_tz(tz) or ZoneInfo(_DEFAULT_TZ)


def _parse_due_at(
    text: str, moment: datetime, tz: ZoneInfo
) -> Optional[str]:
    """Resolve the future anchor into an absolute UTC instant.

    - Relative intervals ('30 menit lagi', 'tiga jam lagi', 'dalam 15 menit')
      add delta directly to moment.
    - Specific day words ('besok', 'lusa', weekdays, etc.) set the date.
      Time of day is set from explicit jam, or time-of-day word (pagi=07:00,
      siang=12:00, sore=16:00, malam=19:00), defaulting to 07:00.
    - Bare jam ('jam 11.51') sets today (tomorrow if passed).
    - Bare 'nanti' without clock or interval returns None (system requests
      clarification instead of guessing).
    """
    try:
        lowered = text.lower()
        # Never astimezone(None) (server-local): unknown tz means the
        # product default, consistent with _effective_user_timezone.
        zone = _zone_or_default(tz)
        local_now = moment.astimezone(zone)

        # 1. Relative delta: highest priority for explicit intervals
        delta = parse_relative_delta(text)
        if delta is not None:
            due_utc = moment + delta
            return due_utc.astimezone(timezone.utc).isoformat(timespec="seconds")

        def _at(day: datetime, hour: int, minute: int = 0) -> str:
            due_local = day.replace(hour=hour, minute=minute, second=0, microsecond=0)
            return due_local.astimezone(timezone.utc).isoformat(timespec="seconds")

        def _jam_or(default_h: int = 7, default_m: int = 0) -> tuple:
            # Raises ValueError on an impossible explicit clock; the outer
            # handler turns that into "undated" rather than a clamped time.
            clock = _clock_time(text)
            if clock is not None:
                return clock
            if "pagi" in lowered:
                return 7, 0
            if "siang" in lowered:
                return 12, 0
            if "sore" in lowered:
                return 16, 0
            if "malam" in lowered or "tonight" in lowered:
                return 19, 0
            return default_h, default_m

        # 2a. "minggu depan" / "next week" means seven days from now, NOT
        # next Sunday + 7 (the weekday loop below reads "minggu" as Sunday).
        # "hari minggu depan" really does mean next week's Sunday, and a
        # named other weekday ("minggu depan hari senin") belongs to the
        # weekday logic, so both fall through.
        if ("minggu depan" in lowered or "next week" in lowered) and not re.search(
            r"\bhari\s+minggu\s+depan\b", lowered
        ):
            other_weekday = any(
                re.search(r"\b" + name + r"\b", lowered)
                for name in _WEEKDAYS
                if name not in ("minggu", "sunday")
            )
            if not other_weekday:
                hour, minute = _jam_or(7)
                return _at(local_now + timedelta(days=7), hour, minute)

        # 2b. "tahun depan" / "next year": same calendar date next year.
        if "tahun depan" in lowered or "next year" in lowered:
            hour, minute = _jam_or(7)
            try:
                day = local_now.replace(year=local_now.year + 1)
            except ValueError:  # Feb 29 -> Feb 28
                day = local_now.replace(year=local_now.year + 1, day=28)
            return _at(day, hour, minute)

        # 2. Weekdays
        for name, weekday in _WEEKDAYS.items():
            if re.search(r"\b" + name + r"\b", lowered):
                days_ahead = (weekday - local_now.weekday()) % 7
                hour, minute = _jam_or(7)
                is_depan = bool(
                    re.search(r"\b" + name + r"\s+depan\b|\bnext\s+" + name + r"\b", lowered)
                )
                if days_ahead == 0:
                    cand_local = local_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
                    if cand_local <= local_now:
                        days_ahead = 7
                if is_depan and days_ahead < 7:
                    days_ahead += 7
                day = local_now + timedelta(days=days_ahead)
                return _at(day, hour, minute)

        # 3. Relative days
        if "kapan-kapan" in lowered or "kapan kapan" in lowered:
            return None
        if "lusa" in lowered or "day after tomorrow" in lowered:
            day = local_now + timedelta(days=2)
            hour, minute = _jam_or(7)
            return _at(day, hour, minute)
        if "besok" in lowered or "tomorrow" in lowered:
            is_bare_besok_prompt = bool(
                re.search(
                    r"^(?:tolong\s+)?(?:besok\s+(?:inget(?:in|kan)|ingatkan)(?:\s+aku)?|(?:inget(?:in|kan)|ingatkan)(?:\s+aku)?\s+besok)[\s.!?]*$",
                    lowered,
                )
            )
            if is_bare_besok_prompt:
                return None
            day = local_now + timedelta(days=1)
            hour, minute = _jam_or(7)
            return _at(day, hour, minute)
        if "bulan depan" in lowered or "next month" in lowered:
            day = local_now + timedelta(days=30)
            hour, minute = _jam_or(7)
            return _at(day, hour, minute)

        # 4. Explicit clock today (jam / pukul / HH:MM)
        if _clock_time(text) is not None:
            hour, minute = _jam_or(7)
            due_local = local_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if due_local <= local_now:
                due_local = due_local + timedelta(days=1)
            return due_local.astimezone(timezone.utc).isoformat(timespec="seconds")

        # 5. Broad time of day today (pagi ini, siang ini, sore ini, malam ini)
        if "sore ini" in lowered:
            if local_now.hour < 16:
                return _at(local_now, 16, 0)
        if "malam ini" in lowered or "tonight" in lowered:
            if local_now.hour < 19:
                return _at(local_now, 19, 0)
        if "siang ini" in lowered:
            if local_now.hour < 12:
                return _at(local_now, 12, 0)
        if "pagi ini" in lowered:
            if local_now.hour < 7:
                return _at(local_now, 7, 0)

        # 6. Bare 'nanti' without clock or interval: do NOT guess 3 hours!
        # Return None so reminder_receipt triggers a clarification question.
        return None
    except Exception:
        return None


def detect_future_intention(
    user_text: Any,
    now: Optional[datetime] = None,
    tz: Optional[str] = None,
) -> Optional[FutureIntention]:
    """Detect ONE explicit reminder request in a single user turn.

    Returns None for ordinary conversation, narration about tomorrow,
    pure recall questions, overlong messages, and anything without BOTH
    a reminder verb and a future anchor. Pure and deterministic.
    """
    text = _normalize(user_text)
    if not text or len(text) > _MAX_INTENTION_CHARS:
        return None
    if _RECALL_QUESTION.match(text):
        return None
    if not _REMINDER_VERB.search(text):
        return None
    if not _FUTURE_ANCHOR.search(text):
        return None
    # "besok aku akan ingatkan kamu" is the user's own plan, not a request
    # for Mili to remind the user.
    if _first_person_is_actor(text, _REMINDER_VERB):
        return None
    moment = _now_aware(now)
    zone = _resolve_tz(tz)
    return FutureIntention(
        text=text,
        due_at=_parse_due_at(text, moment, zone),
        created_at=_utc_iso(moment),
        kind=KIND_REMINDER,
        tz=str(tz or "") or None,
    )


def detect_future_plan(
    user_text: Any,
    now: Optional[datetime] = None,
    tz: Optional[str] = None,
) -> Optional[FutureIntention]:
    """Detect ONE natural future plan in a single user turn (category B).

    Requires first-person subject + a strong future marker, or a weak
    "mau" clause with concrete plan substance. Rejects hypotheticals (C),
    questions (D), habitual/general statements (E), stage-direction roleplay
    frames (F), requests for help, and vague immediate desires. Undated plans
    return ``due_at=None``: stored and recallable, never proactively due.
    Pure and deterministic.
    """
    text = _normalize(user_text)
    if not text or len(text) < _MIN_PLAN_CHARS or len(text) > _MAX_INTENTION_CHARS:
        return None
    if text.rstrip().endswith(("?", "？")):
        return None
    if _RECALL_QUESTION.match(text):
        return None
    if _HYPOTHETICAL.search(text):
        return None
    if _HABITUAL.search(text):
        return None
    if _ROLEPLAY_FRAME.search(text):
        return None
    if _CASUAL_BANTER_REJECT.search(text):
        return None
    if not _PLAN_SUBJECT.search(text):
        return None
    if _PLAN_REQUEST.search(text):
        return None

    has_strong_marker = bool(_PLAN_STRONG_MARKER.search(text))
    has_mau = bool(_PLAN_MAU.search(text))
    if not has_strong_marker and not has_mau:
        return None
    if has_mau:
        # "mau" is not enough by itself: reject requests and vague desires.
        if _PLAN_MAU_REJECT.search(text):
            return None
        # Without a time/strong intent, require a concrete plan action.
        if not has_strong_marker and not _PLAN_MAU_ACTION.search(text):
            return None

    moment = _now_aware(now)
    zone = _resolve_tz(tz)
    return FutureIntention(
        text=text,
        due_at=_parse_due_at(text, moment, zone),
        created_at=_utc_iso(moment),
        kind=KIND_PLAN,
        tz=str(tz or "") or None,
    )


def detect_any_future_intention(
    user_text: Any,
    now: Optional[datetime] = None,
    tz: Optional[str] = None,
) -> Optional[FutureIntention]:
    """Reminder first (category A), then natural plan (category B)."""
    found = detect_future_intention(user_text, now=now, tz=tz)
    if found is not None:
        return found
    return detect_future_plan(user_text, now=now, tz=tz)


@dataclass(frozen=True)
class ReminderDetection:
    """Outcome of reading one turn for a reminder request.

    ``status`` is one of ``captured`` (payload known), ``clarify`` (the turn
    clearly asks for a reminder but the referenced payload cannot be resolved
    from context) or ``none`` (ordinary conversation).
    """

    status: str
    intention: Optional[FutureIntention] = None
    reason: str = ""


def _distinct(values: List[str]) -> List[str]:
    """Case-insensitive dedup that keeps the original spelling/order."""
    seen = set()
    unique = []
    for value in values:
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(value)
    return unique


def _quoted_all(text: Any) -> List[str]:
    values = []
    for match in _QUOTED_PAYLOAD.finditer(str(text or "")):
        value = _normalize(match.group(1)).strip(" .,!?:;")
        if len(value) >= 2:
            values.append(value)
    return _distinct(values)


def _say_payloads(text: Any) -> List[str]:
    """Extract unquoted "bilang X" payload candidates from a PRIOR turn."""
    values = []
    for match in _SAY_PAYLOAD.finditer(str(text or "")):
        value = _normalize(match.group(1))
        value = _TRAILING_FILLER.sub("", value).strip(" .,!?:;'\"")
        if len(value) < 2 or _CONTEXT_REFERENCE.search(value):
            continue
        values.append(value)
    return _distinct(values)


def resolve_referenced_payload(
    text: Any,
    recent_messages: Optional[Any] = None,
) -> Optional[str]:
    """Resolve WHAT to say for a referential reminder, or None if ambiguous.

    Order: a quoted payload in this turn, then the nearest earlier turn that
    quotes anything, then an unquoted "bilang X" from an earlier turn.

    Resolution is conservative by design. When the anchoring turn names more
    than one distinct payload ("bilang 'A' atau 'B'"), the referent cannot be
    known, so the result is None and the caller must ask instead of picking
    one. The payload is never invented. Pure and deterministic.
    """
    direct = [
        value
        for value in _quoted_all(text)
        if not _CONTEXT_REFERENCE.search(value)
    ]
    if len(direct) > 1:
        return None
    if direct:
        return direct[0]
    messages = list(recent_messages or [])[-8:]
    for message in reversed(messages):
        content = message.get("content") if isinstance(message, dict) else message
        found = [
            value
            for value in _quoted_all(content)
            if not _CONTEXT_REFERENCE.search(value)
        ]
        if not found:
            continue
        # Stop at the nearest turn that quotes anything: "kaya tadi" points at
        # that turn, and two different quotes inside it are not resolvable.
        return found[0] if len(found) == 1 else None
    for message in reversed(messages):
        content = message.get("content") if isinstance(message, dict) else message
        found = _say_payloads(content)
        if not found:
            continue
        return found[0] if len(found) == 1 else None
    return None


def detect_contextual_reminder(
    user_text: Any,
    recent_messages: Optional[Any] = None,
    now: Optional[datetime] = None,
    tz: Optional[str] = None,
) -> ReminderDetection:
    """Detect a reminder phrased by reference instead of by verb.

    Narrow by construction: it requires a future anchor AND a delivery verb
    AND a context reference ("kaya tadi", "seperti tadi", "ulangi", ...).
    That keeps ordinary mentions ("nanti jam 7 aku bilang ke ibu") out while
    accepting the real case "nanti jam 11.54 bilang kaya tadi lagi ya".

    When the referenced payload cannot be resolved the result is ``clarify``
    and NOTHING is stored: the caller must ask a clarifying question instead
    of silently inventing what to say.
    """
    text = _normalize(user_text)
    if not text or len(text) > _MAX_INTENTION_CHARS:
        return ReminderDetection("none")
    if text.rstrip().endswith(("?", "\uff1f")):
        return ReminderDetection("none")
    if _RECALL_QUESTION.match(text) or _HYPOTHETICAL.search(text):
        return ReminderDetection("none")
    if not _FUTURE_ANCHOR.search(text):
        return ReminderDetection("none")
    if not _DELIVERY_VERB.search(text) or not _CONTEXT_REFERENCE.search(text):
        return ReminderDetection("none")
    # "nanti aku bilang kaya tadi" is the user speaking, not a request for
    # Mili to deliver the referenced text.
    if _first_person_is_actor(text, _REMINDER_VERB) or _first_person_is_actor(
        text, _DELIVERY_VERB
    ):
        return ReminderDetection("none")
    moment = _now_aware(now)
    zone = _resolve_tz(tz)
    payload = resolve_referenced_payload(text, recent_messages)
    if not payload:
        return ReminderDetection("clarify", reason="unresolved_reference")
    due_at = _parse_due_at(text, moment, zone)
    if due_at is None:
        return ReminderDetection("clarify", reason="unspecified_time")
    return ReminderDetection(
        "captured",
        intention=FutureIntention(
            text=text,
            due_at=due_at,
            created_at=_utc_iso(moment),
            kind=KIND_REMINDER,
            tz=str(tz or "") or None,
            delivery_text=payload,
        ),
    )


def detect_reminder_request(
    user_text: Any,
    recent_messages: Optional[Any] = None,
    now: Optional[datetime] = None,
    tz: Optional[str] = None,
) -> ReminderDetection:
    """Read one turn for a reminder: explicit grammar first, then reference.

    ``delivery_text`` is only set from content the user actually supplied.
    One distinct quoted payload is concrete; two or more distinct quotes are
    ambiguous ("bilang 'A' atau 'B'") and must clarify instead of silently
    taking the first. Repeated identical quotes count as one payload.
    """
    explicit = detect_future_intention(user_text, now=now, tz=tz)
    if explicit is not None:
        if explicit.due_at is None:
            lowered = str(user_text or "").lower()
            if re.search(r"\b(?:nanti|besok)\b", lowered):
                # Ambiguous/unspecified time ("nanti ingetin aku", "besok ingetin aku"): request clarification,
                # never store an active reminder with a missing or guessed due_at.
                return ReminderDetection("clarify", reason="unspecified_time")
        quoted = _quoted_all(user_text)
        concrete = [
            value
            for value in quoted
            if not _CONTEXT_REFERENCE.search(value)
        ]
        if len(concrete) > 1:
            return ReminderDetection("clarify", reason="ambiguous_payload")
        payload = concrete[0] if concrete else None
        if quoted and not concrete:
            # A quoted reference is not a concrete payload; resolving it
            # would require guessing what the user meant.
            return ReminderDetection("clarify", reason="unresolved_reference")
        if not payload and _CONTEXT_REFERENCE.search(explicit.text):
            payload = resolve_referenced_payload(explicit.text, recent_messages)
            if not payload:
                return ReminderDetection("clarify", reason="unresolved_reference")
        if payload and payload != explicit.text:
            explicit = FutureIntention(
                text=explicit.text,
                due_at=explicit.due_at,
                created_at=explicit.created_at,
                kind=explicit.kind,
                tz=explicit.tz,
                delivery_text=payload,
            )
        return ReminderDetection("captured", intention=explicit)
    return detect_contextual_reminder(
        user_text, recent_messages, now=now, tz=tz
    )


def normalize_stored_intention(item: Any) -> Optional[Dict[str, Any]]:
    """Tolerant parse of one stored intention; None when unusable."""
    if not isinstance(item, dict):
        return None
    text = _normalize(item.get("text", ""))
    if not text:
        return None
    status = _normalize(item.get("status", "")) or STATUS_PENDING
    if status not in (
        STATUS_PENDING,
        STATUS_DONE,
        STATUS_CANCELLED,
        STATUS_EXPIRED,
    ):
        status = STATUS_PENDING
    due_at = _normalize(item.get("due_at", ""))
    created_at = _normalize(item.get("created_at", ""))
    kind = _normalize(item.get("kind", "")) or KIND_REMINDER
    if kind not in (KIND_REMINDER, KIND_PLAN):
        kind = KIND_REMINDER
    normalized = {
        "id": _normalize(item.get("id", "")) or uuid.uuid4().hex,
        "text": text,
        "due_at": due_at or None,
        "created_at": created_at or None,
        "status": status,
        "source": _normalize(item.get("source", "")) or "conversation",
        "kind": kind,
        "tz": _normalize(item.get("tz", "")) or None,
    }
    # Dispatch claims are transient delivery bookkeeping, not a new state
    # machine: a pending row may be claimed by exactly one proactive attempt
    # until its lease expires. Only persist a complete claim pair so a partial
    # write can never make a row look owned forever.
    claimed_by = _normalize(item.get("claimed_by", ""))
    claim_until = _normalize(item.get("claim_until", ""))
    if claimed_by and claim_until:
        normalized["claimed_by"] = claimed_by
        normalized["claim_until"] = claim_until
    delivery_text = _normalize(item.get("delivery_text", ""))
    if delivery_text:
        normalized["delivery_text"] = delivery_text
    return normalized


def pending_intentions(stored: Any) -> List[Dict[str, Any]]:
    """Pending intentions, temporally relevant first (deterministic).

    Due-soonest absolute ``due_at`` first so the bounded prompt block always
    carries the most time-critical rows; undated rows sort last (they are
    recallable but never urgent); ties break by oldest creation. Ordering is
    by parsed instant, not ISO string: rows stored with different UTC
    offsets ("07:00+07:00" vs "01:00+00:00") do not sort chronologically as
    text.
    """
    out = []
    for item in stored or []:
        parsed = normalize_stored_intention(item)
        if parsed is not None and parsed["status"] == STATUS_PENDING:
            out.append(parsed)

    def _key(row: Dict[str, Any]) -> tuple:
        due = _parse_iso(row.get("due_at"))
        created = _parse_iso(row.get("created_at"))
        return (
            due is None,
            due or datetime.max.replace(tzinfo=timezone.utc),
            created is None,
            created or datetime.max.replace(tzinfo=timezone.utc),
            row["id"],
        )

    out.sort(key=_key)
    return out


def expire_due_plans(
    stored: Any,
    now: Optional[datetime] = None,
    grace: timedelta = _PLAN_EXPIRY_GRACE,
) -> tuple:
    """Transition long-past-due pending PLANS to ``expired``. Pure.

    Returns ``(new_list, changed)``. Reminders are never expired here (the
    scheduler owns their delivery/completion), undated plans never expire,
    and a plan inside the grace window stays pending so a due-plan trigger
    can still consume it. Without this, a dated plan rendered as "upcoming"
    forever.
    """
    moment = _now_aware(now)
    changed = False
    out = []
    for item in stored or []:
        parsed = normalize_stored_intention(item)
        if parsed is None:
            continue
        due = _parse_iso(parsed.get("due_at"))
        if (
            parsed["status"] == STATUS_PENDING
            and parsed.get("kind") == KIND_PLAN
            and due is not None
            and due + grace <= moment
        ):
            updated = dict(parsed)
            updated["status"] = STATUS_EXPIRED
            updated.pop("claimed_by", None)
            updated.pop("claim_until", None)
            out.append(updated)
            changed = True
        else:
            out.append(parsed)
    return (out, changed)


def _parse_iso(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def due_intentions(
    stored: Any,
    now: Optional[datetime] = None,
    moment: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """Pending intentions whose absolute ``due_at`` has passed."""
    ref_time = now if now is not None else moment
    effective_moment = _now_aware(ref_time)
    out = []
    for item in pending_intentions(stored):
        stamp = _parse_iso(item.get("due_at"))
        if stamp is not None and stamp <= effective_moment:
            out.append(item)
    return out


def next_due_at(
    stored: Any,
    now: Optional[datetime] = None,
    exclude_ids: Any = None,
    kind: Optional[str] = None,
) -> Optional[datetime]:
    """Earliest pending ``due_at`` (past or future), or None.

    Used by the scheduler to sleep exactly until the next reminder instead of
    waiting for an unrelated idle interval. Pure read. ``exclude_ids`` skips
    rows currently in their per-row retry window so the scheduler can wake for
    another due row instead of the excluded one.
    """
    excluded = {
        _normalize(value)
        for value in (
            [exclude_ids] if isinstance(exclude_ids, str) else (exclude_ids or [])
        )
    }
    excluded.discard("")
    earliest: Optional[datetime] = None
    for item in pending_intentions(stored):
        if item["id"] in excluded:
            continue
        if kind is not None and item.get("kind") != kind:
            continue
        stamp = _parse_iso(item.get("due_at"))
        if stamp is None:
            continue
        if earliest is None or stamp < earliest:
            earliest = stamp
    return earliest


def _claim_expired(row: Dict[str, Any], moment: datetime) -> bool:
    until = _parse_iso(row.get("claim_until"))
    return until is None or until <= moment


def claim_due_intentions(
    stored: Any,
    *,
    now: Optional[datetime] = None,
    owner: str = "",
    lease_seconds: int = 600,
    max_claims: Optional[int] = None,
    exclude_ids: Any = None,
    kind: Optional[str] = None,
) -> tuple:
    """Claim due pending intentions for one dispatch attempt (pure).

    Returns ``(new_list, claimed_rows)``. A row already claimed by another
    owner with an unexpired lease is left untouched, so two connections can
    never generate the same reminder. Only an expired lease (a crashed or
    interrupted sender) can be taken over. Claiming never changes ``status``:
    the row stays ``pending`` so the reminder text still reaches the prompt,
    and it becomes ``done`` only after a verified delivery.

    ``max_claims`` caps how many rows one dispatch may take. The live
    dispatcher passes ``1`` so a turn carries exactly one reminder and can
    only complete the row it was generated for; ``None`` keeps the legacy
    all-due behavior for pure callers and tests.

    ``exclude_ids`` skips rows that are in their own retry window, allowing
    another due row to be attempted without marking the failed row done or
    dropping its pending status.

    Due reminders are preferred over due future plans when ``max_claims``
    limits the batch, so a plan can never starve the user's own reminder.
    Rows without a parseable ``due_at`` are never claimable.
    """
    moment = _now_aware(now)
    claimant = _normalize(owner)
    if not claimant:
        return (list(stored or []), [])
    excluded = {
        _normalize(value)
        for value in (
            [exclude_ids] if isinstance(exclude_ids, str) else (exclude_ids or [])
        )
    }
    excluded.discard("")
    limit = None if max_claims is None else max(1, int(max_claims))
    lease_until = moment + timedelta(seconds=max(1, int(lease_seconds)))
    parsed_rows = []
    for item in stored or []:
        parsed = normalize_stored_intention(item)
        if parsed is not None:
            parsed_rows.append(parsed)
    eligible = []
    for row in parsed_rows:
        if row["status"] != STATUS_PENDING:
            continue
        stamp = _parse_iso(row.get("due_at"))
        holder = _normalize(row.get("claimed_by", ""))
        blocked = bool(holder) and holder != claimant and not _claim_expired(
            row, moment
        )
        if (
            row["id"] in excluded
            or stamp is None
            or stamp > moment
            or blocked
            or (kind is not None and row.get("kind") != kind)
        ):
            continue
        eligible.append(row)
    # Reminders are user obligations and must never be starved by a due future
    # plan: with ``max_claims=1`` the dispatcher would otherwise claim whichever
    # row happens to sit first in storage. Undated rows are already excluded
    # above (``stamp is None``), so they can never be claimed at all.
    eligible.sort(
        key=lambda row: (
            0 if (row.get("kind") or KIND_REMINDER) == KIND_REMINDER else 1,
            row.get("due_at") or "",
            row.get("created_at") or "",
            row["id"],
        )
    )
    selected = [
        row["id"] for row in (eligible if limit is None else eligible[:limit])
    ]
    out = []
    claimed = []
    for parsed in parsed_rows:
        if parsed["id"] in selected:
            # Consume one selection slot so duplicate ids cannot over-claim.
            selected.remove(parsed["id"])
            claimed_row = dict(parsed)
            claimed_row["claimed_by"] = claimant
            claimed_row["claim_until"] = _utc_iso(lease_until)
            claimed.append(claimed_row)
            out.append(claimed_row)
        else:
            out.append(parsed)
    return (out, claimed)


def renew_intention_claims(
    existing: Any,
    *,
    owner: str,
    intention_ids: Any,
    now: Optional[datetime] = None,
    lease_seconds: int = 600,
) -> tuple:
    """Extend ``owner``'s live claims so another process cannot take over.

    A provider turn can easily outlive the original lease (long stream, slow
    TTS). Without renewal a second server process sharing the same state file
    sees an expired lease, claims the still-in-flight reminder and sends it
    again. Renewal only touches rows that are still ``pending`` and still
    owned by ``owner``; it never completes, releases, or touches another row.

    Pure ``(new_list, renewed_count)``.
    """
    claimant = _normalize(owner)
    targets = {_normalize(value) for value in (intention_ids or [])}
    targets.discard("")
    if not claimant or not targets:
        return (list(existing or []), 0)
    moment = _now_aware(now)
    until = _utc_iso(moment + timedelta(seconds=max(1, int(lease_seconds))))
    out = []
    renewed = 0
    for item in existing or []:
        parsed = normalize_stored_intention(item)
        if parsed is None:
            continue
        if (
            parsed["status"] == STATUS_PENDING
            and parsed["id"] in targets
            and _normalize(parsed.get("claimed_by", "")) == claimant
        ):
            updated = dict(parsed)
            updated["claim_until"] = until
            out.append(updated)
            renewed += 1
        else:
            out.append(parsed)
    return (out, renewed)


def release_intention_claims(
    existing: Any,
    *,
    owner: str,
    intention_ids: Any,
) -> tuple:
    """Drop ``owner``'s claims on the given ids (pure ``(new_list, count)``).

    Used when the turn produced no deliverable response, so the reminder can
    be retried by the next eligible cycle.
    """
    claimant = _normalize(owner)
    targets = {_normalize(value) for value in (intention_ids or [])}
    targets.discard("")
    if not claimant or not targets:
        return (list(existing or []), 0)
    out = []
    released = 0
    for item in existing or []:
        parsed = normalize_stored_intention(item)
        if parsed is None:
            continue
        if (
            parsed["status"] == STATUS_PENDING
            and parsed["id"] in targets
            and _normalize(parsed.get("claimed_by", "")) == claimant
        ):
            updated = dict(parsed)
            updated.pop("claimed_by", None)
            updated.pop("claim_until", None)
            out.append(updated)
            released += 1
        else:
            out.append(parsed)
    return (out, released)


def complete_claimed_intentions(
    existing: Any,
    *,
    owner: str,
    intention_ids: Any,
) -> tuple:
    """Mark ``owner``'s claimed rows done (pure ``(new_list, count)``).

    Completion is id-based and owner-guarded: only rows this attempt still
    holds may transition. A row taken over after an expired lease is never
    completed by the previous owner.
    """
    claimant = _normalize(owner)
    targets = {_normalize(value) for value in (intention_ids or [])}
    targets.discard("")
    if not claimant or not targets:
        return (list(existing or []), 0)
    out = []
    completed = 0
    for item in existing or []:
        parsed = normalize_stored_intention(item)
        if parsed is None:
            continue
        if (
            parsed["status"] == STATUS_PENDING
            and parsed["id"] in targets
            and _normalize(parsed.get("claimed_by", "")) == claimant
        ):
            updated = dict(parsed)
            updated["status"] = STATUS_DONE
            updated.pop("claimed_by", None)
            updated.pop("claim_until", None)
            out.append(updated)
            completed += 1
        else:
            out.append(parsed)
    return (out, completed)


def complete_delivered_intentions(
    existing: Any,
    delivered_ids: Any,
) -> tuple:
    """Mark rows that already have a durable delivery receipt done (pure).

    Used by the claim path when the completion write failed or the process
    crashed after the message was delivered: the receipt proves the delivery,
    so the still-pending row is reconciled to ``done`` instead of being
    claimed and sent a second time. Only pending rows are touched. Returns
    ``(new_list, completed_count)``. Pure: never mutates the input.
    """
    delivered = {
        _normalize(value)
        for value in (
            [delivered_ids] if isinstance(delivered_ids, str) else (delivered_ids or [])
        )
    }
    delivered.discard("")
    if not delivered:
        return (list(existing or []), 0)
    out = []
    completed = 0
    for item in existing or []:
        parsed = normalize_stored_intention(item)
        if parsed is None:
            continue
        if parsed["status"] == STATUS_PENDING and parsed["id"] in delivered:
            updated = dict(parsed)
            updated["status"] = STATUS_DONE
            updated.pop("claimed_by", None)
            updated.pop("claim_until", None)
            out.append(updated)
            completed += 1
        else:
            out.append(parsed)
    return (out, completed)


def add_future_intention(
    existing: Any,
    detected: FutureIntention,
    *,
    intention_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Append one intention with dedup (same normalized text stays one row).

    Pure: returns a new list, never mutates the input. Caps pending rows.
    """
    rows = []
    for item in existing or []:
        parsed = normalize_stored_intention(item)
        if parsed is not None:
            rows.append(parsed)
    # Lifecycle sweep on the capture path (the caller persists this list):
    # plans long past due leave pending instead of rendering upcoming
    # forever. The new row's creation time is the sweep clock.
    rows, _expired = expire_due_plans(
        rows, now=_parse_iso(getattr(detected, "created_at", None))
    )
    normalized = _normalize(detected.text).lower()
    for row in rows:
        if row["status"] == STATUS_PENDING and row["text"].lower() == normalized:
            return rows
    rows.append(
        {
            "id": intention_id or uuid.uuid4().hex,
            "text": detected.text,
            "due_at": detected.due_at,
            "created_at": detected.created_at,
            "status": STATUS_PENDING,
            "source": "conversation",
            "kind": getattr(detected, "kind", KIND_REMINDER) or KIND_REMINDER,
            "tz": getattr(detected, "tz", None),
        }
    )
    delivery_text = _normalize(getattr(detected, "delivery_text", "") or "")
    if delivery_text:
        rows[-1]["delivery_text"] = delivery_text
    pending = [row for row in rows if row["status"] == STATUS_PENDING]
    if len(pending) > _MAX_PENDING:
        # Overflow evicts the least recall-critical rows first: undated rows
        # (no absolute WHEN, never proactively due) go before dated ones, so
        # a dated intention ("besok jam 07.00 ...") survives an accumulation
        # of undated immediate-desire rows. Oldest first within each group
        # (rows are appended chronologically); done/cancelled rows are never
        # evicted here. Deterministic and pure.
        drop = len(pending) - _MAX_PENDING
        pending_ids = [row["id"] for row in rows if row["status"] == STATUS_PENDING]
        undated_ids = [
            row["id"]
            for row in rows
            if row["status"] == STATUS_PENDING and not row.get("due_at")
        ]
        dated_ids = [
            row["id"]
            for row in rows
            if row["status"] == STATUS_PENDING and row.get("due_at")
        ]
        evict = set(undated_ids[:drop])
        remaining = drop - len(evict)
        if remaining > 0:
            evict.update(dated_ids[:remaining])
        # Sanity fallback: if id bookkeeping ever disagrees (duplicate ids),
        # evict the oldest pending rows in storage order as before.
        if len(evict) < drop:
            for row_id in pending_ids:
                if len(evict) >= drop:
                    break
                evict.add(row_id)
        rows = [row for row in rows if row["id"] not in evict]
    return rows


def complete_future_intention(
    existing: Any, intention_id: str
) -> tuple:
    """Mark one intention done. Pure ``(new_list, changed)``."""
    target = _normalize(intention_id)
    if not target:
        return (list(existing or []), False)
    changed = False
    out = []
    for item in existing or []:
        parsed = normalize_stored_intention(item)
        if parsed is None:
            continue
        if parsed["id"] == target and parsed["status"] == STATUS_PENDING:
            updated = dict(parsed)
            updated["status"] = STATUS_DONE
            updated.pop("claimed_by", None)
            updated.pop("claim_until", None)
            out.append(updated)
            changed = True
        else:
            out.append(parsed)
    return (out, changed)


def cancel_future_intention(
    existing: Any, intention_id: str
) -> tuple:
    """Mark one intention cancelled. Pure ``(new_list, changed)``."""
    target = _normalize(intention_id)
    if not target:
        return (list(existing or []), False)
    changed = False
    out = []
    for item in existing or []:
        parsed = normalize_stored_intention(item)
        if parsed is None:
            continue
        if parsed["id"] == target and parsed["status"] == STATUS_PENDING:
            updated = dict(parsed)
            updated["status"] = STATUS_CANCELLED
            updated.pop("claimed_by", None)
            updated.pop("claim_until", None)
            out.append(updated)
            changed = True
        else:
            out.append(parsed)
    return (out, changed)


def build_future_intention_context(
    stored: Any,
    *,
    tz: Optional[str] = None,
    max_tokens: int = 240,
    exclude_texts: Optional[Sequence[str]] = None,
) -> str:
    """Render pending intentions as a bounded prompt block (pure, no I/O).

    Absolute due times in the USER timezone; empty string when nothing is
    pending so the persona prompt stays untouched. No relative label is ever
    persisted — the rendered "in Xh" style suffix is derived per turn only
    when a due time exists, and the absolute instant is always shown.

    Each row also carries a ``stated <Mon DD>`` tag derived per turn from
    the persisted ``created_at`` (user timezone), so recall questions of the
    form "kemarin aku bilang ... apa?" ground to the right row. Rows without
    a parseable ``created_at`` render exactly as before (tag omitted).

    ``exclude_texts`` drops rows already carried by another prompt lane. The
    scheduler's delivery turn passes the texts it is about to send, so the
    same reminder is never both "deliver this now" and "backend handles it"
    in one prompt.
    """
    pending = pending_intentions(stored)
    if not pending:
        return ""
    excluded = {
        _normalize(value).lower()
        for value in (exclude_texts or [])
        if _normalize(value)
    }
    if excluded:
        pending = [
            item
            for item in pending
            if _normalize(item.get("text", "")).lower() not in excluded
            and _normalize(item.get("delivery_text", "")).lower() not in excluded
        ]
        if not pending:
            return ""
    try:
        from .agent.context_window import estimate_tokens

        # Invalid/None tz renders in the product default zone, never
        # server-local (astimezone(None)).
        zone = _zone_or_default(tz)
        lines: List[str] = []
        used = 0
        for item in pending[:8]:
            kind = item.get("kind") or KIND_REMINDER
            due_stamp = _parse_iso(item.get("due_at"))
            past_due_plan = (
                kind == KIND_PLAN
                and due_stamp is not None
                and due_stamp <= datetime.now(timezone.utc)
            )
            tag = (
                "remind"
                if kind == KIND_REMINDER
                else ("past-due" if past_due_plan else "upcoming")
            )
            stated = ""
            created_raw = item.get("created_at")
            if created_raw:
                created_stamp = _parse_iso(created_raw)
                if created_stamp is not None:
                    stated = ", stated " + created_stamp.astimezone(zone).strftime(
                        "%b %d"
                    )
            due_raw = item.get("due_at")
            if due_raw:
                stamp = _parse_iso(due_raw)
                if stamp is not None:
                    local = stamp.astimezone(zone)
                    line = (
                        "- ["
                        + tag
                        + " due "
                        + local.strftime("%b %d %H:%M %Z")
                        + stated
                        + "] "
                        + item["text"]
                    )
                else:
                    line = "- [" + tag + ", no due time" + stated + "] " + item["text"]
            else:
                line = (
                    "- "
                    + "["
                    + tag
                    + ", no due time"
                    + stated
                    + "]"
                    + " "
                    + item["text"]
                )
            now_utc = datetime.now(timezone.utc)
            due_marker = (
                due_raw
                and _parse_iso(due_raw) is not None
                and _parse_iso(due_raw) <= now_utc
            )
            is_reminder = (item.get("kind") or KIND_REMINDER) == KIND_REMINDER
            if due_marker and is_reminder:
                line += (
                    " (backend scheduler owns delivery of this due reminder; "
                    "do not treat it as already delivered or claim it was "
                    "sent here)."
                )
            elif is_reminder:
                line += " (stored reminder, not yet due)."
            elif past_due_plan:
                line += (
                    " (user plan whose time has passed; not upcoming, "
                    "for context only)."
                )
            else:
                line += " (upcoming user plan, for context only)."
            payload = _normalize(item.get("delivery_text", ""))
            if due_marker and is_reminder:
                # hide the delivery_text payload from chat context entirely
                pass
            elif payload and payload.lower() not in item["text"].lower():
                if is_reminder:
                    line += ' -> stored delivery payload for when it is due: "' + payload + '"'
                else:
                    line += ' -> associated plan detail: "' + payload + '"'
            cost = estimate_tokens(line) + 4
            if used + cost > max_tokens:
                break
            lines.append(line)
            used += cost
        if not lines:
            return ""
        header = (
            "Standing user reminders and upcoming user plans (informational "
            "context only; the backend scheduler owns actual reminder "
            "delivery):"
        )
        return f"{header}\n" + "\n".join(lines)
    except Exception as error:
        logger.warning(
            "Future intention context skipped: type={}",
            type(error).__name__,
        )
        return ""


__all__ = [
    "STATUS_CANCELLED",
    "STATUS_DONE",
    "STATUS_EXPIRED",
    "STATUS_PENDING",
    "KIND_PLAN",
    "KIND_REMINDER",
    "FutureIntention",
    "ReminderDetection",
    "add_future_intention",
    "build_future_intention_context",
    "cancel_future_intention",
    "complete_delivered_intentions",
    "complete_future_intention",
    "detect_any_future_intention",
    "detect_contextual_reminder",
    "detect_future_intention",
    "detect_future_plan",
    "detect_reminder_request",
    "due_intentions",
    "expire_due_plans",
    "next_due_at",
    "normalize_stored_intention",
    "pending_intentions",
    "resolve_referenced_payload",
]
