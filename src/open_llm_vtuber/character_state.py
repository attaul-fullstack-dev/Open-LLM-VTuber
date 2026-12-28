"""Character-level persistent state shared across all conversations of one conf.

Relationship and long-term memory belong to the character (``conf_uid``), not to
a single chat history. Conversation transcripts, rolling summaries and recent
context stay per history; this module only owns cross-chat character state.

Storage is deliberately simple: one JSON file per character under
``character_state/<conf_uid>.json`` with atomic replace writes. No database, no
vector index, no embeddings, no autonomous memory agent.
"""

from __future__ import annotations

import functools
import json
import os
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from loguru import logger

from .agent.context_window import estimate_tokens
from .agent.relationship_context import (
    RelationshipStatus,
    normalize_relationship_status,
)
from .chat_history_manager import _sanitize_path_component
from .interaction_preferences import (
    PREFERENCE_STATUS_ACTIVE,
    PREFERENCE_STATUS_SUPERSEDED,
    apply_preference,
    detect_interaction_preference,
    normalize_stored_preference,
)
from .world_state import memory_age_label

# Conservative target for the character-memory block injected into the prompt.
# Kept inside the 500-1000 estimated token range from the v2 spec.
CHARACTER_MEMORY_MAX_TOKENS = 600

_RELATIONSHIP_RANK: Dict[str, int] = {
    "stranger": 0,
    "familiar": 1,
    "close": 2,
    "dating": 3,
    # Terminal tier above dating. Old state files never contain it, so every
    # previously stored status keeps its exact rank and migration behaviour.
    "married": 4,
}

try:  # POSIX advisory locks; Windows falls back to in-process only.
    import fcntl
except ImportError:  # pragma: no cover - Windows-only fallback
    fcntl = None  # type: ignore[assignment]


def _open_state_lock_file(path: str):
    """Open the cross-process lock file; None when unavailable (fail-soft).

    A missing OS lock degrades to the in-process lock only. That is the
    pre-existing behaviour, so availability never regresses; the residual
    risk is documented in ``reminder_delivery`` and the test report.
    """
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    except OSError as error:
        logger.warning(
            "Cross-process state lock unavailable: type={}",
            type(error).__name__,
        )
        return None
    if fcntl is None:
        return descriptor
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
    except OSError as error:  # pragma: no cover - unusual OS failure
        logger.warning(
            "Cross-process state lock not acquired: type={}",
            type(error).__name__,
        )
    return descriptor


class _CrossProcessStateLock:
    """Re-entrant state lock: in-process RLock + advisory OS file lock.

    ``character_state`` is a JSON store shared by every server process that
    points at the same data directory. The in-process RLock only serialises
    threads; ``flock`` on a dedicated ``<state>.lock`` file serialises whole
    read-modify-write transactions across processes sharing that directory.
    The lock file is separate from the state file because every save replaces
    the state file atomically (a lock on the old inode would protect nothing).

    Re-entrant by depth: nested ``with`` blocks (capture -> save) take the OS
    lock once and release it when the outermost block exits. ``flock`` is
    released by the kernel when the process dies, so a crash cannot wedge the
    store permanently. A process that hangs while holding it does block other
    writers; state transactions are local and short-lived by design.
    """

    def __init__(self, filepath: str):
        self._filepath = filepath
        self._lock_path = f"{filepath}.lock"
        self._thread_lock = threading.RLock()
        self._depth = 0
        self._fd = None

    def __enter__(self):
        self._thread_lock.acquire()
        try:
            if self._depth == 0:
                self._fd = _open_state_lock_file(self._lock_path)
            self._depth += 1
            return self
        except BaseException:
            self._thread_lock.release()
            raise

    def __exit__(self, exc_type, exc, traceback):
        try:
            self._depth -= 1
            if self._depth == 0 and self._fd is not None:
                descriptor = self._fd
                self._fd = None
                try:
                    if fcntl is not None:
                        try:
                            fcntl.flock(descriptor, fcntl.LOCK_UN)
                        except OSError:  # pragma: no cover
                            pass
                finally:
                    try:
                        os.close(descriptor)
                    except OSError:  # pragma: no cover
                        pass
        finally:
            self._thread_lock.release()
        return False


_state_locks: Dict[str, _CrossProcessStateLock] = {}
_state_locks_guard = threading.Lock()


def _get_state_lock(filepath: str) -> _CrossProcessStateLock:
    key = os.path.abspath(filepath)
    with _state_locks_guard:
        return _state_locks.setdefault(key, _CrossProcessStateLock(key))


def character_state_lock(conf_uid: str) -> _CrossProcessStateLock:
    """Cross-process transaction scope for writers outside this module.

    Enter this before loading state and hold it until the save. Callers that
    mutate a snapshot loaded earlier must re-read inside the scope, otherwise
    they can still overwrite a claim written by another process.
    """
    return _get_state_lock(get_character_state_path(conf_uid))


def _state_transaction(func):
    """Serialise a whole character-state read-modify-write transaction.

    The lock is the cross-process lock above, so two server processes sharing
    the same data directory cannot load the same snapshot, modify it, and
    overwrite each other -- which is how a claim could otherwise be erased
    between claim and delivery. Re-entrant: decorated functions may call each
    other and ``save_character_state`` without deadlocking.
    """

    @functools.wraps(func)
    def wrapper(conf_uid, *args, **kwargs):
        with _get_state_lock(get_character_state_path(conf_uid)):
            return func(conf_uid, *args, **kwargs)

    return wrapper


def _fsync_parent_dir(filepath: str) -> None:
    """Best-effort fsync of the parent directory after an atomic replace.

    Without this the rename itself may not survive a power loss even though
    the file contents were fsynced. Directory fsync is unavailable on some
    platforms/filesystems, so failures here never fail the save.
    """
    directory = os.path.dirname(os.path.abspath(filepath))
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _write_state_atomic(filepath: str, data: Dict[str, Any]) -> None:
    temporary_path = f"{filepath}.{uuid.uuid4().hex}.tmp"
    try:
        with open(temporary_path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, filepath)
        _fsync_parent_dir(filepath)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


_STATE_LIST_FIELDS = (
    "memories",
    "goals",
    "interaction_preferences",
    "future_intentions",
)


def _existing_state_file_is_corrupt(filepath: str) -> bool:
    """True when a state file exists but cannot be trusted as state.

    ``load_character_state`` is fail-soft for reads (corrupt -> empty), which
    is safe for rendering but catastrophic for a read-modify-write: the
    empty snapshot would be saved back over the only copy of the data.
    Writers therefore check this first and fail closed, preserving the
    corrupt bytes for manual recovery instead of wiping them.
    """
    if not os.path.exists(filepath):
        return False
    try:
        with open(filepath, "r", encoding="utf-8") as file:
            data = json.load(file)
    except Exception:
        return True
    if not isinstance(data, dict):
        return True
    return any(
        field in data and not isinstance(data[field], list)
        for field in _STATE_LIST_FIELDS
    )


@dataclass
class CharacterState:
    relationship_status: RelationshipStatus = "stranger"
    relationship_updated_at: Optional[str] = None
    relationship_reason: str = "default"
    relationship_migrated: bool = False
    memories: List[Dict[str, Any]] = field(default_factory=list)
    goals: List[Dict[str, Any]] = field(default_factory=list)
    # Durable, user-stated constraints on HOW Mili interacts (tone,
    # formality, humor, address, directness). Separate from persona YAML
    # (identity) and from memories (facts): these change the way Mili talks
    # to this user across sessions. See interaction_preferences.py.
    interaction_preferences: List[Dict[str, Any]] = field(default_factory=list)
    # Last known user timezone (IANA name, e.g. "Asia/Jakarta"). Session
    # scope by design: refreshed whenever the frontend sends a valid value,
    # used as fallback when a turn carries no timezone (restart/proactive).
    user_timezone: Optional[str] = None
    # Explicit reminder requests with absolute UTC due times. Same file, same
    # atomic store as memories/goals/preferences — not a new memory system.
    # Old state files without this key load as empty (restart/old-state safe).
    future_intentions: List[Dict[str, Any]] = field(default_factory=list)
    # Durable user preference for voice output (TTS synthesis).
    # When False, backend skips ElevenLabs/audio synthesis completely (0 credits).
    # None means no explicit preference stored yet (default fallback True).
    voice_output_enabled: Optional[bool] = None


GoalStatus = Literal["seed", "active", "done"]
GoalSource = Literal["seed"]

_VALID_GOAL_STATUSES = frozenset({"seed", "active", "done"})


@dataclass(frozen=True)
class Goal:
    """Finite, completable self-model goal (foundation data only).

    Ongoing aspirations stay as static tendencies in self_model.py; a Goal
    always has a verifiable completion criterion (documented per seed in
    ``default_seed_goals``). Transitions are explicit only; there is no
    auto-complete, no reactivation, no planner.

    ``last_evidence_id`` / ``last_evidence_at`` are the dedup anchor for the
    Autonomous Decision Layer: they record which deterministic piece of
    evidence already produced a decision for this goal, so the same evidence
    can never trigger the same goal twice. Both are optional and purely
    observational -- old state files without them load unchanged.
    """

    id: str
    text: str
    status: GoalStatus = "seed"
    created_at: Optional[str] = None
    activated_at: Optional[str] = None
    completed_at: Optional[str] = None
    source: GoalSource = "seed"
    last_evidence_id: Optional[str] = None
    last_evidence_at: Optional[str] = None


def goal_to_dict(goal: Goal) -> Dict[str, Any]:
    data = {
        "id": goal.id,
        "text": goal.text,
        "status": goal.status,
        "created_at": goal.created_at,
        "activated_at": goal.activated_at,
        "completed_at": goal.completed_at,
        "source": goal.source,
    }
    # The evidence anchor is written only once it exists, so a goal that has
    # never produced a decision serialises exactly as it did before the anchor
    # existed and an old state file stays byte-identical after a load/save
    # cycle. Round-trip still holds once an anchor is present.
    if goal.last_evidence_id:
        data["last_evidence_id"] = goal.last_evidence_id
    if goal.last_evidence_at:
        data["last_evidence_at"] = goal.last_evidence_at
    return data


def goal_from_dict(item: Any) -> Optional[Goal]:
    """Tolerant parse; None for entries without id/text (fail-soft)."""
    if not isinstance(item, dict):
        return None
    goal_id = str(item.get("id", "") or "").strip()
    text = str(item.get("text", "") or "").strip()
    if not goal_id or not text:
        return None
    status = str(item.get("status", "seed") or "seed")
    if status not in _VALID_GOAL_STATUSES:
        status = "seed"
    source = str(item.get("source", "seed") or "seed")
    if source != "seed":
        source = "seed"
    return Goal(
        id=goal_id,
        text=text,
        status=status,  # type: ignore[arg-type]
        created_at=item.get("created_at"),
        activated_at=item.get("activated_at"),
        completed_at=item.get("completed_at"),
        source=source,  # type: ignore[arg-type]
        last_evidence_id=item.get("last_evidence_id"),
        last_evidence_at=item.get("last_evidence_at"),
    )


def default_seed_goals(now: Optional[datetime] = None) -> List[Dict[str, Any]]:
    """The 3 approved finite seed goals with creation stamp (pure).

    Completion criteria (verified explicitly, never auto-completed):
    - morning-reading-week: 7 consecutive user-local days with a reading entry.
    - try-three-dishes: 3 distinct eating-related evidence items.
    - finish-one-book: explicit user statement that the book is finished.
    """
    moment = now if now is not None else datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    stamp = moment.astimezone(timezone.utc).isoformat(timespec="seconds")
    seeds = [
        ("morning-reading-week", "membaca pagi 7 hari berturut-turut"),
        ("try-three-dishes", "mencoba 3 makanan berbeda"),
        ("finish-one-book", "menyelesaikan satu buku"),
    ]
    return [
        {
            "id": goal_id,
            "text": text,
            "status": "seed",
            "created_at": stamp,
            "activated_at": None,
            "completed_at": None,
            "source": "seed",
        }
        for goal_id, text in seeds
    ]


def _with_goal_status(
    goals: List[Dict[str, Any]],
    goal_id: str,
    from_status: str,
    to_status: GoalStatus,
    stamp_field: str,
    now: Optional[datetime],
) -> tuple:
    """Shared explicit-transition helper; (new_list, ok). Never mutates input."""
    moment = now if now is not None else datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    stamp = moment.isoformat(timespec="seconds")
    changed = False
    out: List[Dict[str, Any]] = []
    for item in goals or []:
        if (
            isinstance(item, dict)
            and str(item.get("id", "")) == goal_id
            and str(item.get("status", "seed")) == from_status
            and not changed
        ):
            updated = dict(item)
            updated["status"] = to_status
            updated[stamp_field] = stamp
            out.append(updated)
            changed = True
        else:
            out.append(item)
    return out, changed


def activate_goal(
    goals: List[Dict[str, Any]], goal_id: str, now: Optional[datetime] = None
) -> tuple:
    """seed -> active with activation stamp (pure). Unknown/non-seed: no-op."""
    return _with_goal_status(goals, goal_id, "seed", "active", "activated_at", now)


def complete_goal(
    goals: List[Dict[str, Any]], goal_id: str, now: Optional[datetime] = None
) -> tuple:
    """active -> done with completion stamp (pure). No auto-complete."""
    return _with_goal_status(goals, goal_id, "active", "done", "completed_at", now)


def ensure_seed_goals(
    goals: Any, now: Optional[datetime] = None
) -> List[Dict[str, Any]]:
    """Return the seeded goal list, seeding only when there is nothing yet.

    Idempotent and backward compatible:

    - an empty/absent/corrupt ``goals`` value is seeded once with the three
      approved finite seeds, so a character always has a goal surface;
    - any non-empty list is returned normalised *as-is*: no re-seeding, no
      status rewrite, no reactivation, no evidence-anchor reset. A character
      that already carries goals keeps exactly those.

    Pure: never mutates ``goals`` and never performs I/O. The caller persists.
    """
    try:
        existing = list(goals or [])
    except Exception:
        existing = []
    normalised: List[Dict[str, Any]] = []
    for item in existing:
        parsed = goal_from_dict(item)
        if parsed is not None:
            normalised.append(goal_to_dict(parsed))
    if normalised:
        return normalised
    return default_seed_goals(now)


def goal_status_counts(goals: Any) -> Dict[str, int]:
    """``{"seed": n, "active": n, "done": n}`` (pure, fail-soft to zeros).

    This is how the decision layer distinguishes "no goal relevant", "a seed
    not yet activated", "actively working on it" and "already finished"
    without ever inferring a transition.
    """
    counts = {"seed": 0, "active": 0, "done": 0}
    try:
        items = list(goals or [])
    except Exception:
        return counts
    for item in items:
        parsed = goal_from_dict(item)
        if parsed is None:
            continue
        counts[parsed.status] = counts.get(parsed.status, 0) + 1
    return counts


def active_goal_ids(goals: Any) -> tuple:
    """Ids of goals in ``active`` status only (pure, fail-soft)."""
    out: List[str] = []
    try:
        items = list(goals or [])
    except Exception:
        return tuple()
    for item in items:
        parsed = goal_from_dict(item)
        if parsed is not None and parsed.status == "active":
            out.append(parsed.id)
    return tuple(out)


def record_goal_evidence(
    goals: List[Dict[str, Any]],
    goal_id: str,
    evidence_id: str,
    now: Optional[datetime] = None,
) -> tuple:
    """Pin the evidence that already produced a decision for ``goal_id``.

    Pure ``(new_list, changed)``. The anchor only moves when the evidence
    identity actually differs, so replaying the same event cannot retrigger
    the same goal. A blank ``evidence_id`` is a no-op rather than a silent
    reset (which would re-open an already-consumed goal).
    """
    marker = str(evidence_id or "").strip()
    if not marker:
        return (list(goals or []), False)
    moment = now if now is not None else datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    stamp = moment.astimezone(timezone.utc).isoformat(timespec="seconds")
    changed = False
    out: List[Dict[str, Any]] = []
    for item in goals or []:
        if (
            isinstance(item, dict)
            and str(item.get("id", "")) == str(goal_id)
            and str(item.get("status", "seed")) == "active"
            and not changed
        ):
            if str(item.get("last_evidence_id", "") or "") != marker:
                updated = dict(item)
                updated["last_evidence_id"] = marker
                updated["last_evidence_at"] = stamp
                out.append(updated)
                changed = True
            else:
                out.append(item)
        else:
            out.append(item)
    return out, changed


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_character_state_path(conf_uid: str) -> str:
    """Return the on-disk path for a character state file (safe component)."""
    if not conf_uid:
        raise ValueError("conf_uid cannot be empty")
    safe_conf_uid = _sanitize_path_component(conf_uid)
    return os.path.join("character_state", f"{safe_conf_uid}.json")


def load_character_state(conf_uid: str) -> CharacterState:
    """Load character state; missing/corrupt files yield a fresh default state."""
    filepath = get_character_state_path(conf_uid)
    if not os.path.exists(filepath):
        return CharacterState()
    try:
        with open(filepath, "r", encoding="utf-8") as file:
            data = json.load(file)
        memories = [
            {
                "text": str(item.get("text", "")).strip(),
                "added_at": str(item.get("added_at", "")),
                "explicit": bool(item.get("explicit", False)),
                "kind": str(item.get("kind", "") or ""),
            }
            for item in data.get("memories", [])
            if isinstance(item, dict) and str(item.get("text", "")).strip()
        ]
        goals: List[Dict[str, Any]] = []
        preferences: List[Dict[str, Any]] = []
        for item in data.get("interaction_preferences", []) or []:
            normalized = normalize_stored_preference(item)
            if normalized is not None:
                preferences.append(normalized)
        raw_goals = data.get("goals", [])
        if isinstance(raw_goals, list):
            for item in raw_goals:
                parsed = goal_from_dict(item)
                if parsed is not None:
                    goals.append(goal_to_dict(parsed))
        intentions: List[Dict[str, Any]] = []
        try:
            from .future_intentions import normalize_stored_intention

            raw_intentions = data.get("future_intentions", [])
            if isinstance(raw_intentions, list):
                for item in raw_intentions:
                    parsed_intention = normalize_stored_intention(item)
                    if parsed_intention is not None:
                        intentions.append(parsed_intention)
        except Exception:
            intentions = []
        raw_voice = data.get("voice_output_enabled")
        voice_output = bool(raw_voice) if raw_voice is not None else None
        return CharacterState(
            relationship_status=normalize_relationship_status(
                data.get("relationship_status", "stranger")
            ),
            relationship_updated_at=data.get("relationship_updated_at"),
            relationship_reason=str(data.get("relationship_reason", "default")),
            relationship_migrated=bool(data.get("relationship_migrated", False)),
            memories=memories,
            goals=goals,
            interaction_preferences=preferences,
            user_timezone=str(data.get("user_timezone") or "") or None,
            future_intentions=intentions,
            voice_output_enabled=voice_output,
        )
    except Exception as error:
        logger.error(
            "Failed to load character state: error_type={}", type(error).__name__
        )
        return CharacterState()


def save_character_state(conf_uid: str, state: CharacterState) -> bool:
    """Atomically persist character state; returns success.

    Fail-closed on a corrupt existing file: the load path degrades corrupt
    state to an empty snapshot, so saving that snapshot would permanently
    overwrite recoverable memories. Refuse and preserve the bytes instead.
    """
    filepath = get_character_state_path(conf_uid)
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        lock = _get_state_lock(filepath)
        with lock:
            if _existing_state_file_is_corrupt(filepath):
                logger.error(
                    "Refusing to overwrite corrupt character state file; "
                    "existing bytes preserved for recovery"
                )
                return False
            data = {
                "relationship_status": state.relationship_status,
                "relationship_updated_at": state.relationship_updated_at,
                "relationship_reason": state.relationship_reason,
                "relationship_migrated": state.relationship_migrated,
                "memories": state.memories,
                "goals": state.goals,
                "interaction_preferences": state.interaction_preferences,
                "user_timezone": state.user_timezone,
                "future_intentions": state.future_intentions,
                "voice_output_enabled": state.voice_output_enabled,
            }
            _write_state_atomic(filepath, data)
        return True
    except Exception as error:
        logger.error(
            "Failed to save character state: error_type={}", type(error).__name__
        )
        return False


@_state_transaction
def migrate_relationship_if_needed(
    conf_uid: str, state: CharacterState
) -> CharacterState:
    """Backward-compatible migration: per-conversation metadata -> character state.

    Only runs once per character. Existing explicit relationship metadata from
    older conversations is the source: the strongest, most recently updated
    non-stranger status wins. ``stranger`` defaults never migrate into a guess,
    and explicit ``dating`` recorded in metadata is preserved as-is.
    """
    if state.relationship_migrated:
        return state
    if state.relationship_status != "stranger":
        # Already established at character level; just remember that migration
        # ran so we never rescan conversations again.
        state.relationship_migrated = True
        save_character_state(conf_uid, state)
        return state

    best: Optional[tuple[int, str, RelationshipStatus, str]] = None
    conf_dir = os.path.join("chat_history", _sanitize_path_component(conf_uid))
    if os.path.isdir(conf_dir):
        for filename in os.listdir(conf_dir):
            if not filename.endswith(".json"):
                continue
            try:
                with open(
                    os.path.join(conf_dir, filename), "r", encoding="utf-8"
                ) as file:
                    data = json.load(file)
                metadata = (
                    data[0]
                    if data
                    and isinstance(data[0], dict)
                    and data[0].get("role") == "metadata"
                    else {}
                )
                status = normalize_relationship_status(
                    metadata.get("relationship_status", "stranger")
                )
                if status == "stranger":
                    continue
                rank = _RELATIONSHIP_RANK[status]
                updated_at = str(metadata.get("relationship_updated_at", "") or "")
                candidate = (
                    rank,
                    updated_at,
                    status,
                    str(metadata.get("relationship_reason", "migrated")),
                )
                if best is None or candidate[:2] > best[:2]:
                    best = candidate
            except Exception:
                continue

    if best is not None:
        state = CharacterState(
            relationship_status=best[2],
            relationship_updated_at=best[1] or _now_iso(),
            relationship_reason=best[3],
            relationship_migrated=True,
            memories=state.memories,
            interaction_preferences=state.interaction_preferences,
        )
        save_character_state(conf_uid, state)
        logger.info(
            "Relationship migration stats: migrated=True, "
            "relationship_status={}, relationship_update_trigger=legacy_migration",
            state.relationship_status,
        )
    else:
        state.relationship_migrated = True
        save_character_state(conf_uid, state)
        logger.info(
            "Relationship migration stats: migrated=False, "
            "relationship_update_trigger=legacy_migration"
        )
    return state


@_state_transaction
def set_character_relationship(
    conf_uid: str,
    status: RelationshipStatus,
    trigger: str,
    *,
    updated_at: Optional[str] = None,
) -> Optional[CharacterState]:
    """Persist a character-level relationship update; None on write failure."""
    state = load_character_state(conf_uid)
    state.relationship_status = normalize_relationship_status(status)
    state.relationship_updated_at = updated_at or _now_iso()
    state.relationship_reason = trigger
    state.relationship_migrated = True
    if not save_character_state(conf_uid, state):
        return None
    return state


@_state_transaction
def set_character_timezone(
    conf_uid: str, tz: Optional[str]
) -> Optional[CharacterState]:
    """Persist the last known user timezone; None on write failure.

    Fail-soft by design: blank/unknown values never wipe a stored one.
    """
    name = str(tz or "").strip()
    if not name:
        return None
    state = load_character_state(conf_uid)
    if state.user_timezone == name:
        return state
    state.user_timezone = name
    if not save_character_state(conf_uid, state):
        return None
    return state


def get_character_voice_output_enabled(
    conf_uid: str, default: bool = True
) -> bool:
    """Return the persisted voice output preference for a character.

    If not explicitly set in the character state, returns `default` (True).
    """
    state = load_character_state(conf_uid)
    if state.voice_output_enabled is not None:
        return bool(state.voice_output_enabled)
    return default


@_state_transaction
def set_character_voice_output_enabled(
    conf_uid: str, enabled: bool
) -> Optional[CharacterState]:
    """Atomically persist the voice output preference for a character.

    Returns updated CharacterState on success, or None on write failure.
    """
    state = load_character_state(conf_uid)
    if state.voice_output_enabled == enabled:
        return state
    state.voice_output_enabled = enabled
    if not save_character_state(conf_uid, state):
        return None
    return state


def _normalize_memory_text(text: str) -> str:
    return " ".join((text or "").lower().split()).strip(" .,!?;:，。！？；：")


# Words that carry no identity in a stored fact. Dropping them lets the same
# sentence survive being written twice in different surface forms.
_MEMORY_STOPWORDS = frozenset(
    {
        "aku",
        "gw",
        "gue",
        "gua",
        "ane",
        "saya",
        "user",
        "yang",
        "dengan",
        "untuk",
        "dari",
        "pada",
        "itu",
        "ini",
        "ya",
        "sih",
        "deh",
        "dong",
        "kok",
        "banget",
        "suka",
        "biasa",
        "selalu",
    }
)


def _memory_significant_tokens(text: str) -> frozenset:
    """Lowercase content words of a stored fact, ignoring voice/filler."""
    raw = _normalize_memory_text(text)
    tokens = [
        token
        for token in "".join(ch if ch.isalnum() else " " for ch in raw).split()
        if token and token not in _MEMORY_STOPWORDS
    ]
    return frozenset(tokens)


def _memory_is_same_fact(existing: str, incoming: str) -> bool:
    """True when two phrasings state the same durable fact.

    Automatic capture drops the first-person subject ("suka kopi susu gula
    aren") while an explicit command keeps it ("aku suka minum kopi susu gula
    aren"), so a plain string comparison stores the same fact twice. A token
    subset in EITHER direction, with at least two shared content words, means
    one phrasing is contained in the other and they must not coexist.

    Deliberately conservative: genuinely different facts ("suka kopi" vs "suka
    teh") share few tokens and stay separate.
    """
    left = _memory_significant_tokens(existing)
    right = _memory_significant_tokens(incoming)
    if not left or not right:
        return False
    shared = left & right
    if len(shared) < 2:
        return False
    return left <= right or right <= left


@_state_transaction
def add_character_memory(
    conf_uid: str,
    text: str,
    *,
    explicit: bool = True,
    kind: str = "",
) -> Optional[CharacterState]:
    """Append one long-term fact (deduplicated); None on write failure.

    Deduplication is semantic as well as literal: a fact already stored in a
    different phrasing ("aku suka minum kopi susu" vs "suka kopi susu") is not
    written a second time.
    """
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return None
    state = load_character_state(conf_uid)
    normalized = _normalize_memory_text(cleaned)
    for item in state.memories:
        stored_text = str(item.get("text", ""))
        if _normalize_memory_text(stored_text) == normalized:
            return state
        if _memory_is_same_fact(stored_text, cleaned):
            return state
    state.memories.append(
        {
            "text": cleaned,
            "added_at": _now_iso(),
            "explicit": bool(explicit),
            "kind": str(kind or ""),
        }
    )
    if not save_character_state(conf_uid, state):
        return None
    return state


@_state_transaction
def record_interaction_preference(
    conf_uid: str,
    user_text: str,
    *,
    now: Optional[datetime] = None,
) -> Optional[Dict[str, Any]]:
    """Detect and persist one durable interaction preference (pure-ish I/O).

    Returns the stored entry, or None when the turn carried no durable
    preference. Conflicting preferences of the same category supersede the
    older active entry rather than coexisting. Fail-soft: never raises.
    """
    detected = detect_interaction_preference(user_text, now=now)
    if detected is None:
        return None
    try:
        state = load_character_state(conf_uid)
        preference_id = uuid.uuid4().hex
        updated = apply_preference(
            state.interaction_preferences,
            detected,
            preference_id=preference_id,
            now=now,
        )
        state.interaction_preferences = updated
        if not save_character_state(conf_uid, state):
            return None
        logger.info(
            "Interaction preference stored: category={} polarity={} frame={}",
            detected.category,
            detected.polarity,
            detected.frame,
        )
        for item in reversed(updated):
            if item.get("id") == preference_id:
                return dict(item)
        return None
    except Exception as error:
        logger.warning(
            "Interaction preference not stored: type={}", type(error).__name__
        )
        return None


@_state_transaction
def remove_character_memory(conf_uid: str, text: str) -> Optional[CharacterState]:
    """Remove stored facts overlapping the given text; None on write failure."""
    state, _removed = remove_character_memory_count(conf_uid, text)
    return state


@_state_transaction
def remove_character_memory_count(
    conf_uid: str, text: str, *, exact: bool = False
) -> tuple[Optional[CharacterState], int]:
    """Remove stored facts overlapping the given text.

    Returns ``(state, removed)``. ``state`` is None only on a write failure;
    ``removed`` is the number of rows actually deleted. A zero ``removed``
    with a non-None state means nothing matched -- which callers must not
    report as a removal. (The boolean-only wrapper above maps that case to
    success for legacy callers, so receipt paths should prefer the count.)

    ``exact=True`` deletes only the FIRST row whose normalized text equals
    the target (identical normalized duplicates are separate rows the user
    picked one of; removing every copy would delete more than was asked).
    The Memory Manager UI sends the exact stored text of the row the user
    picked, so it must use ``exact=True``: the default overlap rule
    (``target in text or text in target``) once deleted BOTH
    ``"nantii"`` and ``"nantii [User has also provided images"`` for a single
    delete of ``"nantii"``. The chat forget-command path keeps the default,
    because a spoken phrase (``"lupain soal gw suka kopi"``) rarely equals
    the stored fact (``"gw suka kopi"``) verbatim.
    """
    target = _normalize_memory_text(text)
    if not target:
        return load_character_state(conf_uid), 0
    state = load_character_state(conf_uid)
    remaining = []
    exact_dropped = False
    for item in state.memories:
        norm = _normalize_memory_text(str(item.get("text", "")))
        if exact:
            drop = bool(norm) and norm == target and not exact_dropped
            exact_dropped = exact_dropped or drop
        else:
            drop = bool(norm) and (target in norm or norm in target)
        if not drop:
            remaining.append(item)
    removed = len(state.memories) - len(remaining)
    if removed == 0:
        return state, 0
    state.memories = remaining
    if not save_character_state(conf_uid, state):
        return None, 0
    return state, removed


@_state_transaction
def reset_character_memory(conf_uid: str) -> Optional[CharacterState]:
    """Clear all long-term memory for a character; None on write failure."""
    if _existing_state_file_is_corrupt(get_character_state_path(conf_uid)):
        # A corrupt file loads as "no memories"; reporting a successful
        # clear would be a phantom success over preserved data.
        return None
    state = load_character_state(conf_uid)
    if not state.memories:
        return state
    state.memories = []
    if not save_character_state(conf_uid, state):
        return None
    return state


@_state_transaction
def reset_character_state(conf_uid: str) -> Optional[CharacterState]:
    """Reset relationship to stranger and clear character-level state.

    Clears memories, interaction preferences and future intentions as well:
    this action is a full character-state reset, so no character-level state
    may survive it hidden.
    """
    state = load_character_state(conf_uid)
    state.relationship_status = "stranger"
    state.relationship_updated_at = _now_iso()
    state.relationship_reason = "manual_reset"
    state.relationship_migrated = True
    state.memories = []
    state.interaction_preferences = []
    state.future_intentions = []
    if not save_character_state(conf_uid, state):
        return None
    return state


def build_character_memory_context(
    state: CharacterState,
    *,
    max_tokens: int = CHARACTER_MEMORY_MAX_TOKENS,
    tz: Optional[str] = None,
    now: Optional[datetime] = None,
) -> str:
    """Return a compact, bounded character-memory block for the system prompt.

    Explicit (manual) memories are prioritized, then the most recent facts.
    Memory is never dumped wholesale; the block stays well under the budget.

    Each bullet carries a render-time age tag (e.g. ``[2 days ago | Sep 29]``)
    computed from the persisted ``added_at`` in the user timezone. Stored
    text and ordering are unchanged; unparseable timestamps render untagged.
    """
    if not state.memories:
        return ""
    ordered = sorted(
        state.memories,
        key=lambda item: (
            not bool(item.get("explicit", False)),
            str(item.get("added_at", "")),
        ),
    )
    lines: List[str] = []
    used_tokens = 0
    for item in ordered:
        text = " ".join(str(item.get("text", "")).split())
        if not text:
            continue
        age = memory_age_label(item.get("added_at", ""), now, tz)
        line = f"- {age} {text}" if age else f"- {text}"
        line_tokens = estimate_tokens(line) + 4
        if used_tokens + line_tokens > max_tokens:
            break
        lines.append(line)
        used_tokens += line_tokens
    if not lines:
        return ""
    header = "Known long-term context (character memory, shared across all chats):"
    return f"{header}\n" + "\n".join(lines)


REMINDER_CAPTURED = "captured"
REMINDER_CLARIFY = "clarify"
REMINDER_NONE = "none"
REMINDER_FAILED = "failed"


def _persist_detected_intention(
    conf_uid: str, detected: Any
) -> Optional[Dict[str, Any]]:
    """Write one detected intention. Returns the stored row or None."""
    try:
        import uuid as _uuid

        from .future_intentions import add_future_intention

        filepath = get_character_state_path(conf_uid)
        # Capture is a read-modify-write against the same authoritative file
        # as claim/complete/release. Hold the same lock for the whole
        # transaction so a pre-turn capture snapshot cannot overwrite a
        # concurrent claim or completion. ``_get_state_lock`` returns an
        # RLock; ``save_character_state`` re-enters it safely. This is an
        # in-process lock only: it does not serialize a second process.
        with _get_state_lock(filepath):
            state = load_character_state(conf_uid)
            intention_id = _uuid.uuid4().hex
            updated = add_future_intention(
                state.future_intentions, detected, intention_id=intention_id
            )
            state.future_intentions = updated
            if not save_character_state(conf_uid, state):
                return None
            for item in reversed(updated):
                if item.get("id") == intention_id:
                    logger.info(
                        "Future intention stored: kind={} due_at={} text_chars={} "
                        "resolved={}",
                        getattr(detected, "kind", "reminder"),
                        detected.due_at,
                        len(detected.text),
                        bool(getattr(detected, "delivery_text", None)),
                    )
                    return dict(item)
            # Same-turn duplicate (pre-turn receipt already wrote it, then the
            # post-turn observer ran): the existing row is authoritative and no
            # second write happened. Never log this as a new store.
            normalized = detected.text.strip().lower()
            for item in updated:
                if (
                    item.get("status") == "pending"
                    and str(item.get("text", "")).strip().lower() == normalized
                ):
                    logger.debug(
                        "Future intention deduplicated: kind={}",
                        getattr(detected, "kind", "reminder"),
                    )
                    return dict(item)
            return None
    except Exception as error:
        logger.warning("Future intention not persisted: type={}", type(error).__name__)
        return None


def capture_reminder(
    conf_uid: str,
    user_text: str,
    *,
    now: Optional[datetime] = None,
    tz: Optional[str] = None,
    recent_messages: Optional[Any] = None,
) -> tuple[str, Optional[Dict[str, Any]]]:
    """Verified reminder capture: ``(status, stored_row)``.

    Statuses: ``captured`` (persisted), ``clarify`` (referenced payload could
    not be resolved -- nothing stored), ``none`` (not a reminder) or
    ``failed`` (the write did not persist). Callers must never report success
    unless the status is ``captured``.
    """
    try:
        from .future_intentions import detect_reminder_request
    except Exception:
        return (REMINDER_FAILED, None)
    try:
        detection = detect_reminder_request(
            user_text, recent_messages, now=now, tz=tz
        )
    except Exception as error:
        logger.debug("Reminder detection failed: type={}", type(error).__name__)
        return (REMINDER_FAILED, None)
    if detection.status == "clarify":
        return (REMINDER_CLARIFY, None)
    if detection.status != "captured" or detection.intention is None:
        return (REMINDER_NONE, None)
    row = _persist_detected_intention(conf_uid, detection.intention)
    return (REMINDER_CAPTURED, row) if row else (REMINDER_FAILED, None)


def record_future_intention(
    conf_uid: str,
    user_text: str,
    *,
    now: Optional[datetime] = None,
    tz: Optional[str] = None,
    recent_messages: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """Detect and persist one reminder request or natural future plan.

    Tries the explicit reminder grammar and the referential reminder grammar
    first, then the natural future-plan grammar. Returns the stored entry or
    None when the turn carried neither (or the reference was ambiguous and
    needs clarification). Same-turn duplicates are not stored twice.
    Never raises.
    """
    try:
        from .future_intentions import detect_future_plan
    except Exception:
        return None
    status, row = capture_reminder(
        conf_uid, user_text, now=now, tz=tz, recent_messages=recent_messages
    )
    if status in (REMINDER_CAPTURED, REMINDER_FAILED):
        return row
    if status == REMINDER_CLARIFY:
        return None
    try:
        detected = detect_future_plan(user_text, now=now, tz=tz)
    except Exception:
        return None
    if detected is None:
        return None
    return _persist_detected_intention(conf_uid, detected)


@_state_transaction
def complete_future_intention(conf_uid: str, intention_id: str) -> bool:
    """Mark one reminder request done; False when missing or unwritable."""
    try:
        from .future_intentions import complete_future_intention as _complete

        state = load_character_state(conf_uid)
        updated, changed = _complete(state.future_intentions, intention_id)
        if not changed:
            return False
        state.future_intentions = updated
        return bool(save_character_state(conf_uid, state))
    except Exception:
        return False


@_state_transaction
def cancel_stored_future_intention(conf_uid: str, intention_id: str) -> bool:
    """Cancel one pending reminder request; False when missing/unwritable.

    Read-modify-write against the authoritative file (same discipline as the
    goal-evidence anchor): only a PENDING row with this id transitions, so a
    cancel can never complete, revive, or duplicate anything else.
    """
    try:
        from .future_intentions import cancel_future_intention as _cancel

        state = load_character_state(conf_uid)
        updated, changed = _cancel(state.future_intentions, intention_id)
        if not changed:
            return False
        state.future_intentions = updated
        return bool(save_character_state(conf_uid, state))
    except Exception:
        return False


@_state_transaction
def retract_interaction_preference(
    conf_uid: str, preference_id: str
) -> tuple[Optional[CharacterState], int]:
    """Retract one stored interaction preference by id.

    Returns ``(state, removed)``. There is no delete in the preference
    lifecycle, so a retraction reuses the pre-existing terminal status:
    the ACTIVE row becomes SUPERSEDED (``superseded_by="manual-retract"``),
    which the prompt renderer already excludes. No schema change, no new
    status value, no migration. Read-modify-write against the authoritative
    file; only an ACTIVE row with this id transitions, so nothing else can
    be completed, revived, or duplicated. A zero ``removed`` with a non-None
    state means nothing matched and must not be reported as a removal.
    """
    try:
        from .interaction_preferences import _now_iso as _pref_now_iso
    except Exception:
        _pref_now_iso = None  # type: ignore[assignment]
    try:
        target = str(preference_id or "").strip()
        if not target:
            return load_character_state(conf_uid), 0
        state = load_character_state(conf_uid)
        kept: List[Dict[str, Any]] = []
        removed = 0
        for item in state.interaction_preferences or []:
            parsed = normalize_stored_preference(item)
            if parsed is None:
                kept.append(item)
                continue
            if parsed["id"] == target and parsed["status"] == PREFERENCE_STATUS_ACTIVE:
                superseded = dict(parsed)
                superseded["status"] = PREFERENCE_STATUS_SUPERSEDED
                superseded["superseded_by"] = "manual-retract"
                try:
                    superseded["updated_at"] = (
                        _pref_now_iso() if _pref_now_iso else _now_iso()
                    )
                except Exception:
                    pass
                kept.append(superseded)
                removed += 1
            else:
                kept.append(item)
        if removed == 0:
            return state, 0
        state.interaction_preferences = kept
        if not save_character_state(conf_uid, state):
            return None, 0
        return state, removed
    except Exception as error:
        logger.debug(
            "Interaction preference retract failed: type={}",
            type(error).__name__,
        )
        return None, 0


def claim_due_future_intentions(
    conf_uid: str,
    *,
    owner: str,
    now: Optional[datetime] = None,
    lease_seconds: int = 600,
    max_claims: Optional[int] = None,
    exclude_ids: Any = None,
    kind: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Atomically claim due pending reminders for one dispatch attempt.

    Returns the claimed rows (with ``claimed_by``/``claim_until``) or an empty
    list when another live attempt owns them. Rows stay ``pending`` so the
    reminder text still renders in the proactive prompt; ``status`` becomes
    ``done`` only after ``complete_claimed_future_intentions``. ``exclude_ids``
    lets the dispatcher skip rows that are in a per-row retry window.

    Before claiming, rows that already have a durable delivery receipt are
    reconciled to ``done`` instead of being claimed: the message was already
    delivered, and only the completion write (or the process) failed. This is
    what makes a failed completion or a crash after delivery non-duplicating.
    """
    try:
        from .future_intentions import claim_due_intentions as _claim
        from .future_intentions import complete_delivered_intentions
        from .reminder_delivery import delivered_ids

        filepath = get_character_state_path(conf_uid)
        with _get_state_lock(filepath):
            # Read the append-only journal INSIDE the transaction: a receipt
            # appended before this point is always seen together with the
            # state it protects. A receipt appended while this transaction is
            # already running can only belong to a row still claimed by its
            # own delivery attempt; the lease blocks a second claim, and the
            # next claim reconciles it after the completion (or its failure).
            delivered = delivered_ids(conf_uid)
            state = load_character_state(conf_uid)
            if delivered:
                reconciled_rows, reconciled = complete_delivered_intentions(
                    state.future_intentions, delivered
                )
                if reconciled:
                    state.future_intentions = reconciled_rows
                    if not save_character_state(conf_uid, state):
                        # Never claim a row the journal proves was delivered.
                        # The receipt keeps blocking the duplicate until the
                        # reconciliation write can succeed.
                        logger.warning(
                            "Delivered reminder reconciliation not persisted: "
                            "count={}",
                            reconciled,
                        )
                        return []
                    logger.info(
                        "Delivered reminder reconciled to done: count={}",
                        reconciled,
                    )
            excluded = set(delivered)
            for value in (
                [exclude_ids] if isinstance(exclude_ids, str) else (exclude_ids or [])
            ):
                text = str(value or "").strip()
                if text:
                    excluded.add(text)
            rows, claimed = _claim(
                state.future_intentions,
                now=now,
                owner=owner,
                lease_seconds=lease_seconds,
                max_claims=max_claims,
                exclude_ids=excluded,
                kind=kind,
            )
            if not claimed:
                return []
            state.future_intentions = rows
            if not save_character_state(conf_uid, state):
                return []
            return claimed
    except Exception as error:
        logger.debug("Future intention claim failed: type={}", type(error).__name__)
        return []


def recover_stale_claims(
    conf_uid: str,
) -> Optional[int]:
    """Clear reminder claims left by a provably dead process.

    Runs once per character per process (the handler calls it when a history
    becomes active). Safety comes from :mod:`claim_identity`: a claim held by
    a live process -- including a second instance sharing this data directory
    -- is never touched, and a legacy owner without a process token falls
    back to the lease. Only rows that are still ``pending`` are considered;
    ``done`` rows are terminal. Returns the number of claims cleared, or
    ``None`` when the state could not be read/written so the caller may retry
    on a later activation instead of waiting for the lease.
    """
    if not conf_uid:
        return 0
    try:
        from .claim_identity import owner_is_dead
        from .future_intentions import normalize_stored_intention

        filepath = get_character_state_path(conf_uid)
        with _get_state_lock(filepath):
            state = load_character_state(conf_uid)
            rows: List[Dict[str, Any]] = []
            cleared = 0
            for item in state.future_intentions or []:
                parsed = normalize_stored_intention(item)
                if parsed is None:
                    rows.append(item)
                    continue
                holder = parsed.get("claimed_by", "")
                if (
                    parsed.get("status") == "pending"
                    and holder
                    and owner_is_dead(holder)
                ):
                    parsed.pop("claimed_by", None)
                    parsed.pop("claim_until", None)
                    cleared += 1
                rows.append(parsed)
            if not cleared:
                return 0
            state.future_intentions = rows
            if not save_character_state(conf_uid, state):
                return None
            logger.info(
                "Reminder claims recovered from dead processes: count={}",
                cleared,
            )
            return cleared
    except Exception as error:
        logger.debug(
            "Reminder claim recovery skipped: type={}", type(error).__name__
        )
        return None


def complete_claimed_future_intentions(
    conf_uid: str,
    *,
    owner: str,
    intention_ids: List[str],
) -> int:
    """Mark only ``owner``'s claimed reminders done; returns count."""
    try:
        from .future_intentions import complete_claimed_intentions as _complete

        filepath = get_character_state_path(conf_uid)
        with _get_state_lock(filepath):
            state = load_character_state(conf_uid)
            rows, completed = _complete(
                state.future_intentions,
                owner=owner,
                intention_ids=intention_ids,
            )
            if not completed:
                return 0
            state.future_intentions = rows
            if not save_character_state(conf_uid, state):
                return 0
            return completed
    except Exception as error:
        logger.debug(
            "Future intention completion failed: type={}", type(error).__name__
        )
        return 0


def release_claimed_future_intentions(
    conf_uid: str,
    *,
    owner: str,
    intention_ids: List[str],
) -> int:
    """Release ``owner``'s claims so an undelivered reminder can retry."""
    try:
        from .future_intentions import release_intention_claims as _release

        filepath = get_character_state_path(conf_uid)
        with _get_state_lock(filepath):
            state = load_character_state(conf_uid)
            rows, released = _release(
                state.future_intentions,
                owner=owner,
                intention_ids=intention_ids,
            )
            if not released:
                return 0
            state.future_intentions = rows
            if not save_character_state(conf_uid, state):
                return 0
            return released
    except Exception as error:
        logger.debug("Future intention release failed: type={}", type(error).__name__)
        return 0


@_state_transaction
def renew_claimed_future_intentions(
    conf_uid: str,
    *,
    owner: str,
    intention_ids: List[str],
    lease_seconds: int = 600,
    now: Optional[datetime] = None,
) -> int:
    """Extend ``owner``'s live reminder claims; returns the renewed count.

    Called by a dispatcher heartbeat while its provider turn is still running.
    The lease is what stops another server process from claiming the same row;
    without renewal a turn longer than ``lease_seconds`` would be taken over
    and delivered twice while the first stream is still open.

    Fail-soft: a read/write problem returns 0, which the caller treats as "the
    lease was not renewed" (it keeps trying on the next heartbeat tick).
    """
    try:
        from .future_intentions import renew_intention_claims as _renew

        state = load_character_state(conf_uid)
        rows, renewed = _renew(
            state.future_intentions,
            owner=owner,
            intention_ids=intention_ids,
            now=now,
            lease_seconds=lease_seconds,
        )
        if not renewed:
            return 0
        state.future_intentions = rows
        if not save_character_state(conf_uid, state):
            return 0
        return renewed
    except Exception as error:
        logger.debug(
            "Future intention lease renewal failed: type={}", type(error).__name__
        )
        return 0


@_state_transaction
def consume_due_future_intentions(
    conf_uid: str,
    *,
    now: Optional[datetime] = None,
) -> int:
    """Legacy direct completion of all due reminders; returns count.

    The proactive dispatcher no longer calls this: it claims rows before the
    prompt and completes them only after delivery (see
    ``claim_due_future_intentions`` / ``complete_claimed_future_intentions``).
    Kept for existing callers and tests that explicitly consume on demand.
    """
    try:
        from .future_intentions import complete_future_intention as _complete
        from .future_intentions import due_intentions

        state = load_character_state(conf_uid)
        due = due_intentions(state.future_intentions, now=now)
        if not due:
            return 0
        rows = list(state.future_intentions)
        count = 0
        for item in due:
            updated, changed = _complete(rows, str(item.get("id", "")))
            if changed:
                rows = updated
                count += 1
        if count:
            state.future_intentions = rows
            if not save_character_state(conf_uid, state):
                return 0
        return count
    except Exception:
        return 0
