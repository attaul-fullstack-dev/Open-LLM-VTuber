from typing import Dict, List, Optional, Callable, TypedDict, Any
from datetime import datetime, timedelta
from fastapi import WebSocket, WebSocketDisconnect
import asyncio
import json
import uuid
from enum import Enum
import numpy as np
from loguru import logger

from .service_context import ServiceContext
from .chat_group import (
    ChatGroupManager,
    handle_group_operation,
    handle_client_disconnect,
    broadcast_to_group,
)
from .message_handler import message_handler
from .utils.stream_audio import prepare_audio_payload
from .chat_history_manager import (
    create_new_history,
    get_history,
    get_metadata,
    delete_history,
    get_history_list,
    resumable_continuations,
    update_metadate,
)
from .attachment_memory import delete_attachment_memories_for_session
from .config_manager.utils import scan_config_alts_directory, scan_bg_directory
from .conversations.conversation_handler import (
    handle_conversation_trigger,
    handle_group_interrupt,
    handle_individual_interrupt,
)
from .world_state import load_and_reconcile_world_state, utcnow
from .character_state import (
    get_character_voice_output_enabled,
    recover_stale_claims,
    set_character_timezone,
    set_character_voice_output_enabled,
)
from .claim_identity import claim_owner as process_claim_owner
from .conversations.single_conversation import process_single_conversation
from .conversations.conversation_utils import EMOJI_LIST, send_canonical_final
from .message_delivery import (
    STATUS_DELIVERED,
    DeliverySummary,
    apply_ack,
    claim_retry,
    release_retry_claim,
    unsettled_messages,
)
from . import conversation_handoff
from .autonomous_decision import OUTCOME_GOAL_BEHAVIOR
from .proactive_gate import (
    ProactiveBudgetState,
    ProactiveGateConfig,
    classify_trigger,
    evaluate_gate,
    load_proactive_state,
    record_proactive_answered,
    record_proactive_dispatch,
    record_reminder_dispatch,
    record_suppressed,
    save_proactive_state,
)
from .proactive_chat import (
    ProactiveChatConfig,
    ProactiveIntent,
    ProactiveIntentContext,
    ProactiveIntentStrategy,
    ProactiveIntentSignals,
    ProactiveRuntimeState,
    ProactiveStateMachine,
    ProactiveTurnStrategy,
    band_for,
    build_semantic_proactive_context,
    compute_intent_signals,
    resolve_proactive_intent_decision,
)


def _log_typed_proactive_decision(machine, state, decision) -> None:
    """Log the typed Autonomous Decision Layer record for one proactive turn.

    Observation only. The existing ``ProactiveStateMachine`` remains the sole
    authority on eligibility, cooldown and intent; this never gates, never
    reschedules and never touches the socket. Fail-soft by construction.
    """
    try:
        from .autonomous_decision import classify_proactive_decision
        from .world_state import utcnow

        try:
            eligible = bool(machine.is_eligible(state))
        except Exception:
            # A decision was produced, so treat it as eligible for labelling.
            eligible = True
        typed = classify_proactive_decision(
            eligible=eligible,
            reason=str(getattr(decision, "reason", "") or ""),
            moment=utcnow(),
            strategy=getattr(decision, "strategy", None),
            intent=getattr(decision, "intent", None),
        )
        logger.debug(
            "Autonomous decision typed: outcome={} reason={} acts={} "
            "cooldown_until={} strategy={} intent={}",
            typed.outcome,
            typed.reason,
            typed.acts,
            typed.cooldown_until,
            typed.metadata.get("strategy"),
            typed.metadata.get("intent"),
        )
    except Exception as error:
        logger.debug(
            "Typed proactive decision unavailable: type={}", type(error).__name__
        )


class MessageType(Enum):
    """Enum for WebSocket message types"""

    GROUP = ["add-client-to-group", "remove-client-from-group"]
    HISTORY = [
        "fetch-history-list",
        "fetch-and-set-history",
        "create-new-history",
        "delete-history",
        "reset-relationship",
        "compact-conversation",
        "rename-history",
        "fetch-character-memory",
        "delete-character-memory",
        "reset-character-memory",
        "reset-character-state",
    ]
    CONVERSATION = ["mic-audio-end", "text-input", "ai-speak-signal"]
    CONFIG = ["fetch-configs", "switch-config"]
    CONTROL = [
        "interrupt-signal",
        "audio-play-start",
        "voice-output-toggle",
    ]
    DATA = ["mic-audio-data"]


class WSMessage(TypedDict, total=False):
    """Type definition for WebSocket messages"""

    type: str
    action: Optional[str]
    text: Optional[str]
    audio: Optional[List[float]]
    # text-input attachments: list of {source, data, mime_type} dicts with
    # optional client metadata (name, size). Validated per file by
    # sanitize_images in conversation_utils; never a list of bare strings.
    images: Optional[List[Dict[str, Any]]]
    history_uid: Optional[str]
    file: Optional[str]
    display_text: Optional[dict]
    timezone: Optional[str]
    enabled: Optional[bool]


def create_locked_send_text(websocket: WebSocket):
    """Serialize all ``send_text`` calls on one connection.

    Multiple coroutines write to the same WebSocket: the background
    conversation task, the TTS payload sender task, and the receive loop
    (interrupts/errors). When the transport write buffer is paused (slow
    client, large audio payloads), two concurrent drains race inside
    websockets' legacy protocol and its bare ``assert waiter is None or
    waiter.cancelled()`` raises ``AssertionError`` with an empty message.
    Serializing sends removes that race without reordering messages beyond
    the lock itself.
    """
    send_lock = asyncio.Lock()
    original_send_text = websocket.send_text

    async def locked_send_text(message: str) -> None:
        async with send_lock:
            await original_send_text(message)

    return locked_send_text


#: Outbound frame types that carry the assistant's words. Everything else
#: (``control``, ``latency-event``, ``tool_call_status``, ``error``,
#: ``history-auto-titled`` ...) is turn bookkeeping and must never be mistaken
#: for a reminder that reached the user.
_CONTENT_FRAME_TYPES = frozenset({"audio", "full-text", "text", "subtitle"})


def _frame_assistant_text(frame: Any) -> str:
    """Display text carried by one frame ("" when it carries none)."""
    if not isinstance(frame, dict):
        return ""
    display = frame.get("display_text")
    if isinstance(display, dict):
        text = display.get("text")
        if isinstance(text, str):
            return text
    return ""


def _frame_carries_assistant_content(frame: Any) -> bool:
    """True only for one outbound frame that actually carries Mili's words."""
    if not isinstance(frame, dict) or frame.get("type") not in _CONTENT_FRAME_TYPES:
        return False
    if _frame_assistant_text(frame).strip():
        return True
    for key in ("text", "transcript"):
        value = frame.get(key)
        if isinstance(value, str) and value.strip():
            return True
    return bool(frame.get("audio"))


def _carries_assistant_content(payload: Any) -> bool:
    """True only for one outbound frame that actually carries Mili's words."""
    if not isinstance(payload, str):
        return False
    try:
        frame = json.loads(payload)
    except (TypeError, ValueError):
        return False
    return _frame_carries_assistant_content(frame)


class _ProactiveDeliveryProbe:
    """Observe whether any assistant content left this process this turn.

    The websocket transport has no delivery acknowledgment: ``send_text``
    returning means the frame was handed to the ASGI server, not that the
    client rendered it. The probe therefore records only what is observable --
    that at least one content frame was accepted by the transport -- and the
    dispatcher treats that as "may already have reached the user".

    A turn cancelled or failed before the first content frame reports
    ``delivered is False``, so an attempt that never spoke is still retryable
    instead of being lost. Bookkeeping frames never count, which keeps a
    cancel during prompt build / TTS warm-up out of the delivery path.

    ``refused`` is the opposite evidence and matters because the TTS sender
    swallows transport errors (``TTSTaskManager._process_payload_queue``
    returns on a dead socket) while the turn still accumulates its text: a
    truthy response does NOT prove anything was handed off. A refused content
    frame means the transport actively declined that payload, so a turn that
    produced text with no confirmed frame and at least one refusal must stay
    retryable rather than be completed silently.

    ``delivered_text`` is the concatenation of the display text of the accepted
    content frames: the exact words this attempt may claim in the transcript.
    It exists because history was previously written from the GENERATED text,
    which recorded sentences the transport had refused -- and, for a reminder
    that stayed pending and was retried, duplicated the reminder on reconnect.
    """

    def __init__(self, send: Callable[[str], Any]):
        self._send = send
        self.frames = 0
        self.content_frames = 0
        self.refused_content = 0
        self.delivered_text = ""

    @property
    def delivered(self) -> bool:
        return self.content_frames > 0

    @property
    def refused(self) -> bool:
        return self.refused_content > 0

    async def __call__(self, payload: str) -> None:
        # Parse once: audio frames are large, so the probe must not decode the
        # same payload twice just to classify it and read its text.
        frame = None
        if isinstance(payload, str):
            try:
                frame = json.loads(payload)
            except (TypeError, ValueError):
                frame = None
        carries_content = _frame_carries_assistant_content(frame)
        try:
            result = await self._send(payload)
        except asyncio.CancelledError:
            # An in-flight send has no observable outcome; counting it either
            # way would invent evidence. Let the caller's cancellation path
            # decide from the frames that did complete.
            raise
        except Exception:
            self.frames += 1
            if carries_content:
                self.refused_content += 1
            raise
        self.frames += 1
        if carries_content:
            self.content_frames += 1
            self.delivered_text += _frame_assistant_text(frame)
        return result


class WebSocketHandler:
    """Handles WebSocket connections and message routing"""

    # Upper bound for one proactive scheduler sleep. Keeps the timer responsive
    # to a reminder due time (and to wall-clock jumps) without hot-spinning.
    REMINDER_WAKE_CAP_SECONDS = 60.0
    # After a failed reminder attempt the row is released for retry, but not
    # instantly: one paced retry per window, so a broken provider cannot turn
    # the reminder lane into an unbounded retry loop.
    REMINDER_RETRY_DELAY_SECONDS = 60.0
    # One reminder claim is the only cross-process exclusivity: the state lock
    # serialises whole transactions, but two server processes can still take
    # the same row over once ``claim_until`` has passed. The lease therefore
    # has to outlive the provider turn, and a heartbeat renews it while the
    # turn is still streaming (see ``_renew_reminder_claim``).
    REMINDER_CLAIM_LEASE_SECONDS = 600
    REMINDER_CLAIM_RENEW_SECONDS = 120.0
    # Stage 3 recovery: one ``client-hello`` may trigger at most this many
    # redeliveries, in order, so a reconnect cannot turn into a burst of
    # frames (and audio) the client has to absorb at once.
    MAX_REDELIVERIES_PER_HELLO = 10

    def __init__(self, default_context_cache: ServiceContext):
        """Initialize the WebSocket handler with default context"""
        self.client_connections: Dict[str, WebSocket] = {}
        self.client_contexts: Dict[str, ServiceContext] = {}
        self.chat_group_manager = ChatGroupManager()
        self.current_conversation_tasks: Dict[str, Optional[asyncio.Task]] = {}
        # Turns detached by a mid-turn disconnect, keyed by history_uid.
        # Ownership outlives the dead socket so the turn can finish, stay
        # serialised against the next trigger, and resync to the new socket.
        self._detached_turns: Dict[str, asyncio.Task] = {}
        # Which live client is currently viewing which history. Lets a
        # finished detached turn deliver its result to the reconnected UI.
        self._history_subscribers: Dict[str, str] = {}
        self.default_context_cache = default_context_cache
        self.received_data_buffers: Dict[str, np.ndarray] = {}
        self._proactive_timer_tasks: Dict[str, asyncio.Task] = {}
        self._reminder_scheduler_tasks: Dict[str, asyncio.Task] = {}
        self._reminder_wakeup_events: Dict[str, asyncio.Event] = {}
        self._proactive_states: Dict[str, Dict[str, ProactiveRuntimeState]] = {}
        # Earliest time each failed reminder row may be retried (UTC), keyed
        # by client then row id. Per-row pacing means one failing reminder
        # cannot gate every other due row for the whole client.
        self._reminder_row_retry_not_before: Dict[str, Dict[str, datetime]] = {}
        # Proactive V2: persisted accounting (survives reconnect + restart) and
        # the deterministic gate config. The gate is evaluated BEFORE any
        # provider call, so a suppressed turn never reaches the LLM.
        self._proactive_budget_state: Dict[str, ProactiveBudgetState] = {}
        self._proactive_gate_config = ProactiveGateConfig()
        self._proactive_machines: Dict[str, ProactiveStateMachine] = {}
        self._proactive_maintenance: set[str] = set()
        # Goal-evidence anchors detected by a trigger but not yet consumed.
        # key -> (agent, goal_id, evidence_id). Written by
        # ``_goal_evidence_trigger`` and consumed only once the V2 gate
        # allows the turn, so a suppressed turn cannot silently drop a goal.
        self._pending_goal_evidence: Dict[str, tuple] = {}
        # Which connections announced the delivery protocol (``client-hello``)
        # and under which stable client instance. A connection that never
        # announced itself keeps the legacy behaviour: no summary, no
        # scheduled redelivery, and its receipts still settle by owner only.
        self.client_protocols: Dict[str, Dict[str, object]] = {}

        # Message handlers mapping
        self._message_handlers = self._init_message_handlers()

    def _detached_registry(self) -> Dict[str, asyncio.Task]:
        """Detached-turn registry, created on demand.

        Lazily initialised so a handler built without __init__ (tests,
        partial construction) still behaves correctly instead of raising.
        """
        registry = self.__dict__.get("_detached_turns")
        if registry is None:
            registry = {}
            self.__dict__["_detached_turns"] = registry
        return registry

    def _subscriber_registry(self) -> Dict[str, str]:
        """client_uid -> history_uid view map, created on demand."""
        registry = self.__dict__.get("_history_subscribers")
        if registry is None:
            registry = {}
            self.__dict__["_history_subscribers"] = registry
        return registry

    def _protocol_registry(self) -> Dict[str, Dict[str, object]]:
        """client_uid -> announced protocol facts, created on demand."""
        registry = self.__dict__.get("client_protocols")
        if registry is None:
            registry = {}
            self.__dict__["client_protocols"] = registry
        return registry

    def _pending_goal_evidence_registry(self) -> Dict[str, tuple]:
        """Deferred goal-evidence anchors, created on demand.

        Lazily initialised so a handler built without ``__init__`` (tests,
        partial construction) still behaves correctly instead of raising.
        """
        registry = self.__dict__.get("_pending_goal_evidence")
        if registry is None:
            registry = {}
            self.__dict__["_pending_goal_evidence"] = registry
        return registry

    @staticmethod
    def _goal_evidence_key(context: ServiceContext) -> str:
        """Character-scoped key for a deferred goal-evidence anchor."""
        agent = getattr(context, "agent_engine", None)
        return str(getattr(agent, "_character_conf_uid", None) or id(context))

    def _consume_pending_goal_evidence(self, context: ServiceContext) -> None:
        """Pin a deferred goal-evidence anchor (dispatch time only).

        Fail-soft: any problem leaves the anchor unpinned so the next cycle
        re-detects it rather than losing the goal.
        """
        registry = self._pending_goal_evidence_registry()
        key = self._goal_evidence_key(context)
        entry = registry.pop(key, None)
        if not entry:
            return
        agent, goal_id, evidence_id = entry
        # Prefer the read-modify-write variant so the anchor cannot revert a
        # goal another session activated since this agent last loaded state.
        anchor = getattr(agent, "record_goal_evidence_fresh", None)
        if not callable(anchor):
            anchor = getattr(agent, "record_goal_evidence", None)
        if not callable(anchor):
            return
        try:
            anchor(goal_id, evidence_id)
        except Exception as error:
            logger.debug(
                "Deferred goal evidence anchor failed: type={}",
                type(error).__name__,
            )

    def _discard_pending_goal_evidence(self, context: ServiceContext) -> None:
        """Drop a deferred anchor (gate suppression / disconnect).

        The underlying evidence stays unconsumed on disk, so the goal is
        simply re-detected on the next cycle.
        """
        self._pending_goal_evidence_registry().pop(
            self._goal_evidence_key(context), None
        )

    @staticmethod
    def _update_user_timezone(context: ServiceContext, data: dict) -> None:
        """Remember the session IANA timezone reported by the frontend.

        Used for user-local World State time rules. Missing/invalid values
        keep the previous session value (or UTC fallback when never set).
        """
        try:
            tz = data.get("timezone") if isinstance(data, dict) else None
        except Exception:
            tz = None
        if isinstance(tz, str) and tz.strip():
            context.user_timezone = tz.strip()[:64]
            agent = getattr(context, "agent_engine", None)
            if agent is not None and hasattr(agent, "_user_timezone"):
                agent._user_timezone = context.user_timezone
            # Persist last-known zone so restart/proactive turns keep
            # user-local interpretation before the next frontend message.
            try:
                conf_uid = getattr(
                    getattr(context, "character_config", None), "conf_uid", None
                )
                if conf_uid:
                    set_character_timezone(conf_uid, context.user_timezone)
            except Exception:
                pass

    def _proactive_config(self, context: ServiceContext) -> ProactiveChatConfig:
        settings = (
            context.character_config.agent_config.agent_settings.basic_memory_agent
        )
        # Proactive V2: build the deterministic gate config from the same
        # settings object, so config and runtime can never drift apart.
        self._proactive_gate_config = ProactiveGateConfig(
            minimum_proactive_gap_seconds=settings.minimum_proactive_gap_seconds,
            proactive_daily_hard_limit=settings.proactive_daily_hard_limit,
            maximum_unanswered_consecutive=settings.maximum_unanswered_consecutive,
            ignored_threshold_before_backoff=settings.ignored_before_backoff,
            backoff_multiplier=settings.backoff_multiplier,
            max_backoff_seconds=settings.max_backoff_seconds,
            quiet_hours_start_hour=settings.quiet_hours_start_hour,
            quiet_hours_end_hour=settings.quiet_hours_end_hour,
            meaningful_trigger_budget_per_hour=settings.meaningful_trigger_budget_per_hour,
            idle_trigger_budget_per_hour=settings.idle_trigger_budget_per_hour,
            idle_trigger_budget_per_day=settings.idle_trigger_budget_per_day,
            behavior_on_budget_exhausted=settings.behavior_on_budget_exhausted,
        )
        return ProactiveChatConfig(
            enabled=settings.proactive_enabled,
            initial_idle_min_seconds=settings.initial_idle_min_seconds,
            initial_idle_max_seconds=settings.initial_idle_max_seconds,
            followup_idle_min_seconds=settings.followup_idle_min_seconds,
            followup_idle_max_seconds=settings.followup_idle_max_seconds,
            ignored_before_backoff=settings.ignored_before_backoff,
            backoff_min_seconds=settings.backoff_min_seconds,
            backoff_max_seconds=settings.backoff_max_seconds,
            intent_strategy=settings.proactive_intent_strategy,
            intent_weights=settings.proactive_intent_weights,
        )

    async def _cancel_proactive_timer(self, client_uid: str) -> None:
        task = self._proactive_timer_tasks.pop(client_uid, None)
        if not task or task.done() or task is asyncio.current_task():
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    def _reminder_conditions_allow(
        self,
        client_uid: str,
        history_uid: str,
    ) -> bool:
        context = self.client_contexts.get(client_uid)
        websocket = self.client_connections.get(client_uid)
        if (
            not context
            or not websocket
            or context.history_uid != history_uid
            or client_uid in self._proactive_maintenance
        ):
            return False
        group = self.chat_group_manager.get_client_group(client_uid)
        return not group or len(group.members) <= 1

    async def _cancel_reminder_scheduler(self, client_uid: str) -> None:
        if not hasattr(self, "_reminder_scheduler_tasks"):
            self._reminder_scheduler_tasks = {}
        if not hasattr(self, "_reminder_wakeup_events"):
            self._reminder_wakeup_events = {}
        task = self._reminder_scheduler_tasks.pop(client_uid, None)
        self._reminder_wakeup_events.pop(client_uid, None)
        if not task or task.done() or task is asyncio.current_task():
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    def _wake_reminder_scheduler(self, client_uid: str) -> None:
        if not hasattr(self, "_reminder_wakeup_events"):
            self._reminder_wakeup_events = {}
        event = self._reminder_wakeup_events.get(client_uid)
        if event is not None:
            event.set()

    async def _ensure_reminder_scheduler(
        self,
        client_uid: str,
        history_uid: Optional[str],
    ) -> None:
        """Start or wake the independent high-priority reminder scheduler."""
        if not hasattr(self, "_reminder_scheduler_tasks"):
            self._reminder_scheduler_tasks = {}
        if not hasattr(self, "_reminder_wakeup_events"):
            self._reminder_wakeup_events = {}
        if not history_uid or client_uid not in self.client_connections:
            return
        context = self.client_contexts.get(client_uid)
        if not context:
            return
        self._recover_stale_reminder_claims(context)
        task = self._reminder_scheduler_tasks.get(client_uid)
        if task is not None and not task.done():
            self._wake_reminder_scheduler(client_uid)
            return

        wakeup_event = self._reminder_wakeup_events.setdefault(client_uid, asyncio.Event())
        wakeup_event.clear()
        self._reminder_scheduler_tasks[client_uid] = asyncio.create_task(
            self._run_reminder_scheduler(client_uid, history_uid),
            name=f"reminder-scheduler-{client_uid}-{history_uid}",
        )

    def _has_active_reminder_scheduler(self, client_uid: str) -> bool:
        tasks = getattr(self, "_reminder_scheduler_tasks", None)
        if not isinstance(tasks, dict):
            return False
        task = tasks.get(client_uid)
        return bool(task is not None and not task.done())

    async def _pause_proactive_for_maintenance(self, client_uid: str) -> None:
        self._proactive_maintenance.add(client_uid)
        await self._cancel_proactive_timer(client_uid)
        await self._cancel_reminder_scheduler(client_uid)

    async def _resume_proactive_after_maintenance(
        self, client_uid: str, context: ServiceContext
    ) -> None:
        self._proactive_maintenance.discard(client_uid)
        await self._activate_proactive_for_history(client_uid, context.history_uid)

    def _recover_stale_reminder_claims(self, context: Any) -> None:
        """Clear reminder claims left by a dead process, once per character.

        Lazy startup recovery: the proactive scheduler only starts when a
        history becomes active, so this is the first moment a claim matters.
        ``recover_stale_claims`` never touches a claim held by a live process
        (including a second instance), so this is safe under the current
        single-process deployment without a global startup sweep.
        """
        try:
            conf_uid = getattr(
                getattr(context, "character_config", None), "conf_uid", None
            )
            if not conf_uid:
                return
            recovered = getattr(self, "_claim_recovery_done", None)
            if recovered is None:
                recovered = set()
                self._claim_recovery_done = recovered
            if conf_uid in recovered:
                return
            result = recover_stale_claims(conf_uid)
            # A failed read/write stays unmarked so the next activation retries
            # instead of leaving the claim to the full lease.
            if result is not None:
                recovered.add(conf_uid)
        except Exception as error:
            logger.debug(
                "Reminder claim recovery skipped: type={}", type(error).__name__
            )

    async def _activate_proactive_for_history(
        self,
        client_uid: str,
        history_uid: Optional[str],
        *,
        user_activity: bool = True,
    ) -> None:
        """Start one efficient randomized timer for the active chat."""
        await self._cancel_proactive_timer(client_uid)
        if not history_uid or client_uid not in self.client_connections:
            return
        context = self.client_contexts.get(client_uid)
        if not context:
            return
        self._recover_stale_reminder_claims(context)
        # Always ensure independent high-priority reminder scheduler is running
        await self._ensure_reminder_scheduler(client_uid, history_uid)
        try:
            machine = self._proactive_machines.get(client_uid)
            config = self._proactive_config(context)
            if machine is None or machine.config != config:
                machine = ProactiveStateMachine(config)
                self._proactive_machines[client_uid] = machine
        except (AttributeError, ValueError) as error:
            logger.warning(
                "Proactive chat disabled because configuration is invalid: type={}",
                type(error).__name__,
            )
            return
        if not machine.config.enabled:
            return

        states = self._proactive_states.setdefault(client_uid, {})
        state = states.get(history_uid)
        if state is None:
            state = machine.new_state(history_uid)
            states[history_uid] = state
        elif user_activity:
            machine.record_user_activity(state)

        self._proactive_timer_tasks[client_uid] = asyncio.create_task(
            self._run_proactive_timer(client_uid, history_uid, state, machine),
            name=f"proactive-chat-{client_uid}-{history_uid}",
        )

    # ------------------------------------------------------------------
    # Proactive V2 — deterministic gate, persisted budget, trigger priority
    # ------------------------------------------------------------------

    @staticmethod
    def _budget_cache_key(client_uid: str, conf_uid: Optional[str]) -> str:
        """Cache key for proactive accounting: the CHARACTER, not the client.

        The persisted budget file is per-character, so two clients (tabs) of
        the same character must share one in-memory state object. Keying by
        client_uid gave each tab its own copy loaded from the same file;
        whichever tab persisted last silently rewound the other's counts.
        Clients without a character keep a private, unpersisted bucket.
        """
        return f"conf:{conf_uid}" if conf_uid else f"client:{client_uid}"

    def _budget_state(
        self, client_uid: str, conf_uid: Optional[str]
    ) -> ProactiveBudgetState:
        """Return (loading once) the persisted proactive accounting.

        Survives reconnect and backend restart; a reconnect must never hand out
        a fresh budget.
        """
        store = getattr(self, "_proactive_budget_state", None)
        if store is None:
            store = {}
            self._proactive_budget_state = store
        key = self._budget_cache_key(client_uid, conf_uid)
        state = store.get(key)
        if state is None:
            state = (
                load_proactive_state(conf_uid) if conf_uid else ProactiveBudgetState()
            )
            store[key] = state
        return state

    def _persist_budget(self, client_uid: str, conf_uid: Optional[str]) -> None:
        state = getattr(self, "_proactive_budget_state", {}).get(
            self._budget_cache_key(client_uid, conf_uid)
        )
        if state is None or not conf_uid:
            return
        save_proactive_state(conf_uid, state)

    def _evict_budget_if_unused(
        self, client_uid: str, conf_uid: Optional[str]
    ) -> None:
        """Drop the cached budget when its last client disconnects.

        Persists first, so eviction can never lose counts; the next client
        of the character reloads from disk. While another client of the same
        character is still connected the shared object stays put.
        """
        store = getattr(self, "_proactive_budget_state", None)
        if not store:
            return
        if conf_uid:
            for other_uid, other_ctx in list(
                getattr(self, "client_contexts", {}).items()
            ):
                if other_uid == client_uid:
                    continue
                other_conf = getattr(
                    getattr(other_ctx, "character_config", None), "conf_uid", None
                )
                if other_conf == conf_uid:
                    return  # still in use by a sibling client
            self._persist_budget(client_uid, conf_uid)
        store.pop(self._budget_cache_key(client_uid, conf_uid), None)

    @staticmethod
    def _meaningful_life_event(
        context: ServiceContext, since_iso: Optional[str]
    ) -> bool:
        """True when the life clock completed an activity since ``since_iso``.

        Read-only from the existing world state; no model call. This is the
        bridge that lets Mili comment on her OWN life without any LLM spent on
        deciding that something happened.
        """
        try:
            from .world_state import load_world_state

            agent = getattr(context, "agent_engine", None)
            conf_uid = getattr(agent, "_character_conf_uid", None)
            if not conf_uid:
                return False
            snapshot = load_world_state(conf_uid)
            history = list(getattr(snapshot, "recent_activity_history", None) or [])
            if not history:
                return False
            latest = history[-1]
            stamp = str(latest.get("at", "") or "")
            if not stamp:
                return False
            if since_iso and stamp <= str(since_iso):
                return False
            # A completed, non-trivial activity (not simply waking up).
            return latest.get("from") not in (None, "", "idle", "sleeping")
        except Exception as error:
            logger.debug(
                "Life-event trigger probe unavailable: type={}", type(error).__name__
            )
            return False

    def _goal_evidence_trigger(self, context: ServiceContext, now=None) -> bool:
        """True when an *active* stored goal has fresh deterministic evidence.

        This is the Autonomous Decision Layer's one contribution to proactive
        speech. It reads state that is already on disk (goals + episodic
        events), runs the pure ``classify_goal_evidence`` classifier, and pins
        the evidence it acted on so the same event can never fire the same goal
        twice. It performs **no** LLM call, creates no timer and no queue: the
        existing Proactive V2 gate below remains the only authority on whether
        anything is actually dispatched.

        ``now`` is an injectable clock (UTC aware). ``None`` means "use the
        real clock" — the production path. Tests pass a fake instant so the
        72h evidence horizon stays deterministic.

        Fail-soft: any problem means "no goal evidence", i.e. exactly the
        pre-existing behaviour.
        """
        try:
            agent = getattr(context, "agent_engine", None)
            classifier = getattr(agent, "classify_goal_evidence", None)
            if not callable(classifier):
                return False
            try:
                decision = classifier(now) if now is not None else classifier()
            except TypeError:
                # Test double / legacy facade without a clock parameter.
                decision = classifier()
            if decision is None or not getattr(decision, "acts", False):
                return False
            if str(getattr(decision, "outcome", "")) != OUTCOME_GOAL_BEHAVIOR:
                return False
            goal_id = (getattr(decision, "metadata", {}) or {}).get("goal_id")
            evidence_id = (getattr(decision, "metadata", {}) or {}).get("evidence_id")
            anchor = getattr(agent, "record_goal_evidence", None)
            if callable(anchor) and goal_id and evidence_id:
                # DEFERRED, not pinned here. Pinning inside the trigger used
                # to let a gate-suppressed turn consume the evidence anchor
                # without ever speaking, which permanently silenced the goal
                # (classify_goal_evidence then never matched again). Mirror
                # the explicit-reminder rule: a suppressed turn stays
                # pending and is re-detected on the next cycle.
                self._pending_goal_evidence_registry()[
                    self._goal_evidence_key(context)
                ] = (agent, goal_id, evidence_id)
            logger.info(
                "Autonomous decision: outcome={} reason={} goal_id={} "
                "evidence_id={} priority=high",
                getattr(decision, "outcome", ""),
                getattr(decision, "reason", ""),
                goal_id,
                evidence_id,
            )
            return True
        except Exception as error:
            logger.debug(
                "Goal evidence trigger unavailable: type={}", type(error).__name__
            )
            return False

    def _future_intention_trigger(self, context: ServiceContext, now=None) -> bool:
        """True when a pending reminder request is due right now.

        Reads the existing ``future_intentions`` rows (same character-state
        file as memories/goals) through the agent facade's pure ``due``
        check. No LLM, no timer, no queue. Rows are claimed just before the
        provider call and completed only after a delivered response, so a
        gate-suppressed or failed turn never drops the reminder. Fail-soft:
        any problem means "no due reminder".
        """
        try:
            agent = getattr(context, "agent_engine", None)
            probe = getattr(agent, "has_due_future_intention", None)
            if not callable(probe):
                return False
            try:
                return bool(probe(now) if now is not None else probe())
            except TypeError:
                return bool(probe())
        except Exception as error:
            logger.debug(
                "Future intention trigger unavailable: type={}",
                type(error).__name__,
            )
            return False

    def _reminder_row_retry_store(self) -> Dict[str, Dict[str, datetime]]:
        """Lazy accessor: tests construct the handler via ``__new__``."""
        store = getattr(self, "_reminder_row_retry_not_before", None)
        if store is None:
            store = {}
            self._reminder_row_retry_not_before = store
        return store

    def _reminder_retry_exclusions(
        self, client_uid: str, now: Optional[datetime] = None
    ) -> set[str]:
        """Row ids still inside their own retry window (expired entries pruned)."""
        moment = now or utcnow()
        store = self._reminder_row_retry_store()
        per_row = store.get(client_uid)
        if not per_row:
            return set()
        for row_id, retry_at in list(per_row.items()):
            if retry_at <= moment:
                per_row.pop(row_id, None)
        if not per_row:
            store.pop(client_uid, None)
        return set(per_row)

    def _reminder_retry_delay(
        self, client_uid: str, now: Optional[datetime] = None
    ) -> Optional[float]:
        """Seconds until this client's earliest per-row retry, if any."""
        moment = now or utcnow()
        per_row = self._reminder_row_retry_store().get(client_uid) or {}
        future = [
            (retry_at - moment).total_seconds()
            for retry_at in per_row.values()
            if retry_at > moment
        ]
        return min(future) if future else None

    def _defer_reminder_retries(self, client_uid: str, row_ids: List[str]) -> None:
        """Back off only the rows this attempt failed, never the whole client."""
        ids = [str(row_id) for row_id in row_ids if row_id]
        if not ids:
            return
        retry_at = utcnow() + timedelta(seconds=self.REMINDER_RETRY_DELAY_SECONDS)
        per_row = self._reminder_row_retry_store().setdefault(client_uid, {})
        for row_id in ids:
            per_row[row_id] = retry_at

    def _settle_reminder_claims(
        self,
        agent: Any,
        client_uid: str,
        claim_owner: str,
        claimed_ids: List[str],
        *,
        delivered: bool,
        reason: str,
    ) -> None:
        """Settle one dispatch attempt's reminder claims. Never raises.

        ``delivered`` means the reminder may already have reached the client:
        at least one assistant-content frame accepted by the transport, or a
        completed turn with text whose transport never refused a content
        frame (see ``_reminder_delivery_evidence``). When it is False nothing
        was sent, so the row is released for a paced retry and NO receipt is
        written -- a turn that never produced words is never recorded as
        delivered.

        The durable receipt is written BEFORE the completion write: a failed
        completion, a lease expiry or a restart then reconciles the row to
        ``done`` from the receipt instead of sending the reminder again.
        """
        if not claimed_ids:
            return
        if delivered:
            record_delivery = getattr(agent, "record_reminder_delivery", None)
            if callable(record_delivery):
                try:
                    durable = bool(record_delivery(claim_owner, claimed_ids))
                except Exception:
                    durable = False
                if not durable:
                    logger.warning(
                        "Reminder delivery receipt not durable: reason={} "
                        "count={}; a failed completion write can resend this "
                        "reminder",
                        reason,
                        len(claimed_ids),
                    )
            else:
                logger.warning(
                    "Reminder delivered without a durable receipt: reason={} "
                    "agent lacks record_reminder_delivery (count={})",
                    reason,
                    len(claimed_ids),
                )
        settle_name = (
            "complete_claimed_future_intentions"
            if delivered
            else "release_claimed_future_intentions"
        )
        settle = getattr(agent, settle_name, None)
        if callable(settle):
            try:
                settled = settle(claim_owner, claimed_ids)
                logger.info(
                    "Future intention claims settled: outcome={} reason={} count={}",
                    "completed" if delivered else "released",
                    reason,
                    int(settled or 0),
                )
            except Exception as error:
                logger.debug(
                    "Future intention settlement skipped: reason={} type={}",
                    reason,
                    type(error).__name__,
                )
        if delivered:
            self._clear_reminder_retries(client_uid, claimed_ids)
        else:
            # Released for a later retry, but only this row is backed off so
            # another due reminder can go next.
            self._defer_reminder_retries(client_uid, claimed_ids)

    @staticmethod
    def _reminder_delivery_evidence(
        probe: Optional[_ProactiveDeliveryProbe], response: str
    ) -> bool:
        """Best available evidence that a reminder may have reached the client.

        Three observable facts matter, and none of them is an ACK:

        * a content frame was accepted by the transport -> the words left this
          process, even if the turn later raised, returned "", was cancelled
          or its history write failed;
        * the turn completed with text and the transport never refused a
          content frame -> the existing delivery boundary, kept so a normal
          successful turn is not reopened for retry merely because the TTS
          sender had not flushed its last queued payload yet;
        * the turn completed with text but a content send was refused (dead
          socket) -> nothing reached the client, so the reminder must remain
          retryable instead of being completed silently.
        """
        if probe is not None and probe.delivered:
            return True
        if response and not (probe is not None and probe.refused):
            return True
        return False

    @staticmethod
    def _reminder_delivery_reason(
        probe: Optional[_ProactiveDeliveryProbe], response: str
    ) -> str:
        if probe is not None and probe.delivered:
            return "content_frame_accepted"
        if response and probe is not None and probe.refused:
            return "transport_refused_content"
        if response:
            return "turn_completed"
        return "no_response"

    async def _renew_reminder_claim(
        self,
        agent: Any,
        owner: str,
        intention_ids: List[str],
        lease_seconds: float,
        interval: float,
    ) -> None:
        """Keep this attempt's claim alive while the provider turn streams.

        Cross-process exclusivity for a reminder is its ``claim_until`` on
        disk. A turn longer than the lease would otherwise let a second server
        process (same data directory) take the still-in-flight row and deliver
        it again. Renewal stops as soon as the row is no longer ours -- done,
        released, or taken over -- so it can never resurrect a finished row.
        Fail-soft: any renewal problem ends the heartbeat and leaves the
        original lease in place.
        """
        renew = getattr(agent, "renew_claimed_future_intentions", None)
        if not callable(renew):
            return
        while True:
            await asyncio.sleep(max(0.01, float(interval)))
            try:
                renewed = renew(owner, intention_ids, int(lease_seconds))
            except TypeError:
                try:
                    renewed = renew(owner, intention_ids)
                except Exception:
                    return
            except Exception:
                return
            if not renewed:
                return

    def _clear_reminder_retries(self, client_uid: str, row_ids: List[str]) -> None:
        """Forget backoff for rows that were just claimed/completed."""
        store = self._reminder_row_retry_store()
        per_row = store.get(client_uid)
        if not per_row:
            return
        for row_id in row_ids:
            per_row.pop(str(row_id), None)
        if not per_row:
            store.pop(client_uid, None)

    def _next_reminder_due_delay(
        self,
        client_uid: str,
        context: Optional[ServiceContext],
        kind: Optional[str] = None,
    ) -> Optional[float]:
        """Seconds until the next due row that is not in per-row backoff."""
        agent = getattr(context, "agent_engine", None) if context else None
        next_due = getattr(agent, "next_future_intention_due", None)
        if not callable(next_due):
            return None
        excluded_ids = self._reminder_retry_exclusions(client_uid)
        try:
            stamp = next_due(utcnow(), exclude_ids=excluded_ids, kind=kind)
        except TypeError:
            try:
                stamp = next_due(utcnow(), exclude_ids=excluded_ids)
            except TypeError:
                try:
                    stamp = next_due(utcnow())
                except Exception:
                    return None
        except Exception:
            return None
        if stamp is None:
            return None
        try:
            return max(0.0, (stamp - utcnow()).total_seconds())
        except Exception:
            return None

    def _due_reminder_lane(self, context: ServiceContext, now=None) -> bool:
        """True when a due row is a user-scheduled REMINDER.

        Deliberately narrower than ``_future_intention_trigger`` (which also
        sees due future plans): only reminders are exempt from the spontaneous
        pacing rules. Fail-soft: any problem means "no lane".
        """
        try:
            agent = getattr(context, "agent_engine", None)
            probe = getattr(agent, "has_due_reminder", None)
            if not callable(probe):
                return False
            try:
                return bool(probe(now) if now is not None else probe())
            except TypeError:
                return bool(probe())
        except Exception as error:
            logger.debug(
                "Due reminder lane unavailable: type={}", type(error).__name__
            )
            return False

    def _proactive_sleep_seconds(
        self,
        client_uid: str,
        state: ProactiveRuntimeState,
        machine: ProactiveStateMachine,
        context: Optional[ServiceContext],
    ) -> float:
        """Seconds until the next idle tick OR the next reminder due time.

        Bounded by ``REMINDER_WAKE_CAP_SECONDS`` so a clock change or a very
        distant due time can never strand the loop for hours. Cheap: one pure
        read of the in-memory character state.
        """
        wait = float(machine.seconds_until_eligible(state))
        next_due_delay = self._next_reminder_due_delay(client_uid, context)
        if next_due_delay is not None:
            wait = min(wait, next_due_delay)
        retry_delay = self._reminder_retry_delay(client_uid)
        if retry_delay is not None:
            # If every due row is in its own retry window, wake for the
            # earliest one; if another row is due sooner, the next_due value
            # above already keeps the wait shorter.
            wait = min(wait, max(0.0, retry_delay))
        return max(0.0, min(wait, self.REMINDER_WAKE_CAP_SECONDS))

    def _proactive_trigger(
        self,
        context: ServiceContext,
        signals: ProactiveIntentSignals,
        budget: ProactiveBudgetState,
        now=None,
    ):
        """Deterministic trigger priority. Never calls a model."""
        return classify_trigger(
            user_question_pending=bool(
                getattr(signals, "user_question_pending", False)
            ),
            unfinished_topic=bool(getattr(signals, "unfinished_topic", False)),
            has_useful_memory=bool(getattr(signals, "has_useful_memory", False)),
            memory_relevance_score=float(
                getattr(signals, "memory_relevance_score", 0.0) or 0.0
            ),
            meaningful_life_event=self._meaningful_life_event(
                context, budget.last_proactive_at
            ),
            goal_evidence=self._goal_evidence_trigger(context, now=now),
            explicit_reminder=self._future_intention_trigger(context, now=now),
        )

    async def _record_user_activity(self, client_uid: str) -> None:
        """Reset idle/backoff state and give user input priority over a timer."""
        context = self.client_contexts.get(client_uid)
        history_uid = context.history_uid if context else None
        machine = self._proactive_machines.get(client_uid)
        state = (
            self._proactive_states.get(client_uid, {}).get(history_uid)
            if history_uid
            else None
        )
        if machine and state:
            generation_was_in_progress = state.proactive_generation_in_progress
            machine.record_user_activity(state)
            state.proactive_generation_in_progress = generation_was_in_progress
        # Proactive V2: a user reply always clears the unanswered/dormant
        # pressure, and the reset is persisted so a reconnect cannot restore
        # a stale "unanswered" verdict.
        try:
            agent = getattr(context, "agent_engine", None) if context else None
            conf_uid = getattr(agent, "_character_conf_uid", None)
            if conf_uid:
                record_proactive_answered(self._budget_state(client_uid, conf_uid))
                self._persist_budget(client_uid, conf_uid)
        except Exception as error:
            logger.debug(
                "Proactive budget reset on user activity skipped: type={}",
                type(error).__name__,
            )

        task = self._proactive_timer_tasks.pop(client_uid, None)
        if task and not task.done() and task is not asyncio.current_task():
            # Before generation begins, cancellation is immediate.  Once the
            # provider/TTS turn has started, wait for that single turn instead
            # of overlapping two LLM streams on the same session agent.
            if state and state.proactive_generation_in_progress:
                try:
                    await asyncio.shield(task)
                except Exception:
                    pass
            else:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        # Wake the independent reminder scheduler to immediately account for any new intentions
        self._wake_reminder_scheduler(client_uid)

    def _proactive_conditions_allow(
        self,
        client_uid: str,
        history_uid: str,
    ) -> bool:
        context = self.client_contexts.get(client_uid)
        websocket = self.client_connections.get(client_uid)
        if (
            not context
            or not websocket
            or context.history_uid != history_uid
            or client_uid in self._proactive_maintenance
        ):
            return False
        group = self.chat_group_manager.get_client_group(client_uid)
        return not group or len(group.members) <= 1

    @staticmethod
    def _proactive_intent_signals(
        context: ServiceContext,
        state: ProactiveRuntimeState,
    ) -> ProactiveIntentSignals:
        """Derive rich heuristic signals from existing state (no LLM calls)."""
        agent = getattr(context, "agent_engine", None)
        history = list(getattr(agent, "_memory", None) or [])

        memory_texts = []
        list_memories = getattr(agent, "list_character_memories", None)
        if callable(list_memories):
            try:
                memory_texts = [
                    str(item.get("text", "")).strip()
                    for item in (list_memories() or [])
                    if isinstance(item, dict) and str(item.get("text", "")).strip()
                ]
            except Exception:
                memory_texts = []

        # Existing relationship state only; weak modifier (rank/3).
        relationship_familiarity = 0.0
        rank = {"stranger": 0, "familiar": 1, "close": 2, "dating": 3}.get(
            str(getattr(agent, "relationship_status", "") or "")
        )
        if rank is not None:
            relationship_familiarity = rank / 3.0

        return compute_intent_signals(
            history,
            memory_texts,
            consecutive_ignored_proactive=state.consecutive_ignored_proactive,
            recent_proactive_intents=tuple(state.recent_proactive_intents),
            recent_proactive_topic_signatures=tuple(
                tuple(signature)
                for signature in state.recent_proactive_topic_signatures
            ),
            relationship_familiarity=relationship_familiarity,
        )

    @staticmethod
    def _proactive_context_from_heuristic_decision(
        decision,
        state: ProactiveRuntimeState,
        signals: ProactiveIntentSignals,
    ) -> ProactiveIntentContext:
        """Build the preserved Heuristics v2 prompt hints for one turn."""
        return ProactiveIntentContext(
            intent=decision.intent or ProactiveIntent.CASUAL_OBSERVATION,
            strategy=decision.strategy,
            user_has_replied_since_last_proactive=(
                state.consecutive_ignored_proactive == 0
            ),
            consecutive_ignored=max(0, state.consecutive_ignored_proactive),
            recent_silence_acknowledgment=(
                ProactiveIntent.REACT_TO_SILENCE in state.recent_proactive_intents
            ),
            topic_continuity_band=band_for(signals.topic_continuity_score, 0.35, 0.6),
            topic_staleness_band=band_for(signals.topic_staleness_score, 0.4, 0.7),
            user_engagement_band=band_for(signals.recent_user_engagement, 0.4, 0.7),
            dominant_topic_keywords=signals.dominant_recent_topic,
            avoid_recent_topics=tuple(
                tuple(signature)
                for signature in state.recent_proactive_topic_signatures[-3:]
            ),
        )

    async def _run_reminder_scheduler(
        self,
        client_uid: str,
        history_uid: str,
    ) -> None:
        """Independent high-priority scheduler for scheduled reminders.

        Runs completely decoupled from ProactiveStateMachine and idle intervals.
        Executes immediately when due_at arrives without waiting for idle rolls or gate checks.
        """
        current_task = asyncio.current_task()
        logger.info(
            "Independent reminder scheduler active: client_uid={} history_uid={}",
            client_uid,
            history_uid,
        )
        try:
            while self._reminder_conditions_allow(client_uid, history_uid):
                wakeup_event = self._reminder_wakeup_events.get(client_uid)
                if wakeup_event is not None:
                    wakeup_event.clear()

                context = self.client_contexts.get(client_uid)
                if not context:
                    await asyncio.sleep(1.0)
                    continue

                delay = self._next_reminder_due_delay(
                    client_uid, context, kind="reminder"
                )
                if delay is None:
                    if wakeup_event is not None:
                        try:
                            await asyncio.wait_for(wakeup_event.wait(), timeout=5.0)
                        except asyncio.TimeoutError:
                            pass
                    else:
                        await asyncio.sleep(5.0)
                    continue

                if delay > 0.05:
                    sleep_time = min(delay, 5.0)
                    if wakeup_event is not None:
                        try:
                            await asyncio.wait_for(wakeup_event.wait(), timeout=sleep_time)
                        except asyncio.TimeoutError:
                            pass
                    else:
                        await asyncio.sleep(sleep_time)
                    continue

                # Reminder is DUE (delay <= 0.05)!
                active = self.current_conversation_tasks.get(client_uid)
                if active and not active.done() and active is not current_task:
                    try:
                        await asyncio.shield(active)
                    except Exception:
                        pass
                    if not self._reminder_conditions_allow(client_uid, history_uid):
                        return

                claim_owner = process_claim_owner(
                    f"reminder:{client_uid}:{uuid.uuid4().hex}"
                )
                agent = getattr(context, "agent_engine", None)
                claim = getattr(agent, "claim_due_future_intentions", None)
                excluded_ids = self._reminder_retry_exclusions(client_uid)
                claimed_reminders: List[Dict[str, Any]] = []
                if callable(claim):
                    try:
                        try:
                            claimed_reminders = claim(
                                claim_owner,
                                utcnow(),
                                lease_seconds=self.REMINDER_CLAIM_LEASE_SECONDS,
                                exclude_ids=excluded_ids,
                                kind="reminder",
                            )
                        except TypeError:
                            try:
                                claimed_reminders = claim(
                                    claim_owner,
                                    utcnow(),
                                    lease_seconds=self.REMINDER_CLAIM_LEASE_SECONDS,
                                    exclude_ids=excluded_ids,
                                )
                            except TypeError:
                                claimed_reminders = claim(claim_owner, utcnow())
                    except Exception as error:
                        logger.debug(
                            "Reminder claim error in independent scheduler: type={}",
                            type(error).__name__,
                        )
                        claimed_reminders = []

                if not claimed_reminders:
                    await asyncio.sleep(0.5)
                    continue

                claimed_ids = [
                    str(row.get("id", ""))
                    for row in claimed_reminders
                    if row.get("id")
                ]
                self._clear_reminder_retries(client_uid, claimed_ids)

                due_reminder_texts = [
                    str(row.get("delivery_text") or row.get("text", "")).strip()
                    for row in claimed_reminders
                    if (row.get("kind") or "reminder") == "reminder"
                ]
                due_reminder_texts = [t for t in due_reminder_texts if t]
                if not due_reminder_texts:
                    self._settle_reminder_claims(
                        agent,
                        client_uid,
                        claim_owner,
                        claimed_ids,
                        delivered=True,
                        reason="empty_payload",
                    )
                    continue

                websocket = self.client_connections.get(client_uid)
                if not websocket:
                    self._settle_reminder_claims(
                        agent,
                        client_uid,
                        claim_owner,
                        claimed_ids,
                        delivered=False,
                        reason="websocket_disconnected",
                    )
                    return

                logger.info(
                    "Executing independent scheduled reminder: client_uid={} count={} texts={}",
                    client_uid,
                    len(claimed_ids),
                    due_reminder_texts,
                )

                heartbeat = asyncio.create_task(
                    self._renew_reminder_claim(
                        agent,
                        claim_owner,
                        claimed_ids,
                        self.REMINDER_CLAIM_LEASE_SECONDS,
                        self.REMINDER_CLAIM_RENEW_SECONDS,
                    )
                )

                delivery_probe = _ProactiveDeliveryProbe(websocket.send_text)
                self.current_conversation_tasks[client_uid] = current_task
                claims_settled = False
                try:
                    response = await process_single_conversation(
                        context=context,
                        websocket_send=delivery_probe,
                        client_uid=client_uid,
                        user_input="",
                        images=None,
                        session_emoji=str(np.random.choice(EMOJI_LIST)),
                        metadata={
                            "request_origin": "reminder",
                            "proactive_due_reminders": due_reminder_texts,
                        },
                    )
                    delivered = self._reminder_delivery_evidence(delivery_probe, response)
                    reason = self._reminder_delivery_reason(delivery_probe, response)
                    self._settle_reminder_claims(
                        agent,
                        client_uid,
                        claim_owner,
                        claimed_ids,
                        delivered=delivered,
                        reason=reason,
                    )
                    claims_settled = True
                    logger.info(
                        "Independent reminder settled: count={} delivered={} reason={}",
                        len(claimed_ids),
                        delivered,
                        reason,
                    )
                finally:
                    heartbeat.cancel()
                    if self.current_conversation_tasks.get(client_uid) is current_task:
                        self.current_conversation_tasks.pop(client_uid, None)
                    if not claims_settled and claimed_ids:
                        delivered = self._reminder_delivery_evidence(
                            delivery_probe, ""
                        )
                        self._settle_reminder_claims(
                            agent,
                            client_uid,
                            claim_owner,
                            claimed_ids,
                            delivered=delivered,
                            reason="cancelled_before_delivery",
                        )
                await asyncio.sleep(0.5)
        except asyncio.CancelledError:
            pass
        except Exception as error:
            logger.exception(
                "Reminder scheduler error: type={} error={}",
                type(error).__name__,
                error,
            )
        finally:
            if self._reminder_scheduler_tasks.get(client_uid) is current_task:
                self._reminder_scheduler_tasks.pop(client_uid, None)
            self._reminder_wakeup_events.pop(client_uid, None)

    async def _run_proactive_timer(
        self,
        client_uid: str,
        history_uid: str,
        state: ProactiveRuntimeState,
        machine: ProactiveStateMachine,
    ) -> None:
        """Sleep until randomized eligibility, then generate at most one turn."""
        current_task = asyncio.current_task()
        # Reminder dispatch bookkeeping lives across the whole attempt so a
        # failure path can settle (complete or release) the same claim.
        claim_owner = ""
        claimed_reminders: List[Dict[str, Any]] = []
        claimed_ids: List[str] = []
        agent = None
        # What actually left this process for the attempt in flight, and
        # whether its claims were already settled (so a late exception cannot
        # settle the same claim twice).
        delivery_probe: Optional[_ProactiveDeliveryProbe] = None
        claims_settled = False
        try:
            while self._proactive_conditions_allow(client_uid, history_uid):
                claim_owner = ""
                claimed_reminders = []
                claimed_ids = []
                agent = None
                delivery_probe = None
                claims_settled = False
                context = self.client_contexts.get(client_uid)
                # Sleep until whichever comes first: the idle eligibility tick
                # or the next reminder's due time. A due reminder must not wait
                # for an unrelated 45-90s idle roll.
                await asyncio.sleep(
                    self._proactive_sleep_seconds(client_uid, state, machine, context)
                )
                if not self._proactive_conditions_allow(client_uid, history_uid):
                    return

                active = self.current_conversation_tasks.get(client_uid)
                if active and not active.done() and active is not current_task:
                    try:
                        await asyncio.shield(active)
                    except Exception:
                        pass
                    if not self._proactive_conditions_allow(client_uid, history_uid):
                        return
                    # Do not speak immediately after a long response/TTS turn.
                    machine.record_user_activity(state)
                    continue

                context = context or self.client_contexts[client_uid]
                due_reminder = self._due_reminder_lane(context, now=utcnow())
                if self._has_active_reminder_scheduler(client_uid):
                    # Dedicated independent reminder scheduler is active: yield so it
                    # handles the reminder immediately without idle-window delays.
                    if due_reminder:
                        await asyncio.sleep(1.0)
                        continue
                    elif not machine.is_eligible(state):
                        await asyncio.sleep(
                            min(5.0, max(0.5, machine.seconds_until_eligible(state)))
                        )
                        continue
                else:
                    # Legacy fallback when no dedicated scheduler task is running (e.g. isolated tests):
                    if not due_reminder and not machine.is_eligible(state):
                        await asyncio.sleep(
                            min(5.0, max(0.5, machine.seconds_until_eligible(state)))
                        )
                        continue

                websocket = self.client_connections[client_uid]

                # ---- Proactive V2 deterministic gate -------------------
                # Runs BEFORE the in-flight lock and BEFORE any provider
                # call: a suppressed turn must never reach the LLM. Signals
                # and trigger priority are local computations; there is no
                # model call anywhere in this block.
                conf_uid = getattr(
                    getattr(context, "agent_engine", None), "_character_conf_uid", None
                )
                budget = self._budget_state(client_uid, conf_uid)
                gate_signals = self._proactive_intent_signals(context, state)
                trigger = self._proactive_trigger(context, gate_signals, budget)
                gate_config = getattr(
                    self, "_proactive_gate_config", ProactiveGateConfig()
                )
                decision_gate = evaluate_gate(
                    budget,
                    gate_config,
                    trigger,
                    now=utcnow(),
                    tz=getattr(self, "_user_timezone_for_client", None)
                    or getattr(context, "user_timezone", None),
                    connection_valid=True,
                    generation_in_progress=False,
                    reminder_due=due_reminder,
                )
                if not decision_gate.allowed:
                    logger.debug(
                        "Proactive suppressed: reason={} priority={} daily_remaining={}",
                        decision_gate.reason,
                        decision_gate.priority,
                        decision_gate.daily_remaining,
                    )
                    # Keep any deferred goal-evidence anchor unconsumed so
                    # the goal survives this suppressed cycle.
                    self._discard_pending_goal_evidence(context)
                    self._persist_budget(client_uid, conf_uid)
                    # Wait out the current window instead of spinning.
                    await asyncio.sleep(
                        min(60.0, max(5.0, machine.seconds_until_eligible(state)))
                    )
                    continue
                # ------------------------------------------------------

                revision = state.activity_revision
                state.proactive_generation_in_progress = True
                self.current_conversation_tasks[client_uid] = current_task
                # Yield once before any conversation/provider work.  A user
                # input arriving on the same event-loop turn increments the
                # revision and wins without starting proactive generation.
                await asyncio.sleep(0)
                if revision != state.activity_revision:
                    state.proactive_generation_in_progress = False
                    return
                # Claim due reminders BEFORE the provider call. The row stays
                # pending (so its text is in the prompt) and carries
                # owner+lease (so only one connection can deliver it). A
                # concurrent attempt gets nothing and never calls the model.
                if str(getattr(trigger, "reason", "")) == "explicit_reminder":
                    if self._has_active_reminder_scheduler(client_uid):
                        state.proactive_generation_in_progress = False
                        await asyncio.sleep(1.0)
                        continue
                    else:
                        # Legacy fallback when no dedicated scheduler task is running:
                        claim_owner = process_claim_owner(
                            f"{client_uid}:{uuid.uuid4().hex}"
                        )
                        agent = getattr(context, "agent_engine", None)
                        claim = getattr(agent, "claim_due_future_intentions", None)
                        excluded_ids = self._reminder_retry_exclusions(client_uid)
                        if callable(claim):
                            try:
                                try:
                                    claimed_reminders = claim(
                                        claim_owner,
                                        utcnow(),
                                        lease_seconds=self.REMINDER_CLAIM_LEASE_SECONDS,
                                        exclude_ids=excluded_ids,
                                    )
                                except TypeError:
                                    try:
                                        claimed_reminders = claim(claim_owner, utcnow())
                                    except TypeError:
                                        claimed_reminders = claim(claim_owner)
                            except Exception as error:
                                logger.debug(
                                    "Future intention claim skipped: type={}",
                                    type(error).__name__,
                                )
                                claimed_reminders = []
                        else:
                            claimed_reminders = []
                        if not claimed_reminders:
                            state.proactive_generation_in_progress = False
                            retry_delay = self._reminder_retry_delay(client_uid)
                            next_due_delay = self._next_reminder_due_delay(
                                client_uid, context
                            )
                            sleep_for = None
                            if retry_delay is not None:
                                sleep_for = max(0.05, retry_delay)
                            if next_due_delay is not None:
                                due_wait = (
                                    max(0.05, next_due_delay)
                                    if next_due_delay > 0
                                    else 5.0
                                )
                                sleep_for = (
                                    due_wait
                                    if sleep_for is None
                                    else min(sleep_for, due_wait)
                                )
                            if sleep_for is not None:
                                await asyncio.sleep(min(60.0, sleep_for))
                            else:
                                await asyncio.sleep(
                                    min(
                                        60.0,
                                        max(5.0, machine.seconds_until_eligible(state)),
                                    )
                                )
                            continue
                        claimed_ids = [
                            str(row.get("id", ""))
                            for row in claimed_reminders
                            if row.get("id")
                        ]
                        self._clear_reminder_retries(client_uid, claimed_ids)
                if due_reminder:
                    # User obligation lane: count the call, but never raise the
                    # unanswered/backoff pressure that paces spontaneous talk.
                    record_reminder_dispatch(
                        budget,
                        gate_config,
                        now=utcnow(),
                        tz=getattr(context, "user_timezone", None),
                    )
                else:
                    record_proactive_dispatch(
                        budget,
                        gate_config,
                        trigger,
                        now=utcnow(),
                        tz=getattr(context, "user_timezone", None),
                    )
                self._persist_budget(client_uid, conf_uid)
                # The turn is genuinely dispatched, so a deferred goal
                # evidence anchor is consumed exactly once here.
                self._consume_pending_goal_evidence(context)
                # The reminder stays pending until this turn proves delivery;
                # see the completion/release settlement after generation.
                logger.info(
                    "Proactive chat generation started: request_origin=proactive, "
                    "ignored_count={} priority={} trigger={} "
                    "daily_used={}/{}",
                    state.consecutive_ignored_proactive,
                    trigger.priority,
                    trigger.reason,
                    budget.daily_request_count,
                    gate_config.proactive_daily_hard_limit,
                )
                followup_context = machine.proactive_followup_context(state)
                # Reuse the signals the gate already computed: identical input,
                # one computation, no extra cost.
                signals = gate_signals
                forced_ignored_question = (
                    followup_context.previous_proactive_ignored
                    and followup_context.previous_proactive_expected_response
                )
                if (
                    machine.config.intent_strategy == ProactiveIntentStrategy.HEURISTIC
                    and not forced_ignored_question
                ):
                    signals = self._proactive_intent_signals(context, state)
                decision = resolve_proactive_intent_decision(
                    followup_context, state, machine, signals
                )
                # Typed Autonomous Decision Layer record (observation only:
                # the existing machine decision above stays authoritative).
                _log_typed_proactive_decision(machine, state, decision)
                if decision.strategy == ProactiveTurnStrategy.SEMANTIC_AUTO:
                    try:
                        intent_context = build_semantic_proactive_context(state)
                    except Exception as error:
                        logger.warning(
                            "Semantic proactive context unavailable; using "
                            "Heuristics v2 fallback: error_type={}",
                            type(error).__name__,
                        )
                        signals = self._proactive_intent_signals(context, state)
                        decision = resolve_proactive_intent_decision(
                            followup_context,
                            state,
                            machine,
                            signals,
                            strategy=ProactiveIntentStrategy.HEURISTIC,
                            fallback_reason="semantic_context_construction_failed",
                        )
                        intent_context = (
                            self._proactive_context_from_heuristic_decision(
                                decision, state, signals
                            )
                        )
                elif decision.strategy == ProactiveTurnStrategy.HEURISTIC:
                    intent_context = self._proactive_context_from_heuristic_decision(
                        decision, state, signals
                    )
                else:
                    # Deterministic ignored-question priority.  The follow-up
                    # block carries the substantive instruction.
                    intent_context = self._proactive_context_from_heuristic_decision(
                        decision, state, signals
                    )

                if decision.strategy == ProactiveTurnStrategy.SEMANTIC_AUTO:
                    logger.info(
                        "[PROACTIVE INTENT] strategy=semantic_auto forced=false"
                    )
                elif decision.strategy == ProactiveTurnStrategy.FORCED_IGNORED_QUESTION:
                    logger.info(
                        "[PROACTIVE INTENT] "
                        "strategy=forced_ignored_question forced=true"
                    )
                else:
                    logger.info(
                        "[PROACTIVE INTENT] strategy={} intent={} reason={}",
                        decision.strategy,
                        decision.intent,
                        decision.reason,
                    )
                # Only REMINDER rows are delivered as scheduled reminders. A
                # due future plan may be claimed so it is consumed exactly
                # once, but it must never be presented to the model as text to
                # say "right now" -- that would turn the user's own plan into
                # a reminder Mili claims to have scheduled.
                due_reminder_texts = [
                    str(row.get("delivery_text") or row.get("text", "")).strip()
                    for row in claimed_reminders
                    if (row.get("kind") or "reminder") == "reminder"
                ]
                due_reminder_texts = [text for text in due_reminder_texts if text]
                # Cross-process exclusivity comes from the on-disk lease, not
                # from this process's lock, so renew it for as long as the
                # turn is actually running.
                heartbeat = None
                if claimed_ids:
                    heartbeat = asyncio.create_task(
                        self._renew_reminder_claim(
                            agent,
                            claim_owner,
                            claimed_ids,
                            self.REMINDER_CLAIM_LEASE_SECONDS,
                            self.REMINDER_CLAIM_RENEW_SECONDS,
                        )
                    )
                    heartbeat.add_done_callback(
                        lambda task: task.cancelled() or task.exception()
                    )
                # Wrap this turn's transport call so a cancel that lands after
                # the reminder frames went out is not mistaken for "nothing
                # was delivered". Only content frames count (see the probe).
                delivery_probe = _ProactiveDeliveryProbe(websocket.send_text)
                try:
                    response = await process_single_conversation(
                        context=context,
                        websocket_send=delivery_probe,
                        client_uid=client_uid,
                        user_input="",
                        images=None,
                        session_emoji=str(np.random.choice(EMOJI_LIST)),
                        metadata={
                            "request_origin": "proactive",
                            "proactive_followup": followup_context.as_dict(),
                            "proactive_intent": intent_context.as_dict(),
                            "proactive_due_reminders": due_reminder_texts,
                        },
                    )
                finally:
                    if heartbeat is not None:
                        heartbeat.cancel()
                state.proactive_generation_in_progress = False
                # Settle from delivery evidence, never from the provider's own
                # verdict: a typed provider error, a swallowed TTS failure or
                # a provider exception can empty the response string (or leave
                # it intact) after sentences already reached the transport,
                # and the transport can also refuse every frame while the
                # turn still returns text. See ``_reminder_delivery_evidence``.
                self._settle_reminder_claims(
                    agent,
                    client_uid,
                    claim_owner,
                    claimed_ids,
                    delivered=self._reminder_delivery_evidence(
                        delivery_probe, response
                    ),
                    reason=self._reminder_delivery_reason(delivery_probe, response),
                )
                claims_settled = True
                if response and revision == state.activity_revision:
                    machine.record_proactive_sent(
                        state,
                        response_text=response,
                        intent=decision.intent,
                        count_as_ignored=not due_reminder,
                    )
                elif revision != state.activity_revision:
                    # User activity arrived after generation had meaningfully
                    # started.  End this scheduler so the user handler can
                    # install a fresh timer after starting the reply turn.
                    return
                else:
                    # Empty/cancelled work or user activity gets a fresh idle
                    # period and never increments the ignored counter.
                    machine.record_user_activity(state)
                    # Proactive V2: a suppressed/undelivered proactive turn
                    # still costs nothing from the budget, but it must widen
                    # the gap so a silent backend cannot keep firing.
                    try:
                        record_suppressed(
                            budget,
                            gate_config,
                            now=utcnow(),
                            tz=getattr(context, "user_timezone", None),
                        )
                        self._persist_budget(client_uid, conf_uid)
                    except Exception as error:
                        logger.debug(
                            "Suppressed proactive accounting skipped: type={}",
                            type(error).__name__,
                        )
        except asyncio.CancelledError:
            state.proactive_generation_in_progress = False
            # A cancel is not automatically "nothing was delivered": a user
            # interrupt (``_handle_interrupt`` -> ``task.cancel()``) can stop
            # the turn AFTER the reminder frames already went out. Settle from
            # the observed transport handoff so a message the user may have
            # seen is not repeated, while a cancel before the first content
            # frame still releases the row for a later retry.
            if agent is not None and claimed_ids and not claims_settled:
                self._settle_reminder_claims(
                    agent,
                    client_uid,
                    claim_owner,
                    claimed_ids,
                    delivered=bool(delivery_probe and delivery_probe.delivered),
                    reason=(
                        "cancelled_after_delivery"
                        if delivery_probe and delivery_probe.delivered
                        else "cancelled_before_delivery"
                    ),
                )
                claims_settled = True
            raise
        except Exception as error:
            state.proactive_generation_in_progress = False
            # An exception is NOT automatically "nothing was delivered": the
            # turn raises AFTER its sentences may already have been handed to
            # the transport (e.g. the AI-history write or turn finalisation
            # failing after the reply was spoken). Settle from the same
            # evidence as a cancel: anything already accepted by the transport
            # must not be resent, while a failure before the first content
            # frame keeps the row retryable.
            if agent is not None and claimed_ids and not claims_settled:
                failed_after_delivery = bool(
                    delivery_probe and delivery_probe.delivered
                )
                self._settle_reminder_claims(
                    agent,
                    client_uid,
                    claim_owner,
                    claimed_ids,
                    delivered=failed_after_delivery,
                    reason=(
                        "failed_after_delivery"
                        if failed_after_delivery
                        else "failed_before_delivery"
                    ),
                )
                claims_settled = True
            logger.warning(
                "Proactive generation failed safely: type={}",
                type(error).__name__,
            )
        finally:
            if self.current_conversation_tasks.get(client_uid) is current_task:
                self.current_conversation_tasks.pop(client_uid, None)
            if self._proactive_timer_tasks.get(client_uid) is current_task:
                self._proactive_timer_tasks.pop(client_uid, None)

    def _init_message_handlers(self) -> Dict[str, Callable]:
        """Initialize message type to handler mapping"""
        return {
            "add-client-to-group": self._handle_group_operation,
            "remove-client-from-group": self._handle_group_operation,
            "request-group-info": self._handle_group_info,
            "fetch-history-list": self._handle_history_list_request,
            "fetch-and-set-history": self._handle_fetch_history,
            "create-new-history": self._handle_create_history,
            "delete-history": self._handle_delete_history,
            "reset-relationship": self._handle_reset_relationship,
            "compact-conversation": self._handle_compact_conversation,
            "rename-history": self._handle_rename_history,
            "fetch-character-memory": self._handle_fetch_character_memory,
            "delete-character-memory": self._handle_delete_character_memory,
            "reset-character-memory": self._handle_reset_character_memory,
            "reset-character-state": self._handle_reset_character_state,
            "fetch-memory-overview": self._handle_fetch_memory_overview,
            "search-episodic-events": self._handle_search_episodic_events,
            "delete-episodic-event": self._handle_delete_episodic_event,
            "delete-interaction-preference": (
                self._handle_delete_interaction_preference
            ),
            "cancel-future-intention": self._handle_cancel_future_intention,
            "fetch-attachment-memories": self._handle_fetch_attachment_memories,
            "delete-attachment-memory": self._handle_delete_attachment_memory,
            "clear-attachment-memories": self._handle_clear_attachment_memories,
            "interrupt-signal": self._handle_interrupt,
            "message-ack": self._handle_message_ack,
            "client-hello": self._handle_client_hello,
            "mic-audio-data": self._handle_audio_data,
            "mic-audio-end": self._handle_conversation_trigger,
            "raw-audio-data": self._handle_raw_audio_data,
            "text-input": self._handle_conversation_trigger,
            "ai-speak-signal": self._handle_conversation_trigger,
            "fetch-configs": self._handle_fetch_configs,
            "switch-config": self._handle_config_switch,
            "fetch-backgrounds": self._handle_fetch_backgrounds,
            "audio-play-start": self._handle_audio_play_start,
            "voice-output-toggle": self._handle_voice_output_toggle,
            "request-init-config": self._handle_init_config_request,
            "heartbeat": self._handle_heartbeat,
            "fetch-world-state": self._handle_fetch_world_state,
        }

    async def handle_new_connection(
        self, websocket: WebSocket, client_uid: str
    ) -> None:
        """
        Handle new WebSocket connection setup

        Args:
            websocket: The WebSocket connection
            client_uid: Unique identifier for the client

        Raises:
            Exception: If initialization fails
        """
        try:
            # Serialize all sends on this connection (see create_locked_send_text
            # for the race this prevents). Shadowing the instance method keeps
            # every later ``websocket.send_text(...)`` call -- including the one
            # passed into the service context -- behind the same lock.
            websocket.send_text = create_locked_send_text(websocket)

            session_service_context = await self._init_service_context(
                websocket.send_text, client_uid
            )

            await self._store_client_data(
                websocket, client_uid, session_service_context
            )

            await self._send_initial_messages(
                websocket, client_uid, session_service_context
            )

            logger.info(f"Connection established for client {client_uid}")

        except WebSocketDisconnect:
            logger.info(
                f"Client {client_uid} disconnected during connection initialization"
            )
            await self._cleanup_failed_connection(client_uid)
            raise
        except Exception as e:
            logger.exception(
                f"Failed to initialize connection for client {client_uid}: {e}"
            )
            await self._cleanup_failed_connection(client_uid)
            raise

    async def _store_client_data(
        self,
        websocket: WebSocket,
        client_uid: str,
        session_service_context: ServiceContext,
    ):
        """Store client data and initialize group status"""
        self.client_connections[client_uid] = websocket
        self.client_contexts[client_uid] = session_service_context
        self.received_data_buffers[client_uid] = np.array([])

        self.chat_group_manager.client_group_map[client_uid] = ""
        await self.send_group_update(websocket, client_uid)

    async def _send_initial_messages(
        self,
        websocket: WebSocket,
        client_uid: str,
        session_service_context: ServiceContext,
    ):
        """Send initial connection messages to the client"""
        await websocket.send_text(
            json.dumps({"type": "full-text", "text": "Connection established"})
        )

        await websocket.send_text(
            json.dumps(
                {
                    "type": "set-model-and-conf",
                    "model_info": session_service_context.live2d_model.model_info if session_service_context.live2d_model else {},
                    "conf_name": session_service_context.character_config.conf_name,
                    "conf_uid": session_service_context.character_config.conf_uid,
                    "client_uid": client_uid,
                }
            )
        )

        # Send initial group status
        await self.send_group_update(websocket, client_uid)

        # Start microphone
        await websocket.send_text(json.dumps({"type": "control", "text": "start-mic"}))

        # Send initial voice output state confirmation
        await websocket.send_text(
            json.dumps(
                {
                    "type": "voice-output-state",
                    "enabled": session_service_context.voice_output_enabled,
                }
            )
        )

    async def _init_service_context(
        self, send_text: Callable, client_uid: str
    ) -> ServiceContext:
        """Initialize service context for a new session by cloning the default context"""
        session_service_context = ServiceContext()
        await session_service_context.load_cache(
            config=self.default_context_cache.config.model_copy(deep=True),
            system_config=self.default_context_cache.system_config.model_copy(
                deep=True
            ),
            character_config=self.default_context_cache.character_config.model_copy(
                deep=True
            ),
            live2d_model=self.default_context_cache.live2d_model,
            asr_engine=self.default_context_cache.asr_engine,
            tts_engine=self.default_context_cache.tts_engine,
            vad_engine=self.default_context_cache.vad_engine,
            translate_engine=self.default_context_cache.translate_engine,
            mcp_server_registery=self.default_context_cache.mcp_server_registery,
            tool_adapter=self.default_context_cache.tool_adapter,
            send_text=send_text,
            client_uid=client_uid,
        )
        conf_uid = (
            session_service_context.character_config.conf_uid
            if session_service_context.character_config
            else "default"
        )
        session_service_context.voice_output_enabled = (
            get_character_voice_output_enabled(conf_uid, default=True)
        )
        return session_service_context

    async def handle_websocket_communication(
        self, websocket: WebSocket, client_uid: str
    ) -> None:
        """
        Handle ongoing WebSocket communication

        Args:
            websocket: The WebSocket connection
            client_uid: Unique identifier for the client
        """
        try:
            while True:
                try:
                    data = await websocket.receive_json()
                    message_handler.handle_message(client_uid, data)
                    await self._route_message(websocket, client_uid, data)
                except WebSocketDisconnect:
                    raise
                except json.JSONDecodeError:
                    logger.error("Invalid JSON received")
                    continue
                except Exception as e:
                    logger.error(f"Error processing message: {e}")
                    await websocket.send_text(
                        json.dumps({"type": "error", "message": str(e)})
                    )
                    continue

        except WebSocketDisconnect:
            logger.info(f"Client {client_uid} disconnected")
            raise
        except Exception as e:
            logger.error(f"Fatal error in WebSocket communication: {e}")
            raise

    async def _route_message(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """
        Route incoming message to appropriate handler

        Args:
            websocket: The WebSocket connection
            client_uid: Client identifier
            data: Message data
        """
        msg_type = data.get("type")
        if not msg_type:
            logger.warning("Message received without type")
            return

        handler = self._message_handlers.get(msg_type)
        if handler:
            await handler(websocket, client_uid, data)
        else:
            if msg_type != "frontend-playback-complete":
                logger.warning(f"Unknown message type: {msg_type}")

    async def _handle_group_operation(
        self, websocket: WebSocket, client_uid: str, data: dict
    ) -> None:
        """Handle group-related operations"""
        operation = data.get("type")
        target_uid = data.get(
            "invitee_uid" if operation == "add-client-to-group" else "target_uid"
        )

        await self._cancel_proactive_timer(client_uid)
        await handle_group_operation(
            operation=operation,
            client_uid=client_uid,
            target_uid=target_uid,
            chat_group_manager=self.chat_group_manager,
            client_connections=self.client_connections,
            send_group_update=self.send_group_update,
        )
        context = self.client_contexts.get(client_uid)
        group = self.chat_group_manager.get_client_group(client_uid)
        if context and (not group or len(group.members) <= 1):
            await self._activate_proactive_for_history(client_uid, context.history_uid)

    async def handle_disconnect(self, client_uid: str) -> None:
        """Handle client disconnection (idempotent; safe to run twice)."""
        # Capture the context BEFORE popping: group notify and close()
        # need it, and a second cleanup call must not crash on lookups.
        context = self.client_contexts.get(client_uid)
        await self._cancel_proactive_timer(client_uid)
        await self._cancel_reminder_scheduler(client_uid)
        group = self.chat_group_manager.get_client_group(client_uid)
        if group:
            try:
                await handle_group_interrupt(
                    group_id=group.group_id,
                    heard_response="",
                    current_conversation_tasks=self.current_conversation_tasks,
                    chat_group_manager=self.chat_group_manager,
                    client_contexts=self.client_contexts,
                    broadcast_to_group=self.broadcast_to_group,
                )
            except Exception as error:
                # A broken peer socket must never abort our own cleanup.
                logger.warning(
                    "Group interrupt notify skipped: type={}",
                    type(error).__name__,
                )

        try:
            await handle_client_disconnect(
                client_uid=client_uid,
                chat_group_manager=self.chat_group_manager,
                client_connections=self.client_connections,
                send_group_update=self.send_group_update,
            )
        except Exception as error:
            logger.warning(
                "Group disconnect notify skipped: type={}",
                type(error).__name__,
            )

        # Clean up other client data
        self.client_connections.pop(client_uid, None)
        self.client_contexts.pop(client_uid, None)
        # Budget cache is keyed by character: evict only when no sibling
        # client of the same character remains (persists before dropping).
        self._evict_budget_if_unused(
            client_uid,
            getattr(
                getattr(context, "character_config", None), "conf_uid", None
            ),
        )
        self._protocol_registry().pop(client_uid, None)
        self.received_data_buffers.pop(client_uid, None)
        self._proactive_states.pop(client_uid, None)
        self._proactive_machines.pop(client_uid, None)
        self._proactive_maintenance.discard(client_uid)
        if client_uid in self.current_conversation_tasks:
            task = self.current_conversation_tasks[client_uid]
            if (
                task is not None
                and not task.done()
                and getattr(task, "_olv_single_turn", False)
            ):
                # RECONNECT ≠ NEW CONVERSATION: an in-flight single turn is
                # detached, never cancelled, so its response still persists
                # into its session and a post-reconnect resync picks it up.
                # Socket sends on the dead connection fail safely
                # (safe_send / fail-soft TTS queue); nothing here can raise.
                task._olv_detached = True
                try:
                    history_uid = getattr(task, "_olv_history_uid", "")
                except Exception:
                    history_uid = ""
                logger.info(
                    "TURN_DETACHED history_uid={} "
                    "(in-flight turn continues after disconnect)",
                    history_uid,
                )
                # Keep a strong reference AND stay discoverable by history:
                # a new trigger on this session must wait for the orphan
                # instead of persisting a second turn concurrently. Keyed by
                # history_uid because the dead client_uid is already gone.
                if history_uid:
                    self._detached_registry()[history_uid] = task
                    task.add_done_callback(
                        lambda finished, uid=history_uid: self._on_detached_turn_done(
                            finished, uid
                        )
                    )
            elif task and not task.done():
                task.cancel()
            self.current_conversation_tasks.pop(client_uid, None)

        # Drop this (now stale) connection's history binding; a reconnect
        # re-registers itself, and an explicit new session rebinds below.
        bound = self._subscriber_registry().get(client_uid)
        if bound:
            self._subscriber_registry().pop(client_uid, None)

        # Call context close to clean up resources (e.g., MCPClient)
        if context:
            try:
                await context.close()
            except Exception as error:
                logger.warning(
                    "Service context close skipped: type={}",
                    type(error).__name__,
                )

        logger.info(f"Client {client_uid} disconnected")
        message_handler.cleanup_client(client_uid)

    async def _cleanup_failed_connection(self, client_uid: str) -> None:
        """Clean up failed connection data"""
        await self._cancel_proactive_timer(client_uid)
        await self._cancel_reminder_scheduler(client_uid)
        self.client_connections.pop(client_uid, None)
        self.client_contexts.pop(client_uid, None)
        self._protocol_registry().pop(client_uid, None)
        self.received_data_buffers.pop(client_uid, None)
        self.chat_group_manager.client_group_map.pop(client_uid, None)
        self._proactive_states.pop(client_uid, None)
        self._proactive_machines.pop(client_uid, None)
        self._proactive_maintenance.discard(client_uid)

        if client_uid in self.current_conversation_tasks:
            task = self.current_conversation_tasks[client_uid]
            if task and not task.done():
                task.cancel()
            self.current_conversation_tasks.pop(client_uid, None)

        message_handler.cleanup_client(client_uid)

    async def broadcast_to_group(
        self, group_members: list[str], message: dict, exclude_uid: str = None
    ) -> None:
        """Broadcasts a message to group members"""
        await broadcast_to_group(
            group_members=group_members,
            message=message,
            client_connections=self.client_connections,
            exclude_uid=exclude_uid,
        )

    async def send_group_update(self, websocket: WebSocket, client_uid: str):
        """Sends group information to a client"""
        group = self.chat_group_manager.get_client_group(client_uid)
        if group:
            current_members = self.chat_group_manager.get_group_members(client_uid)
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "group-update",
                        "members": current_members,
                        "is_owner": group.owner_uid == client_uid,
                    }
                )
            )
        else:
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "group-update",
                        "members": [],
                        "is_owner": False,
                    }
                )
            )

    async def _handle_client_hello(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """A client announces the delivery protocol and asks what it still owes.

        Not a chat trigger: it starts no turn, reads no user input and never
        touches history.

        The answer is scoped to THIS connection -- its server-issued
        ``client_uid`` and conf_uid -- and only deliveries it owns (or, right
        after a reconnect, deliveries of the same client instance whose owner
        is no longer connected). ``client_ref`` is a bearer correlation token
        supplied by the client, NOT an authentication credential: this server
        has no user login layer. It is only used to recognise a reconnecting
        tab while the old owner is offline. Messages that are already settled
        are absent from both the summary and the redelivery, so a reconnect
        never replays what the client already took.

        A client that never sends ``client-hello`` (an older build) is not
        affected at all: nothing here runs, and the receipt path from Stage 2
        still works if it happens to send one.
        """
        context = self.client_contexts.get(client_uid)
        if context is None:
            logger.debug("client-hello ignored: unknown client (post-cleanup?)")
            return
        conf_uid = getattr(context.character_config, "conf_uid", "") or ""
        if not conf_uid:
            logger.warning("client-hello ignored: client has no conf_uid")
            return

        raw_ref = data.get("client_ref")
        client_ref = raw_ref.strip()[:64] if isinstance(raw_ref, str) else ""
        raw_history = data.get("history_uid")
        history_uid = raw_history.strip() if isinstance(raw_history, str) else ""
        # Receipts are only scheduled for a client that says it sends them;
        # sending redeliveries to a legacy client would repeat forever because
        # nothing could ever settle them. Require the JSON boolean, not a
        # truthy string: "false" must not enable a protocol the client does
        # not actually implement.
        ack_supported = data.get("ack") is True

        self._protocol_registry()[client_uid] = {
            "ack": ack_supported,
            "client_ref": client_ref,
            "history_uid": history_uid,
        }
        if client_ref:
            # Read by the turn path when it opens a delivery record, so the
            # next connection of this same client instance can be recognised.
            try:
                setattr(context, "delivery_client_ref", client_ref)
            except Exception:  # pragma: no cover - defensive
                pass

        active = frozenset(self.client_contexts)
        summary = unsettled_messages(
            conf_uid,
            owner=client_uid,
            client_ref=client_ref,
            active_owners=active,
            history_uid=history_uid,
            limit=self.MAX_REDELIVERIES_PER_HELLO * 2,
        )
        unsettled = [
            {
                "msg_id": str(record.get("msg_id") or ""),
                "turn_id": str(record.get("turn_id") or ""),
                "attempt": int(record.get("attempt") or 0),
                "status": str(record.get("status") or ""),
                "history_uid": str(record.get("history_uid") or ""),
                "retry_count": int(record.get("retry_count") or 0),
                # False for a message the client already took frames of: it is
                # still unsettled, but a resend would replay what it has (its
                # history resync carries the authoritative text instead).
                "resendable": bool(record.get("resendable")),
            }
            for record in summary.messages
        ]
        try:
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "delivery-summary",
                        "protocol": 1,
                        # False means the state could not be read: UNKNOWN, not
                        # "nothing pending".
                        "ok": summary.ok,
                        "redelivery": ack_supported,
                        "unsettled": unsettled,
                    }
                )
            )
        except Exception as error:
            logger.warning("delivery-summary not sent: type={}", type(error).__name__)
            return

        if not summary.ok or not ack_supported:
            # Unknown state, or a client that cannot confirm a resend.
            return

        await self._redeliver_unsettled(
            websocket,
            client_uid,
            conf_uid,
            client_ref=client_ref,
            records=summary.messages,
        )

    async def _redeliver_unsettled(
        self,
        websocket: WebSocket,
        client_uid: str,
        conf_uid: str,
        *,
        client_ref: str,
        records: List[Dict[str, Any]],
    ) -> int:
        """Resend the unsettled messages of one reconnected client, bounded.

        Text-only on purpose: the canonical persisted text is re-sent as the
        closing frame of the SAME ``msg_id`` under a NEW attempt. Nothing here
        re-synthesises or re-plays audio, and the client upserts the bubble it
        already has (dedupe by ``msg_id``), so a reconnect adds no bubble and
        no transcript row.

        Each resend needs an atomic claim lease, so two workers can never send
        the same message at the same time; a message that was already settled,
        exhausted its retry budget, or whose text is missing is skipped rather
        than guessed at.

        This is still at-least-once: the lease expires, and a message the
        client never acknowledges stays retryable. Exactly-once is not claimed.
        """
        active = frozenset(self.client_contexts)
        sent = 0
        for record in records:
            if sent >= self.MAX_REDELIVERIES_PER_HELLO:
                break
            msg_id = str(record.get("msg_id") or "")
            message_history = str(record.get("history_uid") or "")
            if not msg_id:
                continue
            if not record.get("resendable"):
                # The client already took frames of this message; its resync
                # covers the text and a resend would replay audio it has.
                continue
            # Look the text up BEFORE claiming: a message with no persisted
            # text cannot be redelivered at all, and spending one of its
            # limited retries on an impossible send would be dishonest.
            text = self._canonical_message_text(conf_uid, message_history, msg_id)
            if not text:
                logger.warning(
                    "DELIVERY_REDELIVERY_UNRESOLVED msg_id={} "
                    "history_uid={} (no persisted text)",
                    msg_id,
                    message_history,
                )
                continue
            if not message_history or not str(record.get("turn_id") or ""):
                logger.warning(
                    "DELIVERY_REDELIVERY_UNRESOLVED msg_id={} (missing identity)",
                    msg_id,
                )
                continue
            claimed = claim_retry(
                conf_uid,
                msg_id,
                owner=client_uid,
                client_ref=client_ref,
                active_owners=active,
                history_uid=message_history,
            )
            if claimed is None:
                # Settled meanwhile, leased by another worker, exhausted, or no
                # longer ours. Silence is the correct outcome.
                logger.debug(
                    "DELIVERY_REDELIVERY_SKIPPED msg_id={} (not claimable)",
                    msg_id,
                )
                continue
            turn_id = str(claimed.get("turn_id") or "")
            accepted = await send_canonical_final(
                websocket.send_text,
                history_uid=message_history,
                request_id=turn_id,
                text=text,
                msg_id=msg_id,
                final_metadata={
                    "attempt": int(claimed.get("attempt") or 1),
                    "seq": 0,
                    "segments": 0,
                    "final": True,
                    # Diagnostic only: lets the client UI/logs tell a
                    # recovery resend from the live turn's closing frame.
                    "redelivered": True,
                },
            )
            if not accepted:
                # The transport refused the frame (typically the socket died
                # again). Do not pretend this was a redelivery, and do not
                # charge the bounded retry budget for a frame that never left:
                # release the claim so the next reconnect can try again.
                released = release_retry_claim(
                    conf_uid,
                    msg_id,
                    owner=client_uid,
                    attempt=claimed.get("attempt"),
                )
                logger.warning(
                    "DELIVERY_REDELIVERY_SEND_FAILED msg_id={} attempt={} "
                    "(transport refused; not counted as sent, released={})",
                    msg_id,
                    claimed.get("attempt"),
                    released,
                )
                break
            sent += 1
            # Yield between frames so a reconnect burst cannot starve the
            # receive loop (receipts of earlier frames are processed first).
            await asyncio.sleep(0)
        if sent:
            logger.info("DELIVERY_REDELIVERED count={} client_uid={}", sent, client_uid)
        return sent

    @staticmethod
    def _canonical_message_text(conf_uid: str, history_uid: str, msg_id: str) -> str:
        """Persisted text of one logical AI message, or "" when unavailable."""
        if not conf_uid or not history_uid or not msg_id:
            return ""
        try:
            for row in get_history(conf_uid, history_uid):
                if row.get("msg_id") == msg_id and row.get("role") == "ai":
                    content = row.get("content")
                    return content if isinstance(content, str) else ""
        except Exception as error:
            logger.warning("Delivery text lookup failed: type={}", type(error).__name__)
        return ""

    async def _handle_message_ack(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Handle a client receipt for one frame of a logical message.

        Routed here (never into the chat/trigger path): an ACK is not user
        input and must not start, continue or cancel a turn. The receipt is
        matched against the ACTIVE attempt of the message (msg_id + turn_id +
        attempt) and only the client that OWNS the delivery may settle it, so
        one connection can never complete another connection's message.

        A receipt that does not match is a normal race (duplicate frame, stale
        attempt after a retry, a message this store does not know) and changes
        nothing. Only a store that could not be read or written is reported
        back --- as a failure frame, never as success.
        """
        context = self.client_contexts.get(client_uid)
        if context is None:
            logger.debug("message-ack ignored: unknown client (post-cleanup?)")
            return
        conf_uid = getattr(context.character_config, "conf_uid", "") or ""
        if not conf_uid:
            logger.warning("message-ack ignored: client has no conf_uid")
            return

        msg_id = data.get("msg_id")
        turn_id = data.get("turn_id") or data.get("turn") or data.get("request_id")
        protocol = self._protocol_registry().get(client_uid) or {}
        outcome = apply_ack(
            conf_uid,
            msg_id,
            turn_id=turn_id or "",
            attempt=data.get("attempt"),
            status=data.get("status"),
            seq=data.get("seq"),
            # Pass the raw value: a string like "false" must be rejected as
            # malformed, not coerced to True and allowed to settle a message.
            final=data.get("final", False),
            reason=data.get("reason") or "",
            owner=client_uid,
            # A receipt may also come from the SAME client instance after a
            # reconnect (new client_uid) -- but only while the old owner is
            # offline, so no live connection can settle another's message.
            client_ref=str(protocol.get("client_ref") or ""),
            active_owners=frozenset(self.client_contexts),
        )
        if outcome.persisted:
            logger.debug(
                "MESSAGE_ACK msg_id={} turn_id={} attempt={} reason={} applied={}",
                msg_id,
                turn_id,
                outcome.attempt,
                outcome.reason,
                outcome.applied,
            )
            # The receipt that settles a message can be the event that clears
            # the last hand-off blocker (see _on_delivery_settled).
            if outcome.applied and isinstance(outcome.state, dict):
                if outcome.state.get("status") == STATUS_DELIVERED:
                    self._on_delivery_settled(
                        client_uid,
                        str(outcome.state.get("history_uid") or ""),
                    )
            return

        logger.error(
            "MESSAGE_ACK_NOT_RECORDED msg_id={} turn_id={} attempt={} reason={}",
            msg_id,
            turn_id,
            outcome.attempt,
            outcome.reason,
        )
        # Echo the receipt so a client that already removed it from its
        # outbox (a reconnect flush) can put it back. The fields are taken
        # from the already-validated ACK; nothing new is invented here.
        ack_echo = {
            "type": "message-ack",
            "msg_id": msg_id if isinstance(msg_id, str) else "",
            "turn_id": str(turn_id or ""),
            "attempt": outcome.attempt,
            "status": data.get("status")
            if isinstance(data.get("status"), str)
            else "",
            "final": data.get("final") if isinstance(data.get("final"), bool) else False,
        }
        seq_echo = data.get("seq")
        if isinstance(seq_echo, float) and seq_echo.is_integer():
            seq_echo = int(seq_echo)
        if isinstance(seq_echo, int) and not isinstance(seq_echo, bool):
            ack_echo["seq"] = seq_echo
        if isinstance(data.get("reason"), str) and data.get("reason"):
            ack_echo["reason"] = data.get("reason")[:200]
        try:
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "message-ack-result",
                        "success": False,
                        "error": "ack-not-recorded",
                        "reason": outcome.reason,
                        "msg_id": ack_echo["msg_id"],
                        "turn_id": ack_echo["turn_id"],
                        "attempt": outcome.attempt,
                        "ack": ack_echo,
                    }
                )
            )
        except Exception as error:
            logger.warning(
                "message-ack failure report skipped: type={}",
                type(error).__name__,
            )

    async def _handle_interrupt(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Handle conversation interruption"""
        heard_response = data.get("text", "")
        # Safe lookup: the context may already be gone if a disconnect
        # cleanup raced this message. Never crash the receive loop here.
        context = self.client_contexts.get(client_uid)
        if context is None:
            logger.warning("Interrupt ignored: unknown client (post-cleanup?)")
            return
        group = self.chat_group_manager.get_client_group(client_uid)

        if group and len(group.members) > 1:
            await handle_group_interrupt(
                group_id=group.group_id,
                heard_response=heard_response,
                current_conversation_tasks=self.current_conversation_tasks,
                chat_group_manager=self.chat_group_manager,
                client_contexts=self.client_contexts,
                broadcast_to_group=self.broadcast_to_group,
            )
        else:
            await handle_individual_interrupt(
                client_uid=client_uid,
                current_conversation_tasks=self.current_conversation_tasks,
                context=context,
                heard_response=heard_response,
            )

    async def _handle_history_list_request(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Handle request for chat history list

        The empty-session cleanup must never touch a history a client is on.
        A conversation that was just created (or switched to) holds only its
        metadata row until the first message, so a request arriving from a
        second tab, or from a reconnect, used to delete it -- after which the
        first message re-created the file without its metadata row, losing the
        sidebar title and the relationship defaults for that conversation.
        """
        context = self.client_contexts[client_uid]
        active = {
            str(getattr(item, "history_uid", "") or "")
            for item in self.client_contexts.values()
        }
        # A turn detached by a disconnect is still writing into its history,
        # even though no live context names it any more.
        active.update(str(uid) for uid in self._detached_registry())
        active.discard("")
        histories = get_history_list(
            context.character_config.conf_uid, protect_uids=active
        )
        # A hand-off whose target the client never reached (browser closed,
        # server restarted before the first message) is not a conversation: it
        # has no rows and must not be offered as an empty chat. It is still the
        # right session to continue, so its uid is reported apart -- ``histories``
        # stays exactly what the sidebar renders, and only a tab that already
        # remembers one of these uids may adopt it (client contract).
        resumable = resumable_continuations(context.character_config.conf_uid)
        await websocket.send_text(
            json.dumps(
                {
                    "type": "history-list",
                    "histories": histories,
                    "resumable_sessions": resumable,
                }
            )
        )

    @staticmethod
    def _history_data_payload(conf_uid: str, history_uid: str) -> dict:
        """The one shape of a ``history-data`` snapshot, continuation included.

        A session that continues another one also carries a bounded, read-only
        preview of the transcript it continues from (``continued_from``,
        ``continued_at``, ``context_messages``, ``context_total``). Without it
        a reconnect would present a long, continuing conversation as a brand-new
        empty chat. The preview is a slice of the SOURCE file's own rows: it is
        never copied into this transcript and nothing is written here.
        """
        messages = [
            msg for msg in get_history(conf_uid, history_uid) if msg["role"] != "system"
        ]
        payload: dict = {
            "type": "history-data",
            "history_uid": history_uid,
            "messages": messages,
        }
        continuation = conversation_handoff.continuation_view(conf_uid, history_uid)
        if continuation:
            payload.update(continuation)
        return payload

    async def _handle_fetch_history(
        self, websocket: WebSocket, client_uid: str, data: dict
    ):
        """Handle fetching and setting specific chat history"""
        history_uid = data.get("history_uid")
        if not history_uid:
            return

        await self._cancel_proactive_timer(client_uid)
        context = self.client_contexts[client_uid]
        # Update history_uid in service context
        context.history_uid = history_uid
        logger.info("SESSION_RESTORE history_uid={}", history_uid)
        self._update_user_timezone(context, data)
        context.agent_engine.set_memory_from_history(
            conf_uid=context.character_config.conf_uid,
            history_uid=history_uid,
            user_timezone=context.user_timezone,
        )

        await websocket.send_text(
            json.dumps(
                self._history_data_payload(
                    context.character_config.conf_uid,
                    history_uid,
                )
            )
        )
        self._subscriber_registry()[client_uid] = history_uid
        # A turn detached by a mid-turn disconnect may still be running on
        # this history: its chain-start went to a dead socket, so tell the
        # new viewer explicitly instead of leaving the UI idle. Only
        # DETACHED turns qualify — a live turn already owns its lifecycle
        # (re-emitting chain-start would clear its audio queue mid-stream).
        # The matching chain-end is sent by _deliver_history_to_subscriber
        # when that turn completes.
        try:
            detached = self._detached_registry().get(history_uid)
            if detached is not None and not detached.done():
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "control",
                            "text": "conversation-chain-start",
                            "history_uid": history_uid,
                        }
                    )
                )
        except Exception:
            pass
        # Selecting history is activity.  Reconnect therefore starts a fresh
        # idle period and never replays timers/messages from the old socket.
        await self._activate_proactive_for_history(client_uid, history_uid)

    def _on_detached_turn_done(self, task: asyncio.Task, history_uid: str) -> None:
        """Detached turn finished: release it and resync the live viewer.

        Runs as a done-callback, so it must never raise.
        """
        self._detached_registry().pop(history_uid, None)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.warning(
                "Detached turn ended with error: history_uid={} type={}",
                history_uid,
                type(error).__name__,
            )
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        loop.create_task(self._deliver_history_to_subscriber(history_uid))

    async def _deliver_history_to_subscriber(self, history_uid: str) -> None:
        """Push an authoritative transcript to everyone viewing it now.

        Used when a turn detached by a disconnect finishes: the response it
        persisted must reach the reconnected socket, otherwise the UI keeps
        showing the half-finished conversation until a manual reload.

        Every live tab bound to this history is a viewer (one session can be
        open in more than one tab). Delivering only to the first one left the
        others stale; each gets the same snapshot once and reconciles by
        msg_id, so this adds no duplicate bubble.
        """
        # _history_subscribers maps client_uid -> history_uid.
        subscribers = [
            uid
            for uid, bound in self._subscriber_registry().items()
            if bound == history_uid
        ]
        for client_uid in subscribers:
            websocket = self.client_connections.get(client_uid)
            if websocket is None:
                continue
            context = self.client_contexts.get(client_uid)
            if context is None:
                continue
            try:
                await websocket.send_text(
                    json.dumps(
                        self._history_data_payload(
                            context.character_config.conf_uid,
                            history_uid,
                        )
                    )
                )
                logger.info(
                    "TURN_RESYNCED history_uid={} client_uid={}",
                    history_uid,
                    client_uid,
                )
                # Close the lifecycle a fetch-time chain-start may have opened:
                # the detached turn is done, so the viewer must return to idle.
                # Skipped when the viewer already runs a newer live turn — that
                # turn owns thinking now and will close it with its own chain-end.
                live = self.current_conversation_tasks.get(client_uid)
                if live is None or live.done():
                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "control",
                                "text": "conversation-chain-end",
                                "history_uid": history_uid,
                            }
                        )
                    )
            except Exception as error:
                logger.warning(
                    "Detached turn resync skipped: history_uid={} client_uid={} "
                    "type={}",
                    history_uid,
                    client_uid,
                    type(error).__name__,
                )

    async def _handle_create_history(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Handle creation of new chat history"""
        await self._cancel_proactive_timer(client_uid)
        context = self.client_contexts[client_uid]
        history_uid = create_new_history(context.character_config.conf_uid)
        if history_uid:
            logger.info(
                "SESSION_CREATE history_uid={} (explicit new conversation)",
                history_uid,
            )
            context.history_uid = history_uid
            self._update_user_timezone(context, data)
            context.agent_engine.set_memory_from_history(
                conf_uid=context.character_config.conf_uid,
                history_uid=history_uid,
                user_timezone=context.user_timezone,
            )
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "new-history-created",
                        "history_uid": history_uid,
                    }
                )
            )
            await self._activate_proactive_for_history(client_uid, history_uid)

    async def _handle_delete_history(
        self, websocket: WebSocket, client_uid: str, data: dict
    ):
        """Handle deletion of chat history"""
        history_uid = data.get("history_uid")
        if not history_uid:
            return

        await self._cancel_proactive_timer(client_uid)
        context = self.client_contexts[client_uid]
        success = delete_history(
            context.character_config.conf_uid,
            history_uid,
        )
        attachment_cascade_failed = False
        if success:
            # Attachment memories reference their source conversation, so
            # they must not outlive it. Episodic events intentionally keep
            # their own lifecycle and are NOT cascaded here.
            removed_attachments = delete_attachment_memories_for_session(
                context.character_config.conf_uid,
                history_uid,
            )
            if removed_attachments < 0:
                # -1 = cascade could not be persisted; never present it
                # as "nothing to remove".
                attachment_cascade_failed = True
                logger.warning(
                    "Attachment memory cascade failed for history delete: "
                    "history_uid={}",
                    history_uid,
                )
            elif removed_attachments:
                logger.info(
                    "Attachment memories cascaded with history delete: "
                    "history_uid={} removed={}",
                    history_uid,
                    removed_attachments,
                )
        await websocket.send_text(
            json.dumps(
                {
                    "type": "history-deleted",
                    "success": success,
                    "history_uid": history_uid,
                    "attachment_cascade_failed": attachment_cascade_failed,
                }
            )
        )
        if history_uid == context.history_uid:
            self._update_user_timezone(context, data)
            context.agent_engine.set_memory_from_history(
                conf_uid=context.character_config.conf_uid,
                history_uid=history_uid,
                user_timezone=context.user_timezone,
            )
            context.history_uid = None
        self._proactive_states.get(client_uid, {}).pop(history_uid, None)
        if context.history_uid:
            await self._activate_proactive_for_history(client_uid, context.history_uid)

    async def _handle_reset_relationship(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Reset Mili's relationship for ALL conversations (character-level)."""
        await self._pause_proactive_for_maintenance(client_uid)
        context = self.client_contexts[client_uid]
        try:
            reset = getattr(context.agent_engine, "reset_relationship", None)
            success = bool(context.history_uid and callable(reset) and reset())
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "relationship-reset",
                        "success": success,
                        "history_uid": context.history_uid,
                    }
                )
            )
        finally:
            await self._resume_proactive_after_maintenance(client_uid, context)

    async def _handle_compact_conversation(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Manually compact the active conversation now (rolling-summary path)."""
        await self._pause_proactive_for_maintenance(client_uid)
        context = self.client_contexts[client_uid]
        try:
            compact = getattr(context.agent_engine, "compact_conversation", None)
            success, error = False, None
            if context.history_uid and callable(compact):
                success, error = await compact()
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "compact-result",
                        "success": success,
                        "history_uid": context.history_uid,
                        "error": error,
                    }
                )
            )
        finally:
            await self._resume_proactive_after_maintenance(client_uid, context)

    async def _handle_rename_history(
        self, websocket: WebSocket, client_uid: str, data: dict
    ) -> None:
        """Persist a manual conversation title in history metadata."""
        history_uid = data.get("history_uid")
        title = str(data.get("title", "") or "").strip()
        context = self.client_contexts[client_uid]
        success = bool(
            history_uid
            and title
            and update_metadate(
                context.character_config.conf_uid,
                history_uid,
                {"title": title},
            )
        )
        await websocket.send_text(
            json.dumps(
                {
                    "type": "history-renamed",
                    "success": success,
                    "history_uid": history_uid,
                    "title": title if success else None,
                }
            )
        )

    async def _handle_fetch_character_memory(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Return Mili's stored long-term facts (text + timestamp only)."""
        context = self.client_contexts[client_uid]
        memories = getattr(
            context.agent_engine, "list_character_memories", lambda: []
        )()
        await websocket.send_text(
            json.dumps(
                {
                    "type": "character-memory",
                    "memories": memories,
                }
            )
        )

    async def _handle_fetch_memory_overview(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Return every persistent memory store retrieval actually reads.

        One round trip for the unified Memory Manager: character facts,
        active preferences, pending intentions, recent episodic events
        (bounded, with total), and the read-only world snapshot. Each
        category is served from its authoritative store; nothing is merged
        or duplicated for display.
        """
        context = self.client_contexts[client_uid]
        overview_fn = getattr(context.agent_engine, "list_memory_overview", None)
        try:
            limit = int((data or {}).get("episodic_limit", 50) or 50)
        except (TypeError, ValueError):
            limit = 50
        limit = max(1, min(limit, 200))
        overview = (
            overview_fn(limit)
            if callable(overview_fn)
            else {
                "facts": [],
                "preferences": [],
                "intentions": [],
                "episodic": {"total": 0, "events": []},
                "world": None,
            }
        )
        await websocket.send_text(
            json.dumps({"type": "memory-overview", "overview": overview})
        )

    async def _handle_search_episodic_events(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Search episodic events so old ones are reachable from the UI.

        The overview only carries the latest N events; this read-only search
        serves an arbitrary query newest-first with a stable keyset cursor, so
        the dialog can find an old event or page through the store without
        loading all of it at once. Category stays episodic-only.
        """
        context = self.client_contexts[client_uid]
        search_fn = getattr(context.agent_engine, "search_episodic_memory", None)
        payload = data or {}
        query = str(payload.get("query", "") or "")
        cursor = payload.get("cursor")
        if cursor is not None:
            cursor = str(cursor)
        try:
            limit = int(payload.get("limit", 50) or 50)
        except (TypeError, ValueError):
            limit = 50
        limit = max(1, min(limit, 200))
        if callable(search_fn):
            outcome = search_fn(query, limit=limit, cursor=cursor)
        else:
            outcome = {
                "events": [],
                "total": 0,
                "has_more": False,
                "next_cursor": None,
                "status": "error",
            }
        await websocket.send_text(
            json.dumps(
                {
                    "type": "episodic-search-results",
                    "query": query,
                    "append": cursor is not None,
                    **outcome,
                }
            )
        )

    async def _handle_delete_episodic_event(
        self, websocket: WebSocket, client_uid: str, data: dict
    ) -> None:
        """Delete one episodic event by its stable id.

        An empty identifier is refused before any agent call, so a malformed
        request can never become a wipe.
        """
        await self._pause_proactive_for_maintenance(client_uid)
        context = self.client_contexts[client_uid]
        try:
            event_id = str(data.get("event_id", "") or "")
            delete = getattr(context.agent_engine, "delete_episodic_event", None)
            success = bool(event_id and callable(delete) and delete(event_id))
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "episodic-event-deleted",
                        "success": success,
                        "event_id": event_id,
                    }
                )
            )
        finally:
            await self._resume_proactive_after_maintenance(client_uid, context)

    async def _handle_delete_interaction_preference(
        self, websocket: WebSocket, client_uid: str, data: dict
    ) -> None:
        """Retract one interaction preference by id (marks it superseded).

        The preference lifecycle has no physical delete; the terminal status
        already exists and the prompt renderer already excludes it, so this
        is a status transition, not a row removal. Empty identifiers refused.
        """
        await self._pause_proactive_for_maintenance(client_uid)
        context = self.client_contexts[client_uid]
        try:
            preference_id = str(data.get("preference_id", "") or "")
            retract = getattr(
                context.agent_engine, "remove_interaction_preference", None
            )
            success = bool(
                preference_id and callable(retract) and retract(preference_id)
            )
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "interaction-preference-deleted",
                        "success": success,
                        "preference_id": preference_id,
                    }
                )
            )
        finally:
            await self._resume_proactive_after_maintenance(client_uid, context)

    async def _handle_cancel_future_intention(
        self, websocket: WebSocket, client_uid: str, data: dict
    ) -> None:
        """Cancel one pending reminder request by id.

        Only a PENDING row transitions; done/cancelled/unknown ids report
        failure and change nothing.
        """
        await self._pause_proactive_for_maintenance(client_uid)
        context = self.client_contexts[client_uid]
        try:
            intention_id = str(data.get("intention_id", "") or "")
            cancel = getattr(context.agent_engine, "cancel_future_intention", None)
            success = bool(intention_id and callable(cancel) and cancel(intention_id))
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "future-intention-cancelled",
                        "success": success,
                        "intention_id": intention_id,
                    }
                )
            )
        finally:
            await self._resume_proactive_after_maintenance(client_uid, context)

    async def _handle_delete_character_memory(
        self, websocket: WebSocket, client_uid: str, data: dict
    ) -> None:
        """Forget one stored long-term fact (by text).

        The Memory Manager UI sends the exact stored text of the row the
        user picked, so the removal uses exact matching: the overlap rule
        once deleted two rows (``"nantii"`` plus
        ``"nantii [User has also provided images"``) for a single delete of
        ``"nantii"``. An empty identifier is refused before any agent call,
        so a malformed request can never become a wipe.
        """
        await self._pause_proactive_for_maintenance(client_uid)
        context = self.client_contexts[client_uid]
        try:
            text = str(data.get("text", "") or "")
            remove = getattr(context.agent_engine, "remove_character_memory", None)
            success = False
            if text and callable(remove):
                try:
                    success = bool(remove(text, exact=True))
                except TypeError:
                    # Fail closed: retrying in overlap mode could delete
                    # sibling rows the user never picked. Report failure.
                    logger.warning(
                        "Character memory exact delete rejected by agent "
                        "facade; not retrying in overlap mode"
                    )
                    success = False
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "character-memory-deleted",
                        "success": success,
                        "text": text,
                    }
                )
            )
        finally:
            await self._resume_proactive_after_maintenance(client_uid, context)

    async def _handle_reset_character_memory(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Clear all of Mili's long-term memory (relationship untouched)."""
        await self._pause_proactive_for_maintenance(client_uid)
        context = self.client_contexts[client_uid]
        try:
            reset = getattr(context.agent_engine, "reset_character_memory", None)
            success = bool(callable(reset) and reset())
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "character-memory-reset",
                        "success": success,
                    }
                )
            )
        finally:
            await self._resume_proactive_after_maintenance(client_uid, context)

    async def _handle_reset_character_state(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Reset relationship to stranger and clear memory; transcripts stay."""
        await self._pause_proactive_for_maintenance(client_uid)
        context = self.client_contexts[client_uid]
        try:
            reset = getattr(context.agent_engine, "reset_character_state", None)
            success = bool(callable(reset) and reset())
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "character-state-reset",
                        "success": success,
                    }
                )
            )
        finally:
            await self._resume_proactive_after_maintenance(client_uid, context)

    async def _handle_fetch_attachment_memories(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Return Mili's stored attachment memories (metadata + summaries)."""
        context = self.client_contexts[client_uid]
        memories = getattr(
            context.agent_engine, "list_attachment_memories", lambda: []
        )()
        await websocket.send_text(
            json.dumps(
                {
                    "type": "attachment-memories",
                    "memories": memories or [],
                }
            )
        )

    async def _handle_delete_attachment_memory(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Forget one stored attachment memory (by record id).

        Coordinated purge: the record plus the episodic events quoting it.
        Transcript rows, rolling summaries, character facts, and world state
        cannot be surgically removed and are reported back when they still
        hold copies.
        """
        await self._pause_proactive_for_maintenance(client_uid)
        context = self.client_contexts[client_uid]
        try:
            record_id = str(data.get("record_id", "") or "")
            purge = getattr(context.agent_engine, "purge_attachment_memory", None)
            status = (
                dict(purge(record_id))
                if (record_id and callable(purge))
                else {"found": False, "record_id": record_id, "complete": False}
            )
            success = bool(status.get("attachment_removed", False))
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "attachment-memory-deleted",
                        "success": success,
                        "record_id": record_id,
                        "purge": status,
                    }
                )
            )
        finally:
            await self._resume_proactive_after_maintenance(client_uid, context)

    async def _handle_clear_attachment_memories(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Forget all stored attachment memories for this character."""
        await self._pause_proactive_for_maintenance(client_uid)
        context = self.client_contexts[client_uid]
        try:
            clear = getattr(context.agent_engine, "clear_attachment_memories", None)
            removed = int(clear() if callable(clear) else 0)
            # clear() returns -1 when the wipe could not be persisted; that
            # used to be reported as a success with removed=0, which the
            # client cannot distinguish from "nothing was stored".
            failed = removed < 0
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "attachment-memories-cleared",
                        "success": not failed,
                        "removed": max(removed, 0),
                    }
                )
            )
        finally:
            await self._resume_proactive_after_maintenance(client_uid, context)

    async def _handle_audio_data(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Handle incoming audio data"""
        audio_data = data.get("audio", [])
        if audio_data:
            await self._record_user_activity(client_uid)
            self.received_data_buffers[client_uid] = np.append(
                self.received_data_buffers[client_uid],
                np.array(audio_data, dtype=np.float32),
            )

    async def _handle_raw_audio_data(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Handle incoming raw audio data for VAD processing"""
        context = self.client_contexts[client_uid]
        if context.vad_engine is None:
            # Backend VAD disabled: raw-audio endpointing unavailable.
            # Fail safe without crashing the voice session; the client
            # uses explicit mic-audio-end instead.
            logger.debug("Ignoring raw-audio-data: backend VAD is disabled")
            return
        chunk = data.get("audio", [])
        if chunk:
            for audio_bytes in context.vad_engine.detect_speech(chunk):
                if audio_bytes == b"<|PAUSE|>":
                    await websocket.send_text(
                        json.dumps({"type": "control", "text": "interrupt"})
                    )
                elif audio_bytes == b"<|RESUME|>":
                    pass
                elif len(audio_bytes) > 1024:
                    # Detected audio activity (voice)
                    await self._record_user_activity(client_uid)
                    self.received_data_buffers[client_uid] = np.append(
                        self.received_data_buffers[client_uid],
                        np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32),
                    )
                    await websocket.send_text(
                        json.dumps({"type": "control", "text": "mic-audio-end"})
                    )

    async def _ensure_history_for_trigger(
        self,
        websocket: WebSocket,
        client_uid: str,
        context: ServiceContext,
        data: WSMessage,
    ) -> bool:
        """Create exactly one history for a history-less socket (orphan guard).

        Mirrors the _handle_create_history setup (uid + memory init +
        new-history-created notify) so the turn about to start persists
        normally. Returns True when context.history_uid is valid
        afterwards; False means the caller must drop the trigger with an
        explicit error reply (fail closed, never a silent orphan turn).
        """
        history_uid = create_new_history(context.character_config.conf_uid)
        if not history_uid:
            logger.error("Orphan guard: history creation failed; dropping trigger")
            try:
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "error",
                            "message": "Could not start a conversation: history unavailable. Please resend.",
                        }
                    )
                )
            except Exception:
                pass
            return False
        context.history_uid = history_uid
        context.agent_engine.set_memory_from_history(
            conf_uid=context.character_config.conf_uid,
            history_uid=history_uid,
            user_timezone=context.user_timezone,
        )
        try:
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "new-history-created",
                        "history_uid": history_uid,
                    }
                )
            )
        except Exception:
            pass
        logger.info(
            "SESSION_CREATE history_uid={} (orphan guard: history-less socket)",
            history_uid,
        )
        return True

    async def _handle_conversation_trigger(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Handle triggers that start a conversation"""
        msg_type = data.get("type", "")
        if msg_type in {"text-input", "mic-audio-end"}:
            await self._record_user_activity(client_uid)
            context = self.client_contexts.get(client_uid)
            if context is not None:
                self._update_user_timezone(context, data)
            # Orphan-turn guard: a fresh socket has history_uid == "" until
            # history selection completes. A turn started here would run
            # but persist nothing (and a later history-data would wipe the
            # frontend bubble). Atomically create exactly one history per
            # socket instead; the sequential receive loop makes the
            # check-and-create race-free. Fail closed on creation failure.
            #
            # RECONNECT ≠ NEW CONVERSATION: the frontend sends the active
            # history_uid it already holds with every text-input. When the
            # socket's session is still unrestored but the payload names an
            # existing history, adopt it instead of minting a new session.
            # This closes the reconnect race (send lands before
            # fetch-and-set-history completes) without touching BUG A:
            # a trigger with no usable uid still gets exactly one history.
            if context is not None and not context.history_uid:
                claimed_uid = str((data or {}).get("history_uid", "") or "").strip()
                adopted = False
                if claimed_uid:
                    try:
                        if get_metadata(context.character_config.conf_uid, claimed_uid):
                            context.history_uid = claimed_uid
                            context.agent_engine.set_memory_from_history(
                                conf_uid=context.character_config.conf_uid,
                                history_uid=claimed_uid,
                                user_timezone=context.user_timezone,
                            )
                            adopted = True
                            logger.info(
                                "SESSION_RESTORE history_uid={} "
                                "(adopted from trigger payload)",
                                claimed_uid,
                            )
                    except Exception as error:
                        logger.debug(
                            "Session adopt skipped: type={}",
                            type(error).__name__,
                        )
                if not adopted:
                    ensured = await self._ensure_history_for_trigger(
                        websocket, client_uid, context, data
                    )
                    if not ensured:
                        return
        trigger_context = self.client_contexts.get(client_uid)
        if trigger_context is None:
            # Disconnect cleanup raced this trigger: answer with an error
            # event instead of crashing the receive loop with KeyError.
            logger.warning(
                "Conversation trigger ignored: unknown client (post-cleanup?)"
            )
            try:
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "error",
                            "message": "Session ended during send; please resend.",
                        }
                    )
                )
            except Exception:
                pass
            return
        await handle_conversation_trigger(
            msg_type=msg_type,
            data=data,
            client_uid=client_uid,
            context=trigger_context,
            websocket=websocket,
            client_contexts=self.client_contexts,
            client_connections=self.client_connections,
            chat_group_manager=self.chat_group_manager,
            received_data_buffers=self.received_data_buffers,
            current_conversation_tasks=self.current_conversation_tasks,
            detached_turns=self._detached_registry(),
            broadcast_to_group=self.broadcast_to_group,
            on_turn_complete=self._on_turn_completed,
        )
        if msg_type in {"text-input", "mic-audio-end"}:
            context = self.client_contexts.get(client_uid)
            if context:
                if context.history_uid:
                    self._subscriber_registry()[client_uid] = context.history_uid
                await self._activate_proactive_for_history(
                    client_uid,
                    context.history_uid,
                    user_activity=False,
                )

    # ------------------------------------------------------------------
    # Cross-transcript hand-off (Stage 4.7/4.8). Off unless the operator opts
    # in (MILI_HANDOFF_AUTO): the backend and the client's continued-view
    # contract are covered by tests, but splitting a live conversation is a
    # user-visible decision, so it never happens by default.
    # ------------------------------------------------------------------

    def _on_delivery_settled(self, client_uid: str, history_uid: str) -> None:
        """A receipt settled a message: the transcript may now be cut.

        The turn-completion hook runs the moment the turn ends -- normally
        BEFORE this client's receipt for the turn's own closing frame has been
        processed. The evaluation then correctly defers (an unsettled message
        must not be left behind in the transcript we leave), and without this
        follow-up it would defer on every turn forever: each turn's own
        message is always the one still in flight at its end.

        The receipt is the event that clears that blocker, so it re-runs the
        same evaluation. Event-driven on purpose (no timers, no polling), and
        a no-op unless the operator enabled automatic hand-off.
        """
        try:
            if not conversation_handoff.auto_enabled():
                return
            if not client_uid or not history_uid:
                return
            context = self.client_contexts.get(client_uid)
            if context is None:
                return
            if str(getattr(context, "history_uid", "") or "") != str(history_uid):
                return
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:  # pragma: no cover - no loop to schedule on
                return
            loop.create_task(
                self._consider_handoff(client_uid, history_uid),
                name=f"session-handoff-settled-{client_uid}",
            )
        except Exception as error:
            logger.debug(
                "Hand-off re-evaluation skipped: type={}", type(error).__name__
            )

    def _on_turn_completed(
        self, client_uid: str, history_uid: str, task: asyncio.Task
    ) -> None:
        """A turn finished: consider continuing a long conversation elsewhere.

        Runs as a done-callback, so it must never raise. Only a FINALIZED turn
        is a boundary a conversation may be cut at: a cancelled or failed turn
        still owns its persistence/rollback.
        """
        try:
            if not conversation_handoff.auto_enabled():
                return
            if task.cancelled() or task.exception() is not None:
                return
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:  # pragma: no cover - no loop to schedule on
                return
            loop.create_task(
                self._consider_handoff(client_uid, history_uid),
                name=f"session-handoff-{client_uid}",
            )
        except Exception as error:
            logger.debug(
                "Hand-off scheduling skipped: type={}", type(error).__name__
            )

    async def _consider_handoff(self, client_uid: str, history_uid: str) -> None:
        """Evaluate the hand-off contract against real server state, then move.

        Every input is authoritative: the live turn registry, the detached
        turn registry, the delivery store, the group manager, the connection
        table, the transcript itself. Nothing is written unless the decision
        allows it.
        """
        try:
            context = self.client_contexts.get(client_uid)
            if context is None:
                return
            if str(getattr(context, "history_uid", "") or "") != str(history_uid):
                # The connection already moved on (new conversation, restored
                # history, disconnect raced): not our boundary to cut.
                return
            conf_uid = str(getattr(context.character_config, "conf_uid", "") or "")
            if not conf_uid or not history_uid:
                return
            group = self.chat_group_manager.get_client_group(client_uid)
            # A history is shared state: every live tab on it is a writer for
            # the same transcript. The cut must wait for ALL of them, not just
            # the connection that happened to trigger this evaluation.
            history_clients = [
                uid
                for uid, ctx in self.client_contexts.items()
                if str(getattr(ctx, "history_uid", "") or "") == history_uid
            ]
            other_turns: list[Optional[asyncio.Task]] = []
            other_deliveries: list[DeliverySummary] = []
            for uid in history_clients:
                if uid == client_uid:
                    # Covered by active_turn / delivery below (this request's
                    # own state), so it is not duplicated here.
                    continue
                other_turns.append(self.current_conversation_tasks.get(uid))
                try:
                    other_deliveries.append(
                        unsettled_messages(
                            conf_uid,
                            owner=uid,
                            active_owners=frozenset(self.client_contexts),
                            history_uid=history_uid,
                            limit=-1,
                        )
                    )
                except Exception:
                    # Unknown is not settled: block rather than cut under a
                    # message that could still be redelivered into the source.
                    other_deliveries.append(DeliverySummary(False, []))
            decision = conversation_handoff.evaluate(
                rows=conversation_handoff.message_count(conf_uid, history_uid),
                active_turn=self.current_conversation_tasks.get(client_uid),
                active_turns=tuple(other_turns),
                detached_turn=self._detached_registry().get(history_uid),
                delivery=unsettled_messages(
                    conf_uid,
                    owner=client_uid,
                    active_owners=frozenset(self.client_contexts),
                    history_uid=history_uid,
                    limit=-1,
                ),
                deliveries=tuple(other_deliveries),
                connected=client_uid in self.client_connections,
                group_members=tuple(group.members) if group is not None else (),
                summary_through=conversation_handoff.summary_boundary(
                    conf_uid, history_uid
                ),
            )
            if not decision.allowed:
                if decision.reached_threshold:
                    logger.info(
                        "SESSION_HANDOFF_DEFERRED reason={} rows={} history_uid={}",
                        decision.reason(),
                        decision.rows,
                        history_uid,
                    )
                return
            new_uid = conversation_handoff.perform_handoff(
                conf_uid, history_uid, context
            )
            if not new_uid:
                return
            # One continuation for the source: every other tab already on that
            # source joins the SAME target. Switching is synchronous, so no
            # other evaluation can create a sibling between these switches.
            moved: list[str] = []
            for uid in history_clients:
                if uid == client_uid:
                    continue
                other_context = self.client_contexts.get(uid)
                if other_context is None:
                    continue
                if (
                    str(getattr(other_context, "history_uid", "") or "")
                    != history_uid
                ):
                    continue
                if not conversation_handoff.switch_context(other_context, new_uid):
                    logger.warning(
                        "SESSION_HANDOFF_SKIPPED client={} reason=switch-failed",
                        uid,
                    )
                    continue
                moved.append(uid)
            await self._announce_handoff(client_uid, history_uid, new_uid)
            for uid in moved:
                await self._announce_handoff(uid, history_uid, new_uid)
        except Exception as error:
            logger.warning(
                "Hand-off evaluation skipped: type={}", type(error).__name__
            )

    async def _announce_handoff(
        self, client_uid: str, source_uid: str, new_uid: str
    ) -> None:
        """Re-arm one moved tab and tell it about the shared continuation."""
        try:
            await self._cancel_proactive_timer(client_uid)
            await self._activate_proactive_for_history(client_uid, new_uid)
            self._subscriber_registry()[client_uid] = new_uid
            websocket = self.client_connections.get(client_uid)
            if websocket is None:
                return
            # Same event the explicit "new conversation" path sends, so an
            # existing client needs no new handler; `continued_from` is
            # additive information (an older client ignores it).
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "new-history-created",
                        "history_uid": new_uid,
                        "continued_from": source_uid,
                    }
                )
            )
        except Exception as error:
            logger.warning(
                "SESSION_HANDOFF_NOTICE_SKIPPED client={} type={}",
                client_uid,
                type(error).__name__,
            )

    async def _handle_fetch_world_state(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Return the authoritative World/Life snapshot (read-only).

        Used by the optional Life State observability widget. Reconciles
        lazily with the session timezone, persists only when changed, and
        never triggers LLM/provider calls, proactive turns, or schedulers.
        """
        context = self.client_contexts.get(client_uid)
        if context is None:
            return
        self._update_user_timezone(context, data)
        try:
            # Read-only widget path: reconcile time but never write an
            # autonomous decision (decide=False).
            snapshot = load_and_reconcile_world_state(
                context.character_config.conf_uid,
                tz=context.user_timezone,
                decide=False,
            )
            payload = {
                "type": "world-state",
                "location": snapshot.location,
                "activity": snapshot.activity,
                "energy": snapshot.energy,
                "mood": snapshot.mood,
                "time_context": snapshot.time_context,
                "activity_started_at": snapshot.activity_started_at,
                "last_update_at": snapshot.last_update_at,
            }
        except Exception as error:
            logger.warning("World state fetch skipped: type={}", type(error).__name__)
            payload = {"type": "world-state", "error": "unavailable"}
        await websocket.send_text(json.dumps(payload))

    async def _handle_fetch_configs(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Handle fetching available configurations"""
        context = self.client_contexts[client_uid]
        config_files = scan_config_alts_directory(context.system_config.config_alts_dir)
        await websocket.send_text(
            json.dumps({"type": "config-files", "configs": config_files})
        )

    async def _handle_config_switch(
        self, websocket: WebSocket, client_uid: str, data: dict
    ):
        """Handle switching to a different configuration"""
        config_file_name = data.get("file")
        if config_file_name:
            await self._pause_proactive_for_maintenance(client_uid)
            context = self.client_contexts[client_uid]
            try:
                await context.handle_config_switch(websocket, config_file_name)
                self._proactive_machines.pop(client_uid, None)
                self._proactive_states.pop(client_uid, None)
            finally:
                await self._resume_proactive_after_maintenance(client_uid, context)

    async def _handle_fetch_backgrounds(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Handle fetching available background images"""
        bg_files = scan_bg_directory()
        await websocket.send_text(
            json.dumps({"type": "background-files", "files": bg_files})
        )

    async def _handle_voice_output_toggle(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Set the session Voice Output (TTS synthesis) enabled state.

        When OFF the backend skips ElevenLabs/audio synthesis entirely and
        sends text-only display payloads, so no credits are consumed.
        Confirms the authoritative state back to the client and persists
        durably into the character state.
        """
        context = self.client_contexts.get(client_uid)
        if context is None:
            return
        raw_enabled = data.get("enabled", True)
        if isinstance(raw_enabled, str):
            # bool("false") is True; parse string forms explicitly.
            enabled = raw_enabled.strip().lower() not in (
                "false",
                "0",
                "off",
                "no",
                "",
            )
        else:
            enabled = bool(raw_enabled)
        context.voice_output_enabled = enabled
        char_cfg = getattr(context, "character_config", None)
        conf_uid = getattr(char_cfg, "conf_uid", "default") if char_cfg else "default"
        persisted = set_character_voice_output_enabled(conf_uid, enabled) is not None
        if not persisted:
            # Session state applies now, but do not claim durability:
            # the preference will revert on restart (recovery R-26).
            logger.warning(
                "Voice output preference for conf={} could not be persisted; "
                "session-only until restart",
                conf_uid,
            )
        if hasattr(self, "default_context_cache") and self.default_context_cache:
            self.default_context_cache.voice_output_enabled = enabled

        logger.info(
            "Voice output toggle for client {} (conf={}) -> enabled={}",
            client_uid,
            conf_uid,
            enabled,
        )

        notification = json.dumps(
            {
                "type": "voice-output-state",
                "enabled": enabled,
                "persisted": persisted,
            }
        )
        # Keep concurrent WebSocket sessions sharing this conf_uid synchronized
        for other_uid, other_context in list(self.client_contexts.items()):
            other_char_cfg = getattr(other_context, "character_config", None)
            other_conf = getattr(other_char_cfg, "conf_uid", "default") if other_char_cfg else "default"
            if other_conf == conf_uid:
                other_context.voice_output_enabled = enabled
                other_ws = self.client_connections.get(other_uid)
                if other_ws and other_uid != client_uid:
                    try:
                        await other_ws.send_text(notification)
                    except Exception as err:
                        logger.warning(
                            "Failed to broadcast voice-output-state to client {}: {}",
                            other_uid,
                            err,
                        )

        try:
            await websocket.send_text(notification)
        except Exception as e:
            logger.warning(
                "Failed to send voice-output-state confirmation to client {}: {}",
                client_uid,
                e,
            )

    async def _handle_audio_play_start(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """
        Handle audio playback start notification
        """
        group_members = self.chat_group_manager.get_group_members(client_uid)
        if len(group_members) > 1:
            display_text = data.get("display_text")
            if display_text:
                silent_payload = prepare_audio_payload(
                    audio_path=None,
                    display_text=display_text,
                    actions=None,
                    forwarded=True,
                )
                await self.broadcast_to_group(
                    group_members, silent_payload, exclude_uid=client_uid
                )

    async def _handle_group_info(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Handle group info request"""
        await self.send_group_update(websocket, client_uid)

    async def _handle_init_config_request(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Handle request for initialization configuration"""
        context = self.client_contexts.get(client_uid)
        if not context:
            context = self.default_context_cache

        await websocket.send_text(
            json.dumps(
                {
                    "type": "set-model-and-conf",
                    "model_info": context.live2d_model.model_info if context.live2d_model else {},
                    "conf_name": context.character_config.conf_name,
                    "conf_uid": context.character_config.conf_uid,
                    "client_uid": client_uid,
                }
            )
        )

    async def _handle_heartbeat(
        self, websocket: WebSocket, client_uid: str, data: WSMessage
    ) -> None:
        """Handle heartbeat messages from clients"""
        try:
            await websocket.send_json({"type": "heartbeat-ack"})
        except Exception as e:
            logger.error(f"Error sending heartbeat acknowledgment: {e}")
