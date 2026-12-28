import asyncio
import json
from typing import Dict, Optional, Callable

import numpy as np
from fastapi import WebSocket
from loguru import logger

from ..chat_group import ChatGroupManager
from ..chat_history_manager import load_message_snapshot, store_message
from ..service_context import ServiceContext
from .group_conversation import process_group_conversation
from .single_conversation import process_single_conversation
from .conversation_utils import EMOJI_LIST, safe_send, sanitize_images
from .types import GroupConversationState
from prompts import prompt_loader


async def handle_conversation_trigger(
    msg_type: str,
    data: dict,
    client_uid: str,
    context: ServiceContext,
    websocket: WebSocket,
    client_contexts: Dict[str, ServiceContext],
    client_connections: Dict[str, WebSocket],
    chat_group_manager: ChatGroupManager,
    received_data_buffers: Dict[str, np.ndarray],
    current_conversation_tasks: Dict[str, Optional[asyncio.Task]],
    broadcast_to_group: Callable,
    detached_turns: Optional[Dict[str, asyncio.Task]] = None,
    on_turn_complete: Optional[Callable[[str, str, asyncio.Task], None]] = None,
) -> None:
    """Handle triggers that start a conversation

    ``on_turn_complete`` (optional) is notified as a done-callback AFTER an
    individual turn task finishes: ``(client_uid, history_uid, task)``. It is
    the only point where a conversation boundary exists, so work that may not
    run mid-turn (the cross-transcript hand-off) hangs off it. Nothing here
    changes what the turn does; a missing callback leaves the old behaviour
    byte-for-byte intact.
    """
    metadata = None

    if msg_type == "ai-speak-signal":
        try:
            # Get proactive speak prompt from config
            prompt_name = "proactive_speak_prompt"
            prompt_file = context.system_config.tool_prompts.get(prompt_name)
            if prompt_file:
                user_input = prompt_loader.load_util(prompt_file)
            else:
                logger.warning("Proactive speak prompt not configured, using default")
                user_input = "Please say something."
        except Exception as e:
            logger.error(f"Error loading proactive speak prompt: {e}")
            user_input = "Please say something."

        # Add metadata to indicate this is a proactive speak request
        # that should be skipped in both memory and history
        metadata = {
            "proactive_speak": True,
            "skip_memory": True,  # Skip storing in AI's internal memory
            "skip_history": True,  # Skip storing in local conversation history
        }

        await websocket.send_text(
            json.dumps(
                {
                    "type": "full-text",
                    "text": "AI wants to speak something...",
                }
            )
        )
    elif msg_type == "text-input":
        user_input = data.get("text", "")
        metadata = {
            "latency_request_id": data.get("request_id"),
            "client_user_send_ms": data.get("client_user_send_ms"),
            "client_websocket_send_ms": data.get("client_websocket_send_ms"),
        }
    else:  # mic-audio-end
        user_input = received_data_buffers[client_uid]
        received_data_buffers[client_uid] = np.array([])
        if isinstance(user_input, np.ndarray) and user_input.size == 0:
            # Empty voice turn (silence/misfire/double-end): never start
            # a ghost conversation on zero audio.
            logger.info("Ignoring empty mic-audio-end: no audio buffered")
            return

    images = data.get("images")
    # Multi-attachment gate: validate every file independently, keep the
    # valid subset in order, and report each skip to the sender by name.
    # The turn below (single or group path) always receives the sanitized
    # list, so one bad file can never poison its siblings.
    request_id = (metadata or {}).get("latency_request_id")
    images, image_errors = sanitize_images(images, request_id=request_id)
    if image_errors:
        skipped = ", ".join(
            f"{err['name']} ({err['reason']})" for err in image_errors
        )
        await safe_send(
            websocket.send_text,
            json.dumps(
                {
                    "type": "error",
                    "message": f"Skipped {len(image_errors)} attachment(s): {skipped}",
                }
            ),
        )
    session_emoji = np.random.choice(EMOJI_LIST)

    group = chat_group_manager.get_client_group(client_uid)
    if group and len(group.members) > 1:
        # Use group_id as task key for group conversations. Same
        # one-active-turn rule as the single path: cancel the in-flight
        # group turn so a new trigger is never silently dropped and two
        # turns never run in parallel.
        task_key = group.group_id
        previous = current_conversation_tasks.get(task_key)
        if previous is not None and not previous.done():
            logger.info(
                "Cancelling in-flight group turn for new trigger: group_id={}",
                task_key,
            )
            previous.cancel()
        else:
            logger.info(f"Starting new group conversation for {task_key}")

        current_conversation_tasks[task_key] = asyncio.create_task(
            process_group_conversation(
                client_contexts=client_contexts,
                client_connections=client_connections,
                broadcast_func=broadcast_to_group,
                group_members=group.members,
                initiator_client_uid=client_uid,
                user_input=user_input,
                images=images,
                session_emoji=session_emoji,
                metadata=metadata,
            )
        )
    else:
        # Use client_uid as task key for individual conversations.
        # ONE ACTIVE TURN PER CLIENT: cancel any in-flight turn first so a
        # new trigger never runs parallel to the old one (no duplicate
        # history, no interleaved TTS). The cancelled task cleans its own
        # TTS queue in `finally` and stores no AI response (CancelledError
        # skips the persist step); already-sent audio cannot be recalled.
        previous = current_conversation_tasks.get(client_uid)
        if previous is not None and not previous.done():
            logger.info("Cancelling in-flight turn for new trigger")
            previous.cancel()
        turn_history_uid = getattr(context, "history_uid", "") or ""
        # A turn detached by a mid-turn disconnect (see handle_disconnect)
        # keeps running so its response still persists. If THIS trigger
        # targets the same history, wait for the orphan first: two turns
        # must never persist into one transcript concurrently.
        # Same-client replacement above already cancelled, so anything
        # awaited here belongs to a dead connection or to ANOTHER tab viewing
        # the same session. A history is shared state: the second tab queues
        # behind the first instead of interleaving two writers.
        preceding_turns: list[asyncio.Task] = []
        seen_turns: set[int] = set()
        if turn_history_uid and detached_turns is not None:
            orphan = detached_turns.get(turn_history_uid)
            if orphan is not None and not orphan.done():
                preceding_turns.append(orphan)
                seen_turns.add(id(orphan))
        for other_key, other_task in list(current_conversation_tasks.items()):
            if (
                other_key != client_uid
                and other_task is not None
                and not other_task.done()
                and turn_history_uid
                and getattr(other_task, "_olv_history_uid", "")
                == turn_history_uid
            ):
                if id(other_task) in seen_turns:
                    continue
                preceding_turns.append(other_task)
                seen_turns.add(id(other_task))
        for preceding_task in preceding_turns:
            logger.info(
                "Queued behind an in-flight turn on the same history "
                "(task={} detached={})",
                id(preceding_task),
                bool(getattr(preceding_task, "_olv_detached", False)),
            )

        async def _run_turn():
            # The preceding-turn wait happens INSIDE the turn task on purpose.
            # If it ran before the task existed, a disconnect during the wait
            # would abandon the trigger and silently drop the user's message.
            # Here the task is already owned by current_conversation_tasks, so
            # handle_disconnect can detach it like any other in-flight turn.
            if preceding_turns:
                # Accepted but queued: tell the UI immediately so it shows
                # thinking instead of sitting idle with no feedback until the
                # earlier turn drains. Best-effort (dead socket fails
                # silently). Deliberately NOT a chain-start: nothing is
                # cleared and no new bubble starts; the real chain-start still
                # opens the turn when process_single_conversation begins.
                try:
                    await safe_send(
                        websocket.send_text,
                        json.dumps(
                            {
                                "type": "control",
                                "text": "conversation-turn-queued",
                                "history_uid": turn_history_uid,
                            }
                        ),
                    )
                except Exception:
                    pass
            for preceding_task in preceding_turns:
                logger.info(
                    "Waiting for an in-flight turn on the same history "
                    "before starting the new trigger"
                )
                try:
                    await asyncio.shield(preceding_task)
                except asyncio.CancelledError:
                    # Our own cancellation must propagate; the preceding
                    # turn itself may legitimately have been cancelled.
                    if preceding_task.cancelled():
                        continue
                    raise
                except Exception as error:
                    # A dead turn never blocks the new one.
                    logger.debug(
                        "Preceding turn finished with: type={}",
                        type(error).__name__,
                    )
            # Every send in this turn is best-effort. A turn can outlive its
            # socket (mid-turn disconnect, or queued behind an orphan), and a
            # dead socket must never abort the turn before the assistant
            # response is persisted.
            async def _best_effort_send(payload: str) -> None:
                await safe_send(websocket.send_text, payload)

            return await process_single_conversation(
                context=context,
                websocket_send=_best_effort_send,
                client_uid=client_uid,
                user_input=user_input,
                images=images,
                session_emoji=session_emoji,
                metadata=metadata,
            )

        new_task = asyncio.create_task(_run_turn())
        # Lifecycle tags (same task object, no new structures): what session
        # this turn belongs to, and whether its owner disconnected mid-turn.
        new_task._olv_single_turn = True
        new_task._olv_history_uid = turn_history_uid
        new_task._olv_detached = False
        current_conversation_tasks[client_uid] = new_task
        if on_turn_complete is not None:
            # Done-callback, not an inline call: it runs exactly when this turn
            # is over (cancelled ones included, so the callback must check).
            new_task.add_done_callback(
                lambda finished, uid=client_uid, history=turn_history_uid: _notify_turn_complete(
                    on_turn_complete, uid, history, finished
                )
            )


def _notify_turn_complete(
    callback: Callable[[str, str, asyncio.Task], None],
    client_uid: str,
    history_uid: str,
    task: asyncio.Task,
) -> None:
    """Run one turn-completion notification; a failure must never escape.

    Done-callbacks run after the turn already finished, so raising here could
    only surface as an unhandled callback error -- never as a turn failure.
    """
    try:
        callback(client_uid, history_uid, task)
    except Exception as error:
        logger.warning(
            "Turn-complete notification skipped: type={}", type(error).__name__
        )


async def handle_individual_interrupt(
    client_uid: str,
    current_conversation_tasks: Dict[str, Optional[asyncio.Task]],
    context: ServiceContext,
    heard_response: str,
):
    if client_uid not in current_conversation_tasks:
        return
    task = current_conversation_tasks[client_uid]
    if task is not None and task.done():
        # The turn already finished and persisted its canonical row (or
        # failed on its own). An interrupt arriving now must not append a
        # duplicate ai row or a marker for a turn that was not cut short,
        # and must not truncate the agent's memory to the heard prefix.
        logger.info("Interrupt for already-finished turn ignored (no rows added)")
        return
    msg_id = str(getattr(task, "_olv_msg_id", "") or "") if task else ""
    if task and not task.done():
        task.cancel()
        # Await the cancellation (bounded) BEFORE touching history: the
        # turn's own abort path restores its provisional row to the
        # accepted prefix, and appending rows while it is still unwinding
        # raced that write and duplicated the ai row.
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=5)
        except asyncio.CancelledError:
            if not task.cancelled():
                raise  # our own cancellation, not the turn's
        except asyncio.TimeoutError:
            logger.warning(
                "Interrupted turn did not stop within 5s; proceeding to "
                "history bookkeeping without it"
            )
        except Exception as error:
            logger.debug(
                "Interrupted turn finished with: type={}", type(error).__name__
            )
        logger.info("🛑 Conversation task was successfully interrupted")

    try:
        context.agent_engine.handle_interrupt(heard_response)
    except Exception as e:
        logger.error(f"Error handling interrupt: {e}")

    if context.history_uid:
        conf_uid = context.character_config.conf_uid
        # Only persist the AI turn when something was actually spoken. The
        # client sends `interrupt-signal` when a new message arrives
        # mid-turn, so an interrupt raised before the first sentence leaves
        # `heard_response` empty; storing that produced an empty assistant
        # turn in the transcript (fed back into the next LLM context and
        # rendered as a blank bubble). Same guard as the normal completion
        # path in single_conversation (`if ... and full_response`). The
        # "[Interrupted by user]" marker is always kept so the transcript
        # still records that the turn was cut short.
        #
        # If the turn already persisted its provisional row under its
        # msg_id (persist-before-send), that row IS the heard prefix:
        # appending heard_response again duplicated the ai row. Only store
        # when no such row exists, and then under the same msg_id so a
        # later retry upserts instead of appending.
        already_persisted = False
        if msg_id:
            readable, previous = load_message_snapshot(
                conf_uid, context.history_uid, "ai", msg_id
            )
            already_persisted = bool(
                readable and previous is not None and str(previous.get("content") or "").strip()
            )
        if heard_response and heard_response.strip() and not already_persisted:
            store_message(
                conf_uid=conf_uid,
                history_uid=context.history_uid,
                role="ai",
                content=heard_response,
                name=context.character_config.character_name,
                avatar=context.character_config.avatar,
                msg_id=msg_id or None,
            )
        store_message(
            conf_uid=conf_uid,
            history_uid=context.history_uid,
            role="system",
            content="[Interrupted by user]",
        )


async def handle_group_interrupt(
    group_id: str,
    heard_response: str,
    current_conversation_tasks: Dict[str, Optional[asyncio.Task]],
    chat_group_manager: ChatGroupManager,
    client_contexts: Dict[str, ServiceContext],
    broadcast_to_group: Callable,
) -> None:
    """Handles interruption for a group conversation"""
    task = current_conversation_tasks.get(group_id)
    if not task or task.done():
        return

    # Get state and speaker info before cancellation
    state = GroupConversationState.get_state(group_id)
    current_speaker_uid = state.current_speaker_uid if state else None

    # Get context from current speaker
    context = None
    group = chat_group_manager.get_group_by_id(group_id)
    if current_speaker_uid:
        context = client_contexts.get(current_speaker_uid)
        logger.info(f"Found current speaker context for {current_speaker_uid}")
    if not context and group and group.members:
        logger.warning(f"No context found for group {group_id}, using first member")
        context = client_contexts.get(next(iter(group.members)))

    # Now cancel the task
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        logger.info(f"🛑 Group conversation {group_id} cancelled successfully.")

    current_conversation_tasks.pop(group_id, None)
    GroupConversationState.remove_state(group_id)  # Clean up state after we've used it

    # Store messages with speaker info
    if context and group:
        for member_uid in group.members:
            if member_uid in client_contexts:
                try:
                    member_ctx = client_contexts[member_uid]
                    member_ctx.agent_engine.handle_interrupt(heard_response)
                    # Skip empty assistant turns (see the individual path for
                    # the rationale); the interruption marker is always stored.
                    if heard_response and heard_response.strip():
                        store_message(
                            conf_uid=member_ctx.character_config.conf_uid,
                            history_uid=member_ctx.history_uid,
                            role="ai",
                            content=heard_response,
                            name=context.character_config.character_name,
                            avatar=context.character_config.avatar,
                        )
                    store_message(
                        conf_uid=member_ctx.character_config.conf_uid,
                        history_uid=member_ctx.history_uid,
                        role="system",
                        content="[Interrupted by user]",
                    )
                except Exception as e:
                    logger.error(f"Error handling interrupt for {member_uid}: {e}")

    await broadcast_to_group(
        list(group.members),
        {
            "type": "interrupt-signal",
            "text": "conversation-interrupted",
        },
    )
