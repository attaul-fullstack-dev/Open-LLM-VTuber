import re
from typing import AsyncIterator, Tuple, Callable, List, Union, Dict, Any
from functools import wraps
from .output_types import Actions, SentenceOutput, DisplayText
from ..utils.tts_preprocessor import tts_filter as filter_text
from ..live2d_model import Live2dModel
from ..config_manager import TTSPreprocessorConfig
from ..utils.sentence_divider import SentenceDivider
from ..utils.sentence_divider import SentenceWithTags, TagState, is_think_tag
from loguru import logger

# Reasoning-block spellings providers actually emit. The sentence divider
# normally tags these, but display/TTS/history must stay clean even when a
# block arrives inside one sentence (variant spelling, attributes, split
# across the divider's view, or an unclosed block at end of stream).
# A stream that ends mid-tag ("... <thi") must not render the fragment.
_THINK_PREFIXES = sorted(
    {
        name[:i]
        for name in ("think", "thinking", "reasoning")
        for i in range(1, len(name) + 1)
    },
    key=len,
    reverse=True,
)
_THINK_PARTIAL_TAIL_RE = re.compile(
    r"<\s*/?\s*(?:" + "|".join(_THINK_PREFIXES) + r")\s*$",
    re.IGNORECASE,
)


_THINK_ANY_TAG_RE = re.compile(
    r"<\s*(/?)\s*(?:think|thinking|reasoning)\b[^>]*?(/?)\s*>",
    re.IGNORECASE,
)


def strip_think_blocks(text: str) -> str:
    """Remove reasoning blocks (closed, unclosed, self-closing, variants).

    Normal text before/after a closed block survives. An unclosed block
    swallows the rest of the string: that text was reasoning, never speech.
    Depth counting keeps nested blocks from leaking their tail.
    """
    source = str(text or "")
    out: List[str] = []
    depth = 0
    pos = 0
    for match in _THINK_ANY_TAG_RE.finditer(source):
        if depth == 0:
            out.append(source[pos : match.start()])
        if match.group(1):  # closing tag
            depth = max(0, depth - 1)
        elif not match.group(2):  # opening tag (not self-closing)
            depth += 1
        pos = match.end()
    if depth == 0:
        out.append(source[pos:])
    cleaned = "".join(out)
    cleaned = _THINK_PARTIAL_TAIL_RE.sub("", cleaned)
    return cleaned


def sentence_divider(
    faster_first_response: bool = True,
    segment_method: str = "pysbd",
    valid_tags: List[str] = None,
):
    """
    Decorator that transforms token stream into sentences with tags

    Args:
        faster_first_response: bool - Whether to enable faster first response
        segment_method: str - Method for sentence segmentation
        valid_tags: List[str] - List of valid tags to process
    """

    def decorator(
        func: Callable[
            ..., AsyncIterator[Union[str, Dict[str, Any]]]
        ],  # Expects str or dict
    ) -> Callable[
        ..., AsyncIterator[Union[SentenceWithTags, Dict[str, Any]]]
    ]:  # Yields SentenceWithTags or dict
        @wraps(func)
        async def wrapper(
            *args, **kwargs
        ) -> AsyncIterator[Union[SentenceWithTags, Dict[str, Any]]]:
            divider = SentenceDivider(
                faster_first_response=faster_first_response,
                segment_method=segment_method,
                valid_tags=valid_tags or [],
            )
            stream_from_func = func(*args, **kwargs)

            # Process the mixed stream using the updated SentenceDivider
            async for item in divider.process_stream(stream_from_func):
                if isinstance(item, SentenceWithTags):
                    logger.debug(
                        "sentence_divider yielding sentence (chars={})",
                        len(item.text),
                    )
                elif isinstance(item, dict):
                    logger.debug(
                        "sentence_divider yielding dict (keys={})",
                        len(item.keys()),
                    )
                yield item  # Yield either SentenceWithTags or dict
            # Flushing is handled within divider.process_stream

        return wrapper

    return decorator


def actions_extractor(live2d_model: Live2dModel):
    """
    Decorator that extracts actions from sentences, passing through dicts.
    """

    def decorator(
        func: Callable[
            ..., AsyncIterator[Union[SentenceWithTags, Dict[str, Any]]]
        ],  # Input type hint
    ) -> Callable[
        ..., AsyncIterator[Union[Tuple[SentenceWithTags, Actions], Dict[str, Any]]]
    ]:  # Output type hint
        @wraps(func)
        async def wrapper(
            *args, **kwargs
        ) -> AsyncIterator[
            Union[Tuple[SentenceWithTags, Actions], Dict[str, Any]]
        ]:  # Yield type hint
            stream = func(*args, **kwargs)
            async for item in stream:
                if isinstance(item, SentenceWithTags):
                    sentence = item
                    actions = Actions()
                    # Only extract emotions for non-tag text. Reasoning
                    # content must not drive the avatar either: INSIDE
                    # sentences previously reached emotion extraction.
                    if not any(
                        tag.state in [TagState.START, TagState.END]
                        or is_think_tag(tag.name)
                        for tag in sentence.tags
                    ):
                        expressions = (
                            live2d_model.extract_emotion(sentence.text)
                            if live2d_model is not None
                            else None
                        )
                        if expressions:
                            actions.expressions = expressions
                        # Stage 4: also carry the semantic emotion labels so the
                        # frontend can map them to avatar facial states cleanly
                        # (the legacy index alone is lossy / mis-mapped).
                        # Guarded with hasattr so any test/model double that
                        # only implements the legacy extract_emotion keeps
                        # working; production Live2dModel always has it.
                        emotion_keys: list = []
                        if live2d_model is not None and hasattr(
                            live2d_model, "extract_emotion_keys"
                        ):
                            emotion_keys = live2d_model.extract_emotion_keys(
                                sentence.text
                            )
                            if emotion_keys:
                                actions.emotions = emotion_keys
                        # Emotion markers are extracted as action metadata above
                        # and must NOT leak into visible/persisted text. Strip
                        # them before the downstream display/tts/history
                        # processors consume this sentence, so display text,
                        # TTS reads, and stored history are all clean. This
                        # only touches the raw sentence, never the extracted
                        # emotion labels on ``actions``. Guarded with hasattr so
                        # minimal test doubles that only implement
                        # extract_emotion stay compatible; production
                        # Live2dModel always has it.
                        if hasattr(live2d_model, "remove_emotion_keywords"):
                            sentence.text = live2d_model.remove_emotion_keywords(
                                sentence.text
                            )
                    yield sentence, actions  # Yield the tuple
                elif isinstance(item, dict):
                    # Pass through dictionaries
                    yield item
                else:
                    logger.warning(
                        f"actions_extractor received unexpected type: {type(item)}"
                    )

        return wrapper

    return decorator


def display_processor():
    """
    Decorator that processes text for display, passing through dicts.
    """

    def decorator(
        func: Callable[
            ..., AsyncIterator[Union[Tuple[SentenceWithTags, Actions], Dict[str, Any]]]
        ],  # Input type hint
    ) -> Callable[
        ...,
        AsyncIterator[
            Union[Tuple[SentenceWithTags, DisplayText, Actions], Dict[str, Any]]
        ],
    ]:  # Output type hint
        @wraps(func)
        async def wrapper(
            *args, **kwargs
        ) -> AsyncIterator[
            Union[Tuple[SentenceWithTags, DisplayText, Actions], Dict[str, Any]]
        ]:  # Yield type hint
            stream = func(*args, **kwargs)

            async for item in stream:
                if (
                    isinstance(item, tuple)
                    and len(item) == 2
                    and isinstance(item[0], SentenceWithTags)
                ):
                    sentence, actions = item
                    # Reasoning content is never display/history text: drop
                    # every sentence the divider tagged as think-family
                    # (START/INSIDE/END/SELF_CLOSING alike). Previously only
                    # the boundary sentences became parentheses and the
                    # INSIDE sentences leaked verbatim.
                    if any(is_think_tag(tag.name) for tag in sentence.tags):
                        continue
                    # Defence in depth: a block the divider did not tag
                    # (variant spelling inside one sentence, unclosed tail)
                    # is stripped here so it cannot reach display, TTS, or
                    # the persisted transcript built from display text.
                    text = strip_think_blocks(sentence.text)
                    if not text.strip() and text != sentence.text:
                        continue
                    display = DisplayText(text=text)
                    yield sentence, display, actions  # Yield the tuple
                elif isinstance(item, dict):
                    # Pass through dictionaries
                    yield item
                else:
                    logger.warning(
                        f"display_processor received unexpected type: {type(item)}"
                    )

        return wrapper

    return decorator


def tts_filter(
    tts_preprocessor_config: TTSPreprocessorConfig = None,
):
    """
    Decorator that filters text for TTS, passing through dicts.
    Skips TTS for think tag content.
    """

    def decorator(
        func: Callable[
            ...,
            AsyncIterator[
                Union[Tuple[SentenceWithTags, DisplayText, Actions], Dict[str, Any]]
            ],
        ],  # Input type hint
    ) -> Callable[
        ..., AsyncIterator[Union[SentenceOutput, Dict[str, Any]]]
    ]:  # Output type hint
        @wraps(func)
        async def wrapper(
            *args, **kwargs
        ) -> AsyncIterator[Union[SentenceOutput, Dict[str, Any]]]:  # Yield type hint
            stream = func(*args, **kwargs)
            config = tts_preprocessor_config or TTSPreprocessorConfig()

            async for item in stream:
                if (
                    isinstance(item, tuple)
                    and len(item) == 3
                    and isinstance(item[1], DisplayText)
                ):
                    sentence, display, actions = item
                    if any(is_think_tag(tag.name) for tag in sentence.tags):
                        tts = ""
                    else:
                        tts = filter_text(
                            text=strip_think_blocks(display.text),
                            remove_special_char=config.remove_special_char,
                            ignore_brackets=config.ignore_brackets,
                            ignore_parentheses=config.ignore_parentheses,
                            ignore_asterisks=config.ignore_asterisks,
                            ignore_angle_brackets=config.ignore_angle_brackets,
                        )

                    logger.debug(
                        "Agent output transformed (display_chars={}, tts_chars={})",
                        len(display.text),
                        len(tts),
                    )

                    yield SentenceOutput(
                        display_text=display,
                        tts_text=tts,
                        actions=actions,
                    )
                elif isinstance(item, dict):
                    # Pass through dictionaries
                    yield item
                else:
                    logger.warning(f"tts_filter received unexpected type: {type(item)}")

        return wrapper

    return decorator
