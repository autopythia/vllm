# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The previous tokens in a chat request (experiment): ``prompt_token_ids`` and
``token_ids``.

An agent client sends the messages of its conversation with every request,
and the server renders and tokenizes all of them again. A template may render
the previous answer otherwise than it was sampled (without its reasoning, with
its tool-call arguments re-serialized), and the tokenizer may split the text
otherwise near its edges, so the model reads a reconstruction of what it
wrote, and the prefix cache can't hit past the first difference.

With these fields a request carries, besides its messages, the previous
request's whole prompt (``prompt_token_ids``, as its response returned it)
and the newest assistant message's sampled IDs (``token_ids``, as returned,
the stop included). They stand for the messages through the newest assistant
message, which are then not tokenized again. :func:`splice` builds the
prompt: those IDs, less a trailing stop token, which the template's own text
replaces, then three parts, each tokenized on its own: the template's
closing of an assistant message, the rendering of the messages after it,
and the generation prompt. No token can merge across the end of the sample
or the start of the generation prompt.

Rendering takes two texts of the conversation, in which every assistant
message has empty content and no reasoning but keeps its tool calls: the
messages through the newest assistant message without a generation prompt,
and all of them as the request asks. The first must be a prefix of the
second. Small renders give the closing and the generation prompt.

This module has no vLLM dependencies: the caller supplies ``render`` and
``tokenize`` (``vllm.renderers.online_renderer``).
"""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# The content of the messages that small renders put in, to find where the
# template puts a message's content.
PLACEHOLDER = "<<vllm-message-content>>"
# Message keys that hold reasoning, which the renders leave out.
_REASONING_KEYS = ("reasoning", "reasoning_content", "thinking")

Render = Callable[[list[dict[str, Any]], bool], Awaitable[str]]
Tokenize = Callable[[str], Awaitable[list[int]]]


class TokenIdsError(ValueError):
    """The request's ``prompt_token_ids`` and ``token_ids`` can't stand for
    its messages (HTTP 400)."""


@dataclass(frozen=True)
class Splice:
    """A prompt built from the previous tokens and the new messages.

    ``kept`` is the number of IDs kept of those sent (all of them, or all but
    a trailing stop token); ``prompt_token_ids[kept:]`` are the IDs tokenized
    for this request. The prompt's last ``num_generation_prompt_tokens`` are
    the template's generation prompt.
    """

    prompt_token_ids: list[int]
    kept: int
    num_generation_prompt_tokens: int


def check_ids(value: Any, name: str, *, nonempty: bool = False) -> list[int]:
    """A list of token IDs, or TokenIdsError."""
    # bool is an int subclass, hence the exact type check.
    if (
        not isinstance(value, list)
        or (nonempty and not value)
        or any(type(x) is not int or x < 0 for x in value)
    ):
        raise TokenIdsError(
            f"`{name}` must be a {'non-empty ' if nonempty else ''}list of "
            "non-negative integers."
        )
    return value


def _role(message: Any) -> Any:
    return message.get("role") if isinstance(message, Mapping) else None


def newest_assistant(messages: Sequence[Any]) -> int:
    """The index of the newest assistant message, which the IDs end with."""
    for index in range(len(messages) - 1, -1, -1):
        if _role(messages[index]) == "assistant":
            return index
    raise TokenIdsError(
        "`prompt_token_ids` and `token_ids` need an assistant message among the "
        "messages: the IDs stand for the messages through the newest one."
    )


def blanked(messages: Sequence[Any]) -> list[dict[str, Any]]:
    """The messages as the renders take them: assistant messages with empty
    content and no reasoning, their tool calls kept (later tool results are
    rendered after them by their IDs)."""
    out = []
    for message in messages:
        message = dict(message)
        if message.get("role") == "assistant":
            message["content"] = ""
            for key in _REASONING_KEYS:
                message.pop(key, None)
        out.append(message)
    return out


async def generation_prompt(render: Render, add_generation_prompt: bool) -> str:
    """The template's generation prompt, from a render of one message with and
    without it; empty without ``add_generation_prompt``."""
    if not add_generation_prompt:
        return ""
    message = [{"role": "user", "content": PLACEHOLDER}]
    without = await render(message, False)
    with_prompt = await render(message, True)
    if not with_prompt.startswith(without):
        raise TokenIdsError(
            "This chat template's generation prompt can't be told apart from the "
            "messages before it, which `prompt_token_ids` need."
        )
    return with_prompt[len(without) :]


async def closing(render: Render) -> str:
    """The template's text after an assistant message's content: empty when
    the next message's role tag ends it (GLM), ``<|im_end|>`` and a newline in
    ChatML."""
    text = await render(
        [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": PLACEHOLDER},
        ],
        False,
    )
    position = text.rfind(PLACEHOLDER)
    if position < 0:
        raise TokenIdsError(
            "This chat template doesn't show an assistant message's content, so "
            "`prompt_token_ids` and `token_ids` can't stand for it."
        )
    return text[position + len(PLACEHOLDER) :]


async def first_message(render: Render, messages: Sequence[dict[str, Any]]) -> str:
    """What the template renders for the first message alone: the system
    block (tools, options such as the reasoning effort), then the message,
    usually the system prompt."""
    return await render([messages[0]], False)


def _ends_with(ids: Sequence[int], tail: Sequence[int]) -> bool:
    return not tail or (
        len(ids) >= len(tail) and list(ids[len(ids) - len(tail) :]) == list(tail)
    )


async def splice(
    messages: Sequence[Any],
    prompt_token_ids: list[int],
    token_ids: list[int],
    *,
    render: Render,
    tokenize: Tokenize,
    stop_token_ids: frozenset[int] | set[int],
    add_generation_prompt: bool,
) -> Splice:
    """The prompt of a request that sends the previous tokens back.

    ``render(messages, add_generation_prompt)`` renders messages to text
    with the request's template, tools and options; ``tokenize(text)``
    tokenizes a text on its own, without special tokens added.
    ``stop_token_ids`` are the IDs that end a sample (EOS and the stop-token
    IDs): a trailing one in ``token_ids`` is dropped, since the template
    writes its own text there.
    """
    check_ids(prompt_token_ids, "prompt_token_ids", nonempty=True)
    check_ids(token_ids, "token_ids")
    newest = newest_assistant(messages)
    if newest == len(messages) - 1:
        raise TokenIdsError(
            "`prompt_token_ids` and `token_ids` stand for the messages through the "
            "newest assistant message, and no message follows it."
        )
    blank = blanked(messages)
    head = await render(blank[: newest + 1], False)
    whole = await render(blank, add_generation_prompt)
    if not whole.startswith(head):
        raise TokenIdsError(
            "The messages through the newest assistant message render otherwise "
            "once the later ones follow, so `prompt_token_ids` and `token_ids` "
            "can't stand for them."
        )
    tail = await generation_prompt(render, add_generation_prompt)
    if not whole.endswith(tail):
        # The generation prompt depends on the conversation: render it whole.
        without = await render(blank, False)
        if not whole.startswith(without):
            raise TokenIdsError(
                "This chat template's generation prompt can't be told apart from "
                "the messages, which `prompt_token_ids` need."
            )
        tail = whole[len(without) :]
    end = await closing(render)
    if not head.endswith(end):
        raise TokenIdsError(
            "This chat template ends an assistant message with tool calls otherwise "
            "than without, so `token_ids` can't be followed by its closing."
        )
    if len(head) > len(whole) - len(tail):
        raise TokenIdsError(
            "The generation prompt overlaps the newest assistant message."
        )
    middle = whole[len(head) : len(whole) - len(tail)]

    # Guards: the previous prompt starts as this one's does (the same tools,
    # options and first message) and ends with the generation prompt, which
    # the sample follows.
    tail_ids = await tokenize(tail) if tail else []
    if tail_ids and not _ends_with(prompt_token_ids, tail_ids):
        raise TokenIdsError(
            "`prompt_token_ids` don't end with this template's generation prompt: "
            "send the previous request's prompt as its response returned it."
        )
    if newest > 0:
        start_ids = await tokenize(await first_message(render, blank))
        # Its last token may merge with what follows it.
        known = len(start_ids) - 1
        if known > 0 and prompt_token_ids[:known] != start_ids[:known]:
            raise TokenIdsError(
                "`prompt_token_ids` don't start as this request renders its first "
                "message (with its tools and options): they belong to another "
                "conversation, or to other tools or options."
            )

    stopped = bool(token_ids) and token_ids[-1] in stop_token_ids
    sample = token_ids[:-1] if stopped else token_ids
    parts = []
    for text in (end, middle):
        if text:
            parts.extend(await tokenize(text))
    ids = [*prompt_token_ids, *sample, *parts, *tail_ids]
    return Splice(ids, len(prompt_token_ids) + len(sample), len(tail_ids))


async def count_generation_prompt(
    prompt_token_ids: Sequence[int],
    *,
    render: Render,
    tokenize: Tokenize,
    add_generation_prompt: bool,
) -> int | None:
    """``num_generation_prompt_tokens`` of a prompt rendered as usual: the
    generation prompt's tokens, tokenized on their own, if the prompt ends
    with them; else None."""
    try:
        tail = await generation_prompt(render, add_generation_prompt)
    except TokenIdsError:
        return None
    if not tail:
        return 0
    tail_ids = await tokenize(tail)
    return len(tail_ids) if _ends_with(prompt_token_ids, tail_ids) else None


def prompt_logprobs_offset(num_prompt_tokens: int, num_entries: int) -> int | None:
    """``prompt_logprobs_offset``: the prompt position of a response's first
    ``prompt_logprobs`` entry, where the last prefill of the prompt began.

    The list is a null for that position, then a row for each later position
    that the prefill scored (Model Runner V2 emits a chunked prefill's rows
    once, after its last chunk), so a cache hit at h makes it h entries
    shorter than the prompt. More entries than positions leave it unknown.
    """
    offset = num_prompt_tokens - num_entries
    return offset if 0 <= offset < max(num_prompt_tokens, 1) else None


def count_stop_tokens(
    finish_reason: str | None,
    stop_reason: int | str | None,
    token_ids: Sequence[int],
    stop_string_tokens: int | None = None,
) -> int | None:
    """``num_stop_tokens``: how many of a sample's last IDs are its stop.

    1 for EOS (``stop_reason`` None) or a stop-token ID, which ends the
    sample's IDs; 0 for ``length`` and the other finishes. For a stop string,
    ``stop_string_tokens`` when the caller knows them, else None.
    """
    if finish_reason != "stop":
        return 0
    if isinstance(stop_reason, str):
        return stop_string_tokens
    if not token_ids:
        return 0
    if stop_reason is None or stop_reason == token_ids[-1]:
        return 1
    return None
