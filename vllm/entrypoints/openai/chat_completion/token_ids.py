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
message, which are then not tokenized again.

Two rendering modes are supported:

1. **Text templates** (:func:`splice`): the caller supplies ``render``
   (messages -> text) and ``tokenize`` (text -> token IDs). The prompt is the
   previous IDs, less a trailing stop token when replaced, then three parts,
   each tokenized on its own: the missing suffix of the template's closing of
   an assistant message, the rendering of the messages after it, and the
   generation prompt. No token can merge across those boundaries.
2. **Token-ID-native renderers** (:func:`splice_token_ids`), such as
   ``InklingRenderer`` (Inkling 1 / Inkling 2): the caller supplies
   ``render_ids`` (messages -> token IDs directly). The prompt splices in token
   ID space directly, preserving trailing EOS tokens that already match the
   template's closing (e.g. Inkling 2's ``<|end_message|><|content_model_end_sampling|>``)
   without duplicating framing tokens.

In both modes, rendering takes two views of the conversation in which every
assistant message has empty content and no reasoning while keeping its tool
calls: through the newest assistant message without a generation prompt, and
all of it as the request asks; the first must be a prefix of the second.

This module has no vLLM dependencies: the caller supplies ``render``/``tokenize``
or ``render_ids`` (``vllm.renderers.online_renderer``).
"""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# The content of the messages that small renders put in, to find where the
# template puts a message's content.
PLACEHOLDER = "<<vllm-message-content>>"
# Disjoint probe strings for token-ID-native renderers whose last tokens cannot
# merge with each other in any tokenizer.
_PROBE_A = "alpha_1111"
_PROBE_B = "beta_2222"
# Message keys that hold reasoning, which the renders leave out.
_REASONING_KEYS = ("reasoning", "reasoning_content", "thinking")
_SYSTEM_ROLES = frozenset({"system", "developer"})

Render = Callable[[list[dict[str, Any]], bool], Awaitable[str]]
RenderIds = Callable[[list[dict[str, Any]], bool], Awaitable[list[int]]]
Tokenize = Callable[[str], Awaitable[list[int]]]


class TokenIdsError(ValueError):
    """The request's ``prompt_token_ids`` and ``token_ids`` can't stand for
    its messages (HTTP 400)."""


@dataclass(frozen=True)
class Splice:
    """A prompt built from the previous tokens and the new messages.

    ``kept`` is the number of IDs kept of those sent (all of them, or all but
    a trailing stop token); ``prompt_token_ids[kept:]`` are the IDs added for
    this request. The prompt's last ``num_generation_prompt_tokens`` are the
    template's generation prompt.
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


def _prefix_messages(
    messages: Sequence[dict[str, Any]], newest: int
) -> list[dict[str, Any]]:
    """The leading messages used for the prefix guard.

    Includes all consecutive leading system/developer messages (before
    ``newest``), or just the first message when it is not system/developer.
    Templates that insert a control block (such as Inkling 2's reasoning effort
    block) after the leading system messages then emit it at the same position
    as in the full conversation.
    """
    end = 0
    while end < newest and _role(messages[end]) in _SYSTEM_ROLES:
        end += 1
    return list(messages[: max(end, 1)])


def _starts_with(ids: Sequence[int], prefix: Sequence[int]) -> bool:
    return len(ids) >= len(prefix) and list(ids[: len(prefix)]) == list(prefix)


def _ends_with(ids: Sequence[int], tail: Sequence[int]) -> bool:
    return not tail or (
        len(ids) >= len(tail) and list(ids[len(ids) - len(tail) :]) == list(tail)
    )


def _missing_closing(sample: Sequence[int], end_ids: Sequence[int]) -> list[int]:
    """The suffix of ``end_ids`` not already present at the end of ``sample``.

    Handles templates whose assistant closing contains multiple tokens where
    the model already emits earlier closing tokens before EOS (for example,
    Inkling 2 emits ``<|end_message|>`` before ``<|content_model_end_sampling|>``),
    avoiding duplicating ``<|end_message|>`` when closing the sample.
    """
    if not end_ids:
        return []
    limit = min(len(sample), len(end_ids))
    for overlap in range(limit, 0, -1):
        if list(sample[-overlap:]) == list(end_ids[:overlap]):
            return list(end_ids[overlap:])
    return list(end_ids)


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


async def first_message(
    render: Render, messages: Sequence[dict[str, Any]], newest: int = 1
) -> str:
    """What the template renders for the leading prefix message(s): the system
    block (tools, options such as the reasoning effort), then the leading
    system message(s) or first message."""
    return await render(_prefix_messages(messages, newest), False)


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
    """The prompt of a request that sends the previous tokens back, for a
    text-rendering chat template.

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
        start_ids = await tokenize(await first_message(render, blank, newest))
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
    end_ids = await tokenize(end) if end else []
    missing_end = _missing_closing(sample, end_ids)
    middle_ids = await tokenize(middle) if middle else []
    ids = [*prompt_token_ids, *sample, *missing_end, *middle_ids, *tail_ids]
    return Splice(ids, len(prompt_token_ids) + len(sample), len(tail_ids))


async def generation_prompt_ids(
    render_ids: RenderIds, add_generation_prompt: bool
) -> list[int]:
    """The generation prompt's token IDs for a token-ID-native renderer."""
    if not add_generation_prompt:
        return []
    message = [{"role": "user", "content": _PROBE_A}]
    without = await render_ids(message, False)
    with_prompt = await render_ids(message, True)
    if not _starts_with(with_prompt, without):
        raise TokenIdsError(
            "This chat renderer's generation prompt can't be told apart from the "
            "messages before it, which `prompt_token_ids` need."
        )
    return list(with_prompt[len(without) :])


async def closing_ids(render_ids: RenderIds) -> list[int]:
    """The token IDs a token-ID-native renderer emits after an assistant
    message's content (for example ``[<|end_message|>, <|content_model_end_sampling|>]``
    for Inkling)."""
    first = await render_ids(
        [{"role": "user", "content": "x"}, {"role": "assistant", "content": _PROBE_A}],
        False,
    )
    second = await render_ids(
        [{"role": "user", "content": "x"}, {"role": "assistant", "content": _PROBE_B}],
        False,
    )
    if first == second:
        raise TokenIdsError(
            "This chat renderer doesn't show an assistant message's content, so "
            "`prompt_token_ids` and `token_ids` can't stand for it."
        )
    suffix = 0
    limit = min(len(first), len(second))
    while (
        suffix < limit
        and first[len(first) - 1 - suffix] == second[len(second) - 1 - suffix]
    ):
        suffix += 1
    return list(first[len(first) - suffix :]) if suffix else []


async def splice_token_ids(
    messages: Sequence[Any],
    prompt_token_ids: list[int],
    token_ids: list[int],
    *,
    render_ids: RenderIds,
    stop_token_ids: frozenset[int] | set[int],
    add_generation_prompt: bool,
) -> Splice:
    """The prompt of a request that sends the previous tokens back, for a
    token-ID-native renderer (such as ``InklingRenderer``).

    Operates directly in token-ID space without round-tripping through text.
    When ``token_ids`` already ends with the renderer's closing EOS token
    (e.g. Inkling 2's ``<|end_message|><|content_model_end_sampling|>``), all
    sent IDs are kept verbatim (``kept = len(prompt_token_ids) + len(token_ids)``)
    so neither framing tokens nor wire bytes are duplicated.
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
    head_ids = await render_ids(blank[: newest + 1], False)
    whole_ids = await render_ids(blank, add_generation_prompt)
    if not _starts_with(whole_ids, head_ids):
        raise TokenIdsError(
            "The messages through the newest assistant message render otherwise "
            "once the later ones follow, so `prompt_token_ids` and `token_ids` "
            "can't stand for them."
        )
    tail_ids = await generation_prompt_ids(render_ids, add_generation_prompt)
    if not _ends_with(whole_ids, tail_ids):
        without_ids = await render_ids(blank, False)
        if not _starts_with(whole_ids, without_ids):
            raise TokenIdsError(
                "This chat renderer's generation prompt can't be told apart from "
                "the messages, which `prompt_token_ids` need."
            )
        tail_ids = list(whole_ids[len(without_ids) :])
    end_ids = await closing_ids(render_ids)
    if not _ends_with(head_ids, end_ids):
        raise TokenIdsError(
            "This chat renderer ends an assistant message with tool calls otherwise "
            "than without, so `token_ids` can't be followed by its closing."
        )
    if len(head_ids) > len(whole_ids) - len(tail_ids):
        raise TokenIdsError(
            "The generation prompt overlaps the newest assistant message."
        )
    middle_ids = list(whole_ids[len(head_ids) : len(whole_ids) - len(tail_ids)])

    if tail_ids and not _ends_with(prompt_token_ids, tail_ids):
        raise TokenIdsError(
            "`prompt_token_ids` don't end with this renderer's generation prompt: "
            "send the previous request's prompt as its response returned it."
        )
    if newest > 0:
        start_ids = await render_ids(_prefix_messages(blank, newest), False)
        known = len(start_ids) - 1
        if known > 0 and prompt_token_ids[:known] != start_ids[:known]:
            raise TokenIdsError(
                "`prompt_token_ids` don't start as this request renders its first "
                "message (with its tools and options): they belong to another "
                "conversation, or to other tools or options."
            )

    stopped = bool(token_ids) and token_ids[-1] in stop_token_ids
    sample = token_ids[:-1] if stopped else token_ids
    if not token_ids:
        missing_end: list[int] = []
    elif stopped and not sample and end_ids and token_ids[-1] == end_ids[-1]:
        # Sample consists solely of the renderer's closing EOS token.
        missing_end = [token_ids[-1]]
    else:
        missing_end = _missing_closing(sample, end_ids)

    kept = len(prompt_token_ids) + len(sample)
    if stopped and missing_end and missing_end[0] == token_ids[-1]:
        # The dropped stop token matches the next closing token to emit (e.g.
        # Inkling's <|content_model_end_sampling|>); keep it in place so the
        # prefix stays contiguous with the sampled IDs.
        sample = token_ids
        kept += 1
        missing_end = missing_end[1:]

    ids = [*prompt_token_ids, *sample, *missing_end, *middle_ids, *tail_ids]
    return Splice(ids, kept, len(tail_ids))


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


async def count_generation_prompt_ids(
    prompt_token_ids: Sequence[int],
    *,
    render_ids: RenderIds,
    add_generation_prompt: bool,
) -> int | None:
    """``num_generation_prompt_tokens`` for a token-ID-native renderer."""
    try:
        tail_ids = await generation_prompt_ids(render_ids, add_generation_prompt)
    except TokenIdsError:
        return None
    if not tail_ids:
        return 0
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
