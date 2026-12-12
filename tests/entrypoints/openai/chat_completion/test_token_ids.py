# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The previous tokens in a chat request (``prompt_token_ids`` and ``token_ids``):
the prompt that ``token_ids.splice`` and ``token_ids.splice_token_ids`` build
from them, their checks, and the counts of the generation prompt and the stop.

Text templates are rendered with jinja2 as ``apply_chat_template`` does, and a
stand-in tokenizer gives each special token and each other character an id of
its own, so that the parts' boundaries show. Token-ID-native tests run directly
against ``vllm.renderers.inkling_encoding`` (Inkling 1 and Inkling 2)."""

import asyncio
import json
import re

import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment

from vllm.entrypoints.openai.chat_completion.token_ids import (
    TokenIdsError,
    count_generation_prompt,
    count_generation_prompt_ids,
    count_stop_tokens,
    prompt_logprobs_offset,
    splice,
    splice_token_ids,
)
from vllm.renderers.inkling_encoding import (
    CONTENT_INVOKE_TOOL_JSON,
    CONTENT_MODEL_END_SAMPLING,
    CONTENT_TEXT,
    CONTENT_THINKING,
    END_MESSAGE,
    MESSAGE_MODEL,
    SPECIAL_TOKEN_SPELLINGS,
    render_inkling2_messages,
    render_inkling_messages,
)

SPECIAL = [
    "<|im_start|>",
    "<|im_end|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|observation|>",
    "[gMASK]",
    "<|message_system|>",
    "<|message_user|>",
    "<|message_model|>",
    "<|message_tool|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
]
CALLS = (
    "{% for tc in m.tool_calls or [] %}"
    "<tool_call>{{ tc.function.name }}</tool_call>{% endfor %}"
)

# ChatML: a message ends with <|im_end|> and a newline, which the model samples
# as its stop (<|im_end|>) without the newline.
CHATML = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n"
    "{% if m.content %}{{ m.content }}{% endif %}" + CALLS + "<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
# GLM-like: no closing; the next role tag ends a message, and the model samples
# it as its stop.
GLM = (
    "[gMASK]{% for m in messages %}"
    "{% if m.role == 'tool' %}<|observation|>{{ m.content }}"
    "{% else %}<|{{ m.role }}|>"
    "{% if m.role == 'assistant' %}"
    "<think>{{ m.reasoning_content or '' }}</think>{% endif %}"
    "{{ m.content or '' }}" + CALLS + "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|><think>{% endif %}"
)
# Inkling2-like Jinja text template: no generation prompt, model emits
# <|end_message|> before EOS <|content_model_end_sampling|>.
INKLING2_JINJA = (
    "{% set ns = namespace(eff=false) %}"
    "{% for m in messages %}"
    "{% if not ns.eff and m.role != 'system' %}"
    "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
    "{% set ns.eff = true %}{% endif %}"
    "{% if m.role == 'assistant' %}"
    "<|message_model|><|content_text|>{{ m.content or '' }}<|end_message|>"
    "<|content_model_end_sampling|>"
    "{% else %}"
    "<|message_{{ m.role }}|><|content_text|>{{ m.content or '' }}<|end_message|>"
    "{% endif %}{% endfor %}"
    "{% if not ns.eff %}"
    "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
    "{% endif %}"
)


def _environment():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda value, ensure_ascii=False: json.dumps(value)
    return env


_PATTERN = re.compile("|".join(re.escape(token) for token in SPECIAL))


def _encode(text):
    ids, position = [], 0
    for match in _PATTERN.finditer(text):
        ids.extend(1000 + ord(char) for char in text[position : match.start()])
        ids.append(SPECIAL.index(match.group()))
        position = match.end()
    ids.extend(1000 + ord(char) for char in text[position:])
    return ids


def _decode(ids):
    return "".join(SPECIAL[i] if i < 1000 else chr(i - 1000) for i in ids)


def _tools(source, **options):
    template = _environment().from_string(source)

    async def render(messages, add_generation_prompt):
        return template.render(
            messages=messages, add_generation_prompt=add_generation_prompt, **options
        )

    async def tokenize(text):
        return _encode(text)

    return render, tokenize


def _call(number):
    return {
        "id": f"call_{number}",
        "type": "function",
        "function": {"name": "run", "arguments": "{}"},
    }


MESSAGES = [
    {"role": "system", "content": "You are an agent."},
    {"role": "user", "content": "Fix it."},
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Run it.",
        "tool_calls": [_call(1)],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "1 failed"},
]

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "run",
            "description": "Run a shell command",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]


def _splice(source, prompt, sample, messages=MESSAGES, stops=(), **options):
    render, tokenize = _tools(source, **options)
    return asyncio.run(
        splice(
            messages,
            prompt,
            sample,
            render=render,
            tokenize=tokenize,
            stop_token_ids=set(stops),
            add_generation_prompt=True,
        )
    )


def _previous(source):
    """Request 1's prompt, rendered as usual, and the sample after it."""
    render, _ = _tools(source)
    prompt = _encode(asyncio.run(render(MESSAGES[:2], True)))
    return prompt


def test_chatml_ends_the_sample_with_the_templates_closing():
    prompt = _previous(CHATML)
    sample = [*_encode("<tool_call>run</tool_call>"), SPECIAL.index("<|im_end|>")]
    result = _splice(CHATML, prompt, sample, stops=[SPECIAL.index("<|im_end|>")])
    assert result.kept == len(prompt) + len(sample) - 1
    assert result.prompt_token_ids[: result.kept] == prompt + sample[:-1]
    assert _decode(result.prompt_token_ids[result.kept :]) == (
        "<|im_end|>\n<|im_start|>tool\n1 failed<|im_end|>\n<|im_start|>assistant\n"
    )
    generation = _encode("<|im_start|>assistant\n")
    assert result.num_generation_prompt_tokens == len(generation)


def test_glm_replaces_the_sampled_role_tag_with_the_templates():
    prompt = _previous(GLM)
    observation = SPECIAL.index("<|observation|>")
    sample = [*_encode("Run it.</think><tool_call>run</tool_call>"), observation]
    result = _splice(GLM, prompt, sample, stops=[observation])
    assert result.kept == len(prompt) + len(sample) - 1
    assert _decode(result.prompt_token_ids[result.kept :]) == (
        "<|observation|>1 failed<|assistant|><think>"
    )
    # The template renders the sample as it was sampled: the whole render.
    render, _ = _tools(GLM)
    assert result.prompt_token_ids == _encode(asyncio.run(render(MESSAGES, True)))
    assert result.num_generation_prompt_tokens == len(_encode("<|assistant|><think>"))


def test_inkling2_jinja_does_not_duplicate_end_message():
    msgs = [
        {"role": "system", "content": "Sys 1."},
        {"role": "system", "content": "Sys 2."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Next"},
    ]
    render, _ = _tools(INKLING2_JINJA)
    prompt = _encode(asyncio.run(render(msgs[:3], True)))
    eos = SPECIAL.index("<|content_model_end_sampling|>")
    sample = _encode(
        "<|message_model|><|content_text|>Hello<|end_message|><|content_model_end_sampling|>"
    )
    result = _splice(INKLING2_JINJA, prompt, sample, messages=msgs, stops=[eos])
    assert result.prompt_token_ids == _encode(asyncio.run(render(msgs, True)))
    assert result.num_generation_prompt_tokens == 0


def test_a_sample_without_a_stop_keeps_every_id():
    prompt = _previous(GLM)
    sample = _encode("Run it.</think><tool_call>run</tool_call>")  # cut off by length
    result = _splice(GLM, prompt, sample, stops=[SPECIAL.index("<|observation|>")])
    assert result.kept == len(prompt) + len(sample)


def test_ids_that_cant_stand_for_the_messages_are_refused():
    prompt = _previous(GLM)
    sample = [*_encode("ok"), SPECIAL.index("<|observation|>")]
    cases = [
        ("need an assistant message", dict(messages=MESSAGES[:2])),
        ("no message follows it", dict(messages=MESSAGES[:3])),
        (
            "another conversation",
            dict(
                messages=[
                    {"role": "system", "content": "Another agent."},
                    *MESSAGES[1:],
                ]
            ),
        ),
        ("generation prompt", dict(prompt=prompt[:-1])),
        ("non-empty list", dict(prompt=[])),
        ("non-negative", dict(sample=[-1])),
    ]
    for expected, change in cases:
        arguments = dict(prompt=prompt, sample=sample, messages=MESSAGES)
        arguments.update(change)
        with pytest.raises(TokenIdsError, match=expected):
            _splice(GLM, **arguments)


def test_a_template_that_renders_earlier_messages_otherwise_is_refused():
    # The first message renders otherwise once a tool result follows.
    shifting = (
        "{% for m in messages %}{{ m.role }}"
        "{% if messages[-1].role == 'tool' %}!{% endif %};{% endfor %}"
    )
    with pytest.raises(TokenIdsError, match="render otherwise"):
        _splice(shifting, _encode("system;user;"), [7], MESSAGES)


def test_the_generation_prompt_of_a_prompt_rendered_as_usual():
    render, tokenize = _tools(GLM)
    whole = _encode(asyncio.run(render(MESSAGES, True)))

    def count(ids, add_generation_prompt=True):
        return asyncio.run(
            count_generation_prompt(
                ids,
                render=render,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
            )
        )

    assert count(whole) == len(_encode("<|assistant|><think>"))
    assert count(whole[:-1]) is None
    assert count(whole, add_generation_prompt=False) == 0


def test_the_stop_tokens_of_a_sample():
    assert count_stop_tokens("stop", None, [5, 2]) == 1  # EOS
    assert count_stop_tokens("stop", 2, [5, 2]) == 1  # a stop-token id
    assert count_stop_tokens("length", None, [5, 6]) == 0
    assert count_stop_tokens("stop", "</done>", [5, 6]) is None  # a stop string
    assert count_stop_tokens("stop", "</done>", [5, 6], stop_string_tokens=2) == 2
    assert count_stop_tokens("stop", 9, [5, 6]) is None
    assert count_stop_tokens("stop", None, []) == 0


def test_where_prompt_logprobs_start():
    # 9,011 prompt tokens: a whole prefill, a cache hit at 5,632, one at the
    # last token (only the null), and more entries than positions.
    assert prompt_logprobs_offset(9011, 9011) == 0
    assert prompt_logprobs_offset(9011, 9011 - 5632) == 5632
    assert prompt_logprobs_offset(9011, 1) == 9010
    assert prompt_logprobs_offset(9011, 9012) is None
    assert prompt_logprobs_offset(9011, 0) is None


# ── Token-ID-native renderer tests (Inkling 1 & Inkling 2) ────────────────


class _StandInInklingTokenizer:
    """Implements InklingTextTokenizer with unique IDs per special token and
    character so token boundaries are exact and inspectable."""

    def __init__(self) -> None:
        self._specials = {
            token: 200000 + idx
            for idx, token in enumerate(SPECIAL_TOKEN_SPELLINGS)
        }

    def encode_text(self, text: str) -> list[int]:
        return [1000 + ord(ch) for ch in text]

    def encode_special(self, token: str) -> int:
        return self._specials[token]


def _inkling2_renderer(tok, **options):
    async def render_ids(messages, add_generation_prompt):
        del add_generation_prompt
        return render_inkling2_messages(messages, tok, **options)

    return render_ids


def _inkling1_renderer(tok, **options):
    async def render_ids(messages, add_generation_prompt):
        return render_inkling_messages(
            messages, tok, add_generation_prompt=add_generation_prompt, **options
        )

    return render_ids


def test_inkling2_tool_call_splice_keeps_sampled_eos_and_matches_full_render():
    tok = _StandInInklingTokenizer()
    render_ids = _inkling2_renderer(tok, tools=TOOL_SPECS, reasoning_effort=0.9)
    eos = tok.encode_special(CONTENT_MODEL_END_SAMPLING)

    prompt_1 = asyncio.run(render_ids(MESSAGES[:2], True))
    # Model generates thinking + tool_call + <|end_message|> + EOS.
    sample_1 = [
        tok.encode_special(MESSAGE_MODEL),
        tok.encode_special(CONTENT_THINKING),
        *tok.encode_text("Run it."),
        tok.encode_special(END_MESSAGE),
        tok.encode_special(MESSAGE_MODEL),
        *tok.encode_text("run"),
        tok.encode_special(CONTENT_INVOKE_TOOL_JSON),
        *tok.encode_text('{"name":"run","args":{}}'),
        tok.encode_special(END_MESSAGE),
        eos,
    ]
    result = asyncio.run(
        splice_token_ids(
            MESSAGES,
            prompt_1,
            sample_1,
            render_ids=render_ids,
            stop_token_ids={eos},
            add_generation_prompt=True,
        )
    )
    full_2 = asyncio.run(render_ids(MESSAGES, True))
    assert result.prompt_token_ids == full_2
    # EOS matched closing directly, so every sent ID was kept verbatim.
    assert result.kept == len(prompt_1) + len(sample_1)
    assert result.num_generation_prompt_tokens == 0
    # Only the new tool response block was returned after kept.
    assert result.prompt_token_ids[: result.kept] == prompt_1 + sample_1
    assert result.prompt_token_ids[result.kept :] == full_2[len(prompt_1) + len(sample_1) :]


def test_inkling2_preserves_unreformatted_sample_and_multiturn_chain():
    tok = _StandInInklingTokenizer()
    render_ids = _inkling2_renderer(tok, tools=TOOL_SPECS, reasoning_effort=0.7)
    eos = tok.encode_special(CONTENT_MODEL_END_SAMPLING)

    prompt_1 = asyncio.run(render_ids(MESSAGES[:2], True))
    # Non-canonical JSON whitespace in model's own sampled tool call must stay verbatim.
    sample_1 = [
        tok.encode_special(MESSAGE_MODEL),
        *tok.encode_text("run"),
        tok.encode_special(CONTENT_INVOKE_TOOL_JSON),
        *tok.encode_text('{ "name" : "run" , "args" : { } }'),
        tok.encode_special(END_MESSAGE),
        eos,
    ]
    turn_2 = asyncio.run(
        splice_token_ids(
            MESSAGES,
            prompt_1,
            sample_1,
            render_ids=render_ids,
            stop_token_ids={eos},
            add_generation_prompt=True,
        )
    )
    assert turn_2.prompt_token_ids[: len(prompt_1) + len(sample_1)] == prompt_1 + sample_1

    # Turn 3 extends Turn 2 cleanly.
    messages_3 = [
        *MESSAGES,
        {"role": "assistant", "content": "All fixed."},
        {"role": "user", "content": "Thanks!"},
    ]
    sample_2 = [
        tok.encode_special(MESSAGE_MODEL),
        tok.encode_special(CONTENT_TEXT),
        *tok.encode_text("All fixed."),
        tok.encode_special(END_MESSAGE),
        eos,
    ]
    turn_3 = asyncio.run(
        splice_token_ids(
            messages_3,
            turn_2.prompt_token_ids,
            sample_2,
            render_ids=render_ids,
            stop_token_ids={eos},
            add_generation_prompt=True,
        )
    )
    assert turn_3.kept == len(turn_2.prompt_token_ids) + len(sample_2)
    assert turn_3.prompt_token_ids[: turn_3.kept] == turn_2.prompt_token_ids + sample_2
    assert turn_3.num_generation_prompt_tokens == 0


def test_inkling2_length_truncation_and_custom_stop_close_cleanly():
    tok = _StandInInklingTokenizer()
    render_ids = _inkling2_renderer(tok, reasoning_effort=0.9)
    eos = tok.encode_special(CONTENT_MODEL_END_SAMPLING)
    end_msg = tok.encode_special(END_MESSAGE)
    msgs = [
        {"role": "user", "content": "Tell a story."},
        {"role": "assistant", "content": "Once upon"},
        {"role": "user", "content": "Continue."},
    ]
    prompt_1 = asyncio.run(render_ids(msgs[:1], True))

    # Truncated mid-sentence (neither <|end_message|> nor EOS): closes both.
    sample_trunc = [
        tok.encode_special(MESSAGE_MODEL),
        tok.encode_special(CONTENT_TEXT),
        *tok.encode_text("Once upon"),
    ]
    res_trunc = asyncio.run(
        splice_token_ids(
            msgs,
            prompt_1,
            sample_trunc,
            render_ids=render_ids,
            stop_token_ids={eos},
            add_generation_prompt=True,
        )
    )
    assert res_trunc.kept == len(prompt_1) + len(sample_trunc)
    assert res_trunc.prompt_token_ids[res_trunc.kept : res_trunc.kept + 2] == [
        end_msg,
        eos,
    ]
    assert res_trunc.prompt_token_ids == asyncio.run(render_ids(msgs, True))

    # Truncated right after <|end_message|> (before EOS): appends only EOS.
    sample_after_end = [*sample_trunc, end_msg]
    res_after_end = asyncio.run(
        splice_token_ids(
            msgs,
            prompt_1,
            sample_after_end,
            render_ids=render_ids,
            stop_token_ids={eos},
            add_generation_prompt=True,
        )
    )
    assert res_after_end.kept == len(prompt_1) + len(sample_after_end)
    assert res_after_end.prompt_token_ids[res_after_end.kept] == eos
    assert res_after_end.prompt_token_ids == asyncio.run(render_ids(msgs, True))

    # Custom non-EOS stop token: dropped and replaced with clean closing.
    custom_stop = 9999
    sample_custom = [*sample_trunc, custom_stop]
    res_custom = asyncio.run(
        splice_token_ids(
            msgs,
            prompt_1,
            sample_custom,
            render_ids=render_ids,
            stop_token_ids={eos, custom_stop},
            add_generation_prompt=True,
        )
    )
    assert res_custom.kept == len(prompt_1) + len(sample_custom) - 1
    assert custom_stop not in res_custom.prompt_token_ids
    assert res_custom.prompt_token_ids == asyncio.run(render_ids(msgs, True))


def test_inkling2_multiple_leading_system_messages_and_changed_options():
    tok = _StandInInklingTokenizer()
    msgs = [
        {"role": "system", "content": "System A."},
        {"role": "developer", "content": "Developer B."},
        {"role": "user", "content": "Hi."},
        {"role": "assistant", "content": "Hey."},
        {"role": "user", "content": "Bye."},
    ]
    render_hi = _inkling2_renderer(tok, tools=TOOL_SPECS, reasoning_effort=0.9)
    render_lo = _inkling2_renderer(tok, tools=TOOL_SPECS, reasoning_effort=0.2)
    eos = tok.encode_special(CONTENT_MODEL_END_SAMPLING)

    prompt_1 = asyncio.run(render_hi(msgs[:3], True))
    sample_1 = [
        tok.encode_special(MESSAGE_MODEL),
        tok.encode_special(CONTENT_TEXT),
        *tok.encode_text("Hey."),
        tok.encode_special(END_MESSAGE),
        eos,
    ]
    # Multiple leading system/developer messages pass the prefix guard cleanly.
    res = asyncio.run(
        splice_token_ids(
            msgs,
            prompt_1,
            sample_1,
            render_ids=render_hi,
            stop_token_ids={eos},
            add_generation_prompt=True,
        )
    )
    assert res.prompt_token_ids == asyncio.run(render_hi(msgs, True))

    # Changing reasoning_effort between turns is rejected by the prefix guard.
    with pytest.raises(TokenIdsError, match="other tools or options"):
        asyncio.run(
            splice_token_ids(
                msgs,
                prompt_1,
                sample_1,
                render_ids=render_lo,
                stop_token_ids={eos},
                add_generation_prompt=True,
            )
        )


def test_inkling1_splice_and_generation_prompt_count():
    tok = _StandInInklingTokenizer()
    render_ids = _inkling1_renderer(tok, tools=TOOL_SPECS, reasoning_effort=0.9)
    eos = tok.encode_special(CONTENT_MODEL_END_SAMPLING)
    msgs = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello."},
        {"role": "assistant", "content": "Hi!"},
        {"role": "user", "content": "Again."},
    ]
    prompt_1 = asyncio.run(render_ids(msgs[:2], True))
    # Inkling 1 ends prompt with <|message_model|> (1-token generation prompt).
    assert (
        asyncio.run(
            count_generation_prompt_ids(
                prompt_1, render_ids=render_ids, add_generation_prompt=True
            )
        )
        == 1
    )
    # Sample begins right after <|message_model|>.
    sample_1 = [
        tok.encode_special(CONTENT_TEXT),
        *tok.encode_text("Hi!"),
        tok.encode_special(END_MESSAGE),
        eos,
    ]
    res = asyncio.run(
        splice_token_ids(
            msgs,
            prompt_1,
            sample_1,
            render_ids=render_ids,
            stop_token_ids={eos},
            add_generation_prompt=True,
        )
    )
    assert res.prompt_token_ids == asyncio.run(render_ids(msgs, True))
    assert res.kept == len(prompt_1) + len(sample_1)
    assert res.num_generation_prompt_tokens == 1

    # Inkling 2 generation prompt count is 0.
    render_i2 = _inkling2_renderer(tok, reasoning_effort=0.9)
    prompt_i2 = asyncio.run(render_i2(msgs[:2], True))
    assert (
        asyncio.run(
            count_generation_prompt_ids(
                prompt_i2, render_ids=render_i2, add_generation_prompt=True
            )
        )
        == 0
    )
