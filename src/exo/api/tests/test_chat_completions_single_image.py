# pyright: reportAny=false
"""Regression tests for exo-explore/exo#2643.

A chat completions message whose ``content`` is a SINGLE content part (e.g. one
``ChatCompletionMessageImageUrl``) instead of a list of parts must convert the
same way as a one-element list containing that part.  Before the fix the
single-part branch extracted the image and set ``has_images``, then the
multimodal branch asserted ``isinstance(msg.content, list)`` and raised
AssertionError, failing the whole request.
"""

import asyncio

import pytest

from exo.api.adapters.chat_completions import chat_request_to_text_generation
from exo.api.types import (
    ChatCompletionMessage,
    ChatCompletionMessageImageUrl,
    ChatCompletionMessageText,
    ChatCompletionRequest,
)

_DATA_URL = "data:image/png;base64,aGVsbG8="
_B64_PAYLOAD = "aGVsbG8="


def _request(content: object) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {
            "model": "test-model",
            "messages": [{"role": "user", "content": content}],
        }
    )


def _convert(content: object):
    return asyncio.run(chat_request_to_text_generation(_request(content)))


def _single_image_part() -> ChatCompletionMessageImageUrl:
    return ChatCompletionMessageImageUrl(image_url={"url": _DATA_URL})


def test_single_image_part_content_does_not_crash() -> None:
    """content = one image_url object (not a list) must convert, not assert."""
    params = _convert(_single_image_part())
    assert len(params.images) == 1
    assert str(params.images[0]) == _B64_PAYLOAD


def test_single_image_part_matches_one_element_list() -> None:
    """Single part and a one-element list of it must convert identically."""
    single = _convert(_single_image_part())
    listed = _convert([_single_image_part()])
    assert len(single.images) == 1
    assert len(listed.images) == 1
    assert str(single.images[0]) == str(listed.images[0])
    assert single.chat_template_messages == listed.chat_template_messages
    assert single.input == listed.input


def test_single_image_part_builds_multimodal_template_message() -> None:
    params = _convert(_single_image_part())
    assert params.chat_template_messages is not None
    assert params.chat_template_messages == [
        {"role": "user", "content": [{"type": "image"}]}
    ]
    # The image-only message still yields a user input message with empty text,
    # same as the one-element-list form.
    assert len(params.input) == 1
    assert params.input[0].role == "user"


def test_single_text_part_content_still_works() -> None:
    params = _convert(ChatCompletionMessageText(text="hello"))
    assert params.images == []
    assert params.input[0].content == "hello"
    assert params.chat_template_messages is not None
    dumped = params.chat_template_messages[0]
    assert dumped["role"] == "user"
    assert dumped["content"] == "hello"


def test_mixed_list_with_image_still_works() -> None:
    """Existing list behaviour is unchanged (text + image parts in one list)."""
    params = _convert(
        [
            ChatCompletionMessageText(text="describe this"),
            _single_image_part(),
        ]
    )
    assert len(params.images) == 1
    assert str(params.images[0]) == _B64_PAYLOAD
    assert params.chat_template_messages is not None
    assert params.chat_template_messages == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe this"},
                {"type": "image"},
            ],
        }
    ]


def test_plain_string_content_unchanged() -> None:
    params = _convert("just text")
    assert params.images == []
    assert params.chat_template_messages is not None
    assert params.chat_template_messages[0]["content"] == "just text"
