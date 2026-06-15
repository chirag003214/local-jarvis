"""LLM client wrapping the Groq API (OpenAI-compatible) with tool use.

This module implements the OpenAI-compatible *function calling* flow against
Groq's chat completions endpoint:

    1. send_message(): append the user's turn, call the model with the available
       tool schemas (tool_choice="auto"), and inspect the reply.
         - No tool call  -> the model answered directly; return its text.
         - Tool call(s)   -> return the requested tool name + parsed JSON args so
                             the caller can run the tool.
    2. The caller executes the tool locally.
    3. complete_tool_call(): append the assistant's tool-call message and a
       matching `tool` role message (carrying tool_call_id + the result), then
       call the model again to get the final natural-language answer.

`conversation_history` is a plain list of OpenAI-style message dicts and is
mutated in place, which is what gives us multi-turn memory across calls.

For low-latency voice mode, :func:`send_message_streaming` streams the reply
and yields complete sentences as they form (handling tool calls inline), so TTS
can start speaking before the model has finished generating.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Callable, Iterator

import groq

import config

logger = logging.getLogger(__name__)

# A sentence ends at . ! or ? followed by whitespace. We require *actual*
# whitespace (not end-of-buffer) so streaming doesn't split mid-token on things
# like "3.14"; the trailing remainder is flushed when the stream ends.
_STREAM_SENTENCE_RE = re.compile(r".*?[.!?]\s", re.S)

# Backoff base (seconds) and retry budget for transient rate limiting.
# Groq's free tier allows ~30 requests/min, so the occasional 429 is expected.
_MAX_RETRIES = 3
_BACKOFF_BASE = 1.0

# Lazily-created singleton client so we don't read the API key at import time.
_client: groq.Groq | None = None


def get_client() -> groq.Groq:
    """Return a cached Groq client, creating it on first use.

    The API key is read from :mod:`config`, which loads ``GROQ_API_KEY`` from
    the environment / ``.env`` file.
    """
    global _client
    if _client is None:
        config.validate()  # raises a clear error if GROQ_API_KEY is missing
        _client = groq.Groq(api_key=config.GROQ_API_KEY)
    return _client


# ---------------------------------------------------------------------------
# Low-level call with retry / backoff
# ---------------------------------------------------------------------------
def _create_with_retry(
    messages: list[dict], tools: list[dict] | None, stream: bool = False
):
    """Call chat.completions.create with exponential backoff on rate limits.

    Args:
        messages: The full OpenAI-style message history to send.
        tools: Tool schemas to advertise, or None to disable tool use.
        stream: When True, request a streaming response (returns a Stream
            iterator of chunks instead of a single response).

    Returns:
        The raw Groq chat completion response, or a Stream when ``stream=True``.

    Raises:
        groq.RateLimitError: If still rate limited after the retry budget.
        groq.APIError: For other API failures (handled by the callers).
    """
    client = get_client()

    kwargs: dict[str, Any] = {
        "model": config.MODEL,  # "llama-3.3-70b-versatile" — best tool use on free tier
        "messages": messages,
        "stream": stream,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"  # let the model decide whether to call a tool

    last_error: groq.RateLimitError | None = None
    for attempt in range(_MAX_RETRIES):
        try:
            return client.chat.completions.create(**kwargs)
        except groq.RateLimitError as exc:
            # Free tier: 30 req/min. Wait and retry with exponential backoff.
            last_error = exc
            wait = _BACKOFF_BASE * (2 ** attempt)
            logger.warning(
                "Rate limited by Groq; backing off %.1fs (attempt %d/%d)",
                wait,
                attempt + 1,
                _MAX_RETRIES,
            )
            time.sleep(wait)

    # Retry budget exhausted — re-raise so the caller can surface an error.
    assert last_error is not None
    raise last_error


def _parse_response(response) -> dict:
    """Normalize a Groq response into a simple result dict.

    Returns one of:
        {"type": "tool_call", "tool_name", "tool_arguments", "tool_call_id",
         "assistant_message", "raw"}
        {"type": "text", "content", "raw"}
    """
    message = response.choices[0].message

    # The OpenAI-compatible signal for "please run a tool" is message.tool_calls.
    if message.tool_calls:
        # We surface the first call; the full list is preserved on the raw
        # message for callers that want to fan out multiple tools.
        call = message.tool_calls[0]
        return {
            "type": "tool_call",
            "tool_name": call.function.name,
            "tool_arguments": json.loads(call.function.arguments),
            "tool_call_id": call.id,
            "assistant_message": message,  # raw object; carries all tool_calls
            "raw": response,
        }

    return {"type": "text", "content": message.content, "raw": response}


def _assistant_to_dict(message) -> dict:
    """Convert a raw assistant message (with tool_calls) to a history dict.

    The Groq/OpenAI SDK returns rich objects; we serialize the parts we need
    back into the plain dict shape the API expects on the next request.
    """
    return {
        "role": "assistant",
        "content": message.content or "",
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,  # kept as JSON string
                },
            }
            for tc in message.tool_calls
        ],
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def send_message(
    user_text: str,
    conversation_history: list[dict],
    available_tools: list[dict] | None = None,
) -> dict:
    """Send one user turn to the model and inspect the reply.

    Args:
        user_text: The raw text the user typed.
        conversation_history: Running list of OpenAI-style message dicts. This
            is mutated in place to append the user turn (and, when the model
            answers directly, the assistant turn) — giving multi-turn memory.
        available_tools: Tool schemas in OpenAI function-calling format::

                {"type": "function",
                 "function": {"name": ..., "description": ..., "parameters": {...}}}

    Returns:
        A result dict. ``{"type": "tool_call", ...}`` when the model wants to
        run a tool (caller should execute it then call
        :func:`complete_tool_call`), ``{"type": "text", "content": ...}`` for a
        direct answer, or ``{"type": "error", "content": ...}`` on API failure.
    """
    # 1. Record the user's turn in the running history.
    conversation_history.append({"role": "user", "content": user_text})

    # 2. Ask the model, advertising the tools it may call.
    try:
        response = _create_with_retry(conversation_history, available_tools)
    except groq.APIError as exc:
        # RateLimitError (a subclass) reaches here only after retries are spent.
        logger.error("Groq API error in send_message: %s", exc)
        return {"type": "error", "content": f"Groq API error: {exc}"}

    # 3. Inspect the reply for tool calls.
    result = _parse_response(response)

    # 4. No tool call -> it's the final answer; record it for the next turn.
    #    Tool call -> leave history as-is; complete_tool_call() appends the
    #    assistant + tool messages once the caller has run the tool.
    if result["type"] == "text":
        conversation_history.append(
            {"role": "assistant", "content": result["content"]}
        )

    return result


def complete_tool_call(
    conversation_history: list[dict],
    assistant_message,
    tool_call_id: str,
    tool_result: Any,
    available_tools: list[dict] | None = None,
) -> dict:
    """Feed a tool's result back to the model and get the final response.

    Args:
        conversation_history: Running message history (mutated in place).
        assistant_message: The raw assistant message that requested the tool
            (i.e. ``result["assistant_message"]`` from :func:`send_message`).
        tool_call_id: The id of the tool call being answered.
        tool_result: The value returned by running the tool locally.
        available_tools: Tool schemas, in case the model wants to chain another
            tool call off this result.

    Returns:
        The same result-dict shape as :func:`send_message` (``text``,
        ``tool_call`` for a chained call, or ``error``).
    """
    # 1. Append the assistant's tool-call message (must precede the tool reply).
    conversation_history.append(_assistant_to_dict(assistant_message))

    # 2. Append the tool's output as a `tool` role message keyed by call id.
    conversation_history.append(
        {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": str(tool_result),
        }
    )

    # 3. Send the updated history back to get the model's final answer.
    try:
        response = _create_with_retry(conversation_history, available_tools)
    except groq.APIError as exc:
        logger.error("Groq API error in complete_tool_call: %s", exc)
        return {"type": "error", "content": f"Groq API error: {exc}"}

    result = _parse_response(response)
    if result["type"] == "text":
        conversation_history.append(
            {"role": "assistant", "content": result["content"]}
        )

    return result


# ---------------------------------------------------------------------------
# Streaming API (for low-latency voice mode)
# ---------------------------------------------------------------------------
def _extract_sentences(buffer: str) -> tuple[list[str], str]:
    """Pull complete sentences out of a streaming buffer.

    Returns (sentences, remainder) where ``remainder`` is the unfinished tail
    kept for the next chunk.
    """
    sentences: list[str] = []
    last_end = 0
    for match in _STREAM_SENTENCE_RE.finditer(buffer):
        piece = match.group().strip()
        if piece:
            sentences.append(piece)
        last_end = match.end()
    return sentences, buffer[last_end:]


def _accumulate_tool_call(acc: dict[int, dict], delta_tool_call) -> None:
    """Merge a streamed tool_call delta fragment into the accumulator.

    Groq streams tool calls in pieces keyed by ``index``; the id and name arrive
    once and the JSON ``arguments`` string arrives across several chunks.
    """
    idx = delta_tool_call.index
    entry = acc.setdefault(idx, {"id": None, "name": None, "arguments": ""})
    if delta_tool_call.id:
        entry["id"] = delta_tool_call.id
    func = delta_tool_call.function
    if func is not None:
        if func.name:
            entry["name"] = func.name
        if func.arguments:
            entry["arguments"] += func.arguments


def _assistant_tool_call_msg(content: str, acc: dict[int, dict]) -> dict:
    """Build the assistant message (with tool_calls) to append to history."""
    return {
        "role": "assistant",
        "content": content or "",
        "tool_calls": [
            {
                "id": entry["id"],
                "type": "function",
                "function": {
                    "name": entry["name"],
                    "arguments": entry["arguments"] or "{}",
                },
            }
            for _idx, entry in sorted(acc.items())
        ],
    }


def _safe_json(arguments: str) -> dict:
    """Parse a tool-call arguments JSON string, tolerating empty/malformed."""
    if not arguments:
        return {}
    try:
        return json.loads(arguments)
    except (ValueError, TypeError):
        return {}


def send_message_streaming(
    user_text: str,
    conversation_history: list[dict],
    available_tools: list[dict] | None = None,
    execute_tool: Callable[[str, dict], str] | None = None,
    max_tool_rounds: int = 5,
) -> Iterator[str]:
    """Stream a reply, yielding complete sentences as they form.

    Uses Groq's streaming API (``stream=True``). Text deltas are accumulated and
    emitted one sentence at a time so TTS can begin speaking immediately. Tool
    calls are handled inline: the streamed ``delta.tool_calls`` fragments are
    accumulated, executed via ``execute_tool`` once complete, and then streaming
    resumes for the model's final answer.

    ``conversation_history`` is mutated in place (user, assistant, and tool
    messages appended) just like :func:`send_message`.

    Args:
        user_text: The user's message.
        conversation_history: Running OpenAI-style message history.
        available_tools: Tool schemas to advertise (enables tool calls).
        execute_tool: Callable ``(name, args_dict) -> str`` that runs a tool and
            returns its string result. Required if tools may be called.
        max_tool_rounds: Safety cap on consecutive tool-call rounds.

    Yields:
        Complete sentence strings, in order.
    """
    conversation_history.append({"role": "user", "content": user_text})

    rounds = 0
    # Groq's streaming + tools path occasionally emits an invalid function call
    # ("Failed to call a function"). If the very first attempt fails before
    # producing anything, we retry once with tools disabled so the model can at
    # least answer in plain text rather than going silent.
    tools_disabled = False
    while True:
        active_tools = None if tools_disabled else available_tools
        try:
            stream = _create_with_retry(
                conversation_history, active_tools, stream=True
            )
        except groq.APIError as exc:
            logger.error("Groq streaming error: %s", exc)
            yield f"Sorry, I ran into an error: {exc}"
            return

        buffer = ""
        full_text = ""
        tool_calls: dict[int, dict] = {}
        produced = False  # have we emitted text or seen a tool call this round?

        try:
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta

                # Text tokens: accumulate and emit completed sentences.
                content = getattr(delta, "content", None)
                if content:
                    produced = True
                    buffer += content
                    full_text += content
                    sentences, buffer = _extract_sentences(buffer)
                    for sentence in sentences:
                        yield sentence

                # Tool-call fragments: accumulate until the stream completes.
                if getattr(delta, "tool_calls", None):
                    produced = True
                    for fragment in delta.tool_calls:
                        _accumulate_tool_call(tool_calls, fragment)
        except groq.APIError as exc:
            # Recover from a failed tool-streaming attempt by retrying in plain
            # text (once), so the turn produces an answer instead of nothing.
            if not produced and not tools_disabled and available_tools:
                logger.warning(
                    "Groq streaming+tools failed (%s); retrying without tools.",
                    exc,
                )
                tools_disabled = True
                continue
            logger.error("Groq stream interrupted: %s", exc)
            if buffer.strip():
                yield buffer.strip()
            return

        # The model asked to call tools: run them, then resume streaming.
        if tool_calls:
            conversation_history.append(
                _assistant_tool_call_msg(full_text, tool_calls)
            )
            for _idx, entry in sorted(tool_calls.items()):
                args = _safe_json(entry["arguments"])
                if execute_tool is not None:
                    output = execute_tool(entry["name"], args)
                else:
                    output = f"(no tool executor available for '{entry['name']}')"
                conversation_history.append(
                    {
                        "role": "tool",
                        "tool_call_id": entry["id"],
                        "content": str(output),
                    }
                )

            rounds += 1
            if rounds >= max_tool_rounds:
                yield "Stopped: too many chained tool calls."
                return
            continue  # resume streaming for the final response

        # No tool calls: this was the final answer. Flush the tail and record it.
        if buffer.strip():
            yield buffer.strip()
        conversation_history.append({"role": "assistant", "content": full_text})
        return
