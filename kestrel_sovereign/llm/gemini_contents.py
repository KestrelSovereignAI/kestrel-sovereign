"""Chat messages as Gemini ``contents``, shared by the Google and Vertex adapters.

The agent hands every adapter OpenAI-format messages (the SDK contract:
``{"role": "user", "content": ...}``, an ``assistant`` turn carrying
``tool_calls``, ``{"role": "tool", "tool_call_id": ...}`` results), but
google-genai validates ``contents`` as Gemini ``Content`` and refuses any other
shape before a request is sent. Both adapters convert at their boundary
through :func:`to_gemini_contents` (#3608):

* ``system`` turns, and ``VertexAIAdapter``'s ``_system`` marker, become the
  ``system_instruction``;
* ``user``/``assistant`` ``content`` (a string or a typed-part list, including
  ``image_url``) becomes ``parts``, with ``assistant`` sent as ``model``;
* ``assistant.tool_calls`` become ``function_call`` parts, their arguments
  JSON-decoded;
* ``tool`` results become ``function_response`` parts. Each model turn's
  calls must have exactly one result per local ``tool_call_id``. The responses
  go out together in call order so Gemini can pair repeated function names
  even when it supplied no IDs. Only server-issued IDs are replayed on the
  ``function_call`` and ``function_response`` parts.

A message already in Gemini shape (it carries ``parts``) is sent unchanged.

Gemini 3 signs the ``function_call`` parts it returns with an opaque
``thought_signature``, and rejects a request that replays a call of the
current turn without it (#3619). :func:`tool_call_from_part` keeps it on the
parsed call, base64-encoded under ``extra_content["google"]`` (the shape
Gemini's own OpenAI compatibility gives an OpenAI-format tool call); the
agent's history entry carries it unchanged, and :func:`to_gemini_contents`
puts the same bytes back on that call's ``function_call`` part. Of parallel
calls Gemini signs only the first, so only the first gets one back.
"""

import base64
import binascii
import json
import mimetypes
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from .adapter import ToolCall, ToolCallWithExtraContent

#: The role ``VertexAIAdapter.create_messages`` gives its system prompt.
SYSTEM_MARKER_ROLE = "_system"

#: The ``extra_content`` namespace and keys for Gemini call replay data.
GOOGLE_EXTRA_CONTENT = "google"
NATIVE_CALL_ID = "native_call_id"
THOUGHT_SIGNATURE = "thought_signature"


def tool_call_from_part(part: Any, call_id: str) -> Optional[ToolCall]:
    """The tool call a Gemini response part carries, or None if it carries none.

    google-genai's ``Part`` always has a ``function_call`` attribute (``None``
    on a text or thought-signature part), so the value decides, never
    ``hasattr``. The server ID and base64-encoded thought signature travel in
    ``extra_content`` when present. ``call_id`` is the local tool-loop ID.
    """
    fc = getattr(part, "function_call", None)
    if fc is None:
        return None
    args = dict(fc.args) if getattr(fc, "args", None) else {}
    google_data = {}
    native_call_id = getattr(fc, "id", None)
    if native_call_id:
        google_data[NATIVE_CALL_ID] = native_call_id
    signature = getattr(part, "thought_signature", None)
    if signature is not None:
        if not isinstance(signature, bytes):
            raise TypeError(
                f"function call {fc.name!r} has a thought_signature of type "
                f"{type(signature).__name__}, not bytes"
            )
        google_data[THOUGHT_SIGNATURE] = base64.b64encode(signature).decode("ascii")
    if not google_data:
        return ToolCall(id=call_id, name=fc.name, arguments=args)
    return ToolCallWithExtraContent(
        id=call_id,
        name=fc.name,
        arguments=args,
        extra_content={GOOGLE_EXTRA_CONTENT: google_data},
    )


def to_gemini_contents(
    messages: List[Dict[str, Any]],
) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Split ``messages`` into Gemini's ``system_instruction`` and ``contents``.

    Raises :class:`ValueError` for unsupported messages, malformed calls, or
    results that do not match the preceding model turn's calls one to one.
    """
    system_texts: List[str] = []
    contents: List[Dict[str, Any]] = []
    # Local IDs can repeat across model turns. Retain only the current round.
    calls: Dict[str, Dict[str, Any]] = {}
    results: Dict[str, str] = {}

    for message in messages:
        role = message.get("role")
        if role in ("system", SYSTEM_MARKER_ROLE):
            text = _system_text(message)
            if text:
                system_texts.append(text)
            continue
        if role == "tool" and "parts" not in message:
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or call_id not in calls:
                raise ValueError(
                    f"tool result {call_id!r} answers no tool call of the model turn before it"
                )
            if call_id in results:
                raise ValueError(f"duplicate tool result for call {call_id!r}")
            results[call_id] = _text_of(message.get("content"))
            continue

        if calls:
            contents.append(_tool_response_turn(calls, results))
            calls.clear()
            results.clear()
        if "parts" in message:
            contents.append(message)
        elif role == "user":
            parts = _content_parts(message.get("content"))
            if parts:
                contents.append({"role": "user", "parts": parts})
        elif role == "assistant":
            parts, calls = _assistant_parts(message)
            if parts:
                contents.append({"role": "model", "parts": parts})
        else:
            raise ValueError(f"a message with role {role!r} cannot be sent to Gemini")

    if calls:
        contents.append(_tool_response_turn(calls, results))
    return ("\n\n".join(system_texts) or None), contents


def tool_result_messages(tool_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``continue_with_tool_results``' results as OpenAI ``tool`` messages.

    Each result is ``{"tool_call_id": str, "content": str}``. The messages they
    follow must end with the assistant turn whose ``tool_calls`` they answer:
    :func:`to_gemini_contents` names each response from that turn.
    """
    return [
        {
            "role": "tool",
            "tool_call_id": result["tool_call_id"],
            "content": result["content"],
        }
        for result in tool_results
    ]


def _system_text(message: Dict[str, Any]) -> str:
    if "parts" in message:
        return "\n\n".join(
            part["text"] for part in message["parts"]
            if isinstance(part, dict) and isinstance(part.get("text"), str)
            and part["text"]
        )
    return _text_of(message.get("content"))


def _text_of(content: Any) -> str:
    """The text of a ``system`` or ``tool`` message, which carries nothing else."""
    parts = _content_parts(content)
    if any("text" not in part for part in parts):
        raise ValueError("a system or tool message can only carry text to Gemini")
    return "\n".join(part["text"] for part in parts)


def _content_parts(content: Any) -> List[Dict[str, Any]]:
    """OpenAI message ``content`` as Gemini parts; empty text is dropped
    (Gemini refuses an empty text part)."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"text": content}] if content else []
    if not isinstance(content, list):
        raise ValueError(
            f"message content of type {type(content).__name__} cannot be sent to Gemini"
        )
    parts: List[Dict[str, Any]] = []
    for item in content:
        part = _content_part(item)
        if part is not None:
            parts.append(part)
    return parts


def _content_part(item: Any) -> Optional[Dict[str, Any]]:
    if isinstance(item, str):
        return {"text": item} if item else None
    kind = item.get("type") if isinstance(item, dict) else None
    if kind == "text":
        text = item.get("text")
        if not isinstance(text, str):
            raise ValueError("a text content part carries no text")
        return {"text": text} if text else None
    if kind == "image_url":
        return _image_part(item.get("image_url"))
    raise ValueError(f"a content part of type {kind!r} has no Gemini equivalent")


def _image_part(image_url: Any) -> Dict[str, Any]:
    url = image_url.get("url") if isinstance(image_url, dict) else image_url
    if not isinstance(url, str) or not url:
        raise ValueError("an image_url content part carries no url")
    # RFC 2397: the scheme and the base64 token are case-insensitive.
    if url[:len("data:")].lower() == "data:":
        header, separator, data = url.partition(",")
        mime_type, *parameters = header[len("data:"):].split(";")
        if (
            not separator or not mime_type
            or "base64" not in (parameter.lower() for parameter in parameters)
        ):
            raise ValueError("an image data URL must be base64 and name its MIME type")
        return {"inline_data": {"mime_type": mime_type, "data": data}}
    # Gemini requires the MIME type of a file it fetches by URI.
    mime_type, _ = mimetypes.guess_type(urlsplit(url).path)
    if mime_type is None:
        raise ValueError(
            "the MIME type Gemini requires for an image URL cannot be told "
            "from its path"
        )
    return {"file_data": {"file_uri": url, "mime_type": mime_type}}


def _assistant_parts(
    message: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Project the model turn and index its wire calls by local ID in call order."""
    parts = _content_parts(message.get("content"))
    calls: Dict[str, Dict[str, Any]] = {}
    native_ids: set[str] = set()
    for call in message.get("tool_calls") or ():
        name, args = _function_call(call)
        call_id = call.get("id")
        if not isinstance(call_id, str) or not call_id:
            raise ValueError(f"tool call {name!r} has no local tool call ID")
        if call_id in calls:
            raise ValueError(f"duplicate tool call ID {call_id!r} in one model turn")

        google_data = _google_extra_content(call, name)
        function_call: Dict[str, Any] = {"name": name, "args": args}
        native_call_id = google_data.get(NATIVE_CALL_ID)
        if native_call_id is not None:
            if not isinstance(native_call_id, str) or not native_call_id:
                raise ValueError(f"tool call {name!r} has an invalid Gemini native call ID")
            if native_call_id in native_ids:
                raise ValueError(f"duplicate Gemini native call ID {native_call_id!r}")
            native_ids.add(native_call_id)
            function_call["id"] = native_call_id

        calls[call_id] = function_call
        part: Dict[str, Any] = {"function_call": function_call}
        signature = _thought_signature(google_data, name)
        if signature is not None:
            part["thought_signature"] = signature
        parts.append(part)
    return parts, calls


def _function_call(call: Any) -> Tuple[str, Dict[str, Any]]:
    """An OpenAI ``tool_calls`` entry's function name and decoded arguments."""
    function = call.get("function") if isinstance(call, dict) else None
    name = function.get("name") if isinstance(function, dict) else None
    if not isinstance(name, str) or not name:
        raise ValueError("a tool call carries no function name")
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments else None
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"tool call {name!r} has arguments that are not JSON: {exc}"
            ) from exc
    if arguments is None:
        return name, {}
    if not isinstance(arguments, dict):
        raise ValueError(f"tool call {name!r} has arguments that are not a JSON object")
    return name, arguments


def _google_extra_content(call: Dict[str, Any], name: str) -> Dict[str, Any]:
    extra_content = call.get("extra_content")
    if extra_content is None:
        return {}
    if not isinstance(extra_content, dict):
        raise ValueError(f"tool call {name!r} has an extra_content that is not an object")
    google = extra_content.get(GOOGLE_EXTRA_CONTENT)
    if google is None:
        return {}
    if not isinstance(google, dict):
        raise ValueError(
            f"tool call {name!r} has Gemini extra_content that is not an object"
        )
    return google


def _thought_signature(google_data: Dict[str, Any], name: str) -> Optional[bytes]:
    """Decode the original signature bytes from the tool history."""
    signature = google_data.get(THOUGHT_SIGNATURE)
    if signature is None:
        return None
    if not isinstance(signature, str):
        raise ValueError(
            f"tool call {name!r} has a thought signature that is not a string"
        )
    try:
        return base64.b64decode(signature, validate=True)
    except binascii.Error as exc:
        raise ValueError(
            f"tool call {name!r} has a thought signature that is not base64: {exc}"
        ) from exc


def _tool_response_turn(
    calls: Dict[str, Dict[str, Any]], results: Dict[str, str],
) -> Dict[str, Any]:
    missing_ids = calls.keys() - results.keys()
    if missing_ids:
        raise ValueError(f"missing tool results for calls {sorted(missing_ids)!r}")

    parts = []
    for call_id, call in calls.items():
        response = {"name": call["name"], "response": {"result": results[call_id]}}
        if "id" in call:
            response["id"] = call["id"]
        parts.append({"function_response": response})
    return {"role": "user", "parts": parts}
