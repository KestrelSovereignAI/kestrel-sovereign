"""Read a bounded JSON body before entering private capability operations."""


class InvalidJSONRequest(ValueError):
    """Invalid bounded JSON input, distinct from host or native operation errors."""


class JSONRequestTooLarge(InvalidJSONRequest):
    """The original JSON body exceeds the permitted size."""


async def read_json_bytes(request, *, max_bytes: int) -> bytes:
    """Preserve original bounded bytes for signature verification before parsing."""
    if request.headers.get("content-type", "").split(";", 1)[0].strip() != "application/json":
        raise InvalidJSONRequest("JSON request required")
    content = bytearray()
    async for chunk in request.stream():
        if len(content) + len(chunk) > max_bytes:
            raise JSONRequestTooLarge("JSON request exceeds byte limit")
        content.extend(chunk)
    return bytes(content)


async def read_json_model(request, model, *, max_bytes: int):
    """Validate the original media type and streamed bytes, then the schema."""
    return model.model_validate_json(await read_json_bytes(request, max_bytes=max_bytes))
