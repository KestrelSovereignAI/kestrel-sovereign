"""Tests for Lighthouse REST client."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from kestrel_sovereign.storage.providers.lighthouse_rest import (
    LighthouseDownloadLimitError,
    LighthouseDownloadTimeoutError,
    LighthouseRestClient,
)
from kestrel_sovereign.storage.transfer_budget import (
    MAX_SNAPSHOT_BYTES,
    SNAPSHOT_DOWNLOAD_STALL_SECONDS,
    TRANSFER_FLOOR_BYTES_PER_SECOND,
)
from tests.shared.virtual_loop_clock import virtual_loop_time


@pytest.fixture
def client():
    return LighthouseRestClient(api_key="test-api-key")


@pytest.fixture
def mock_response():
    """Create a mock httpx.Response."""
    def _make(status_code=200, json_data=None, content=b""):
        resp = MagicMock(spec=httpx.Response)
        resp.status_code = status_code
        resp.json.return_value = json_data or {}
        resp.content = content
        resp.raise_for_status = MagicMock()
        if status_code >= 400:
            resp.raise_for_status.side_effect = httpx.HTTPStatusError(
                "error", request=MagicMock(), response=resp
            )
        return resp
    return _make


class TestLighthouseRestClient:
    """Test the REST client methods."""

    @pytest.mark.asyncio
    async def test_upload(self, client, mock_response):
        resp = mock_response(json_data={"data": {"Hash": "QmTest123", "Name": "test.bin", "Size": "1024"}})

        with patch.object(client, "_get_client") as mock_get:
            mock_http = AsyncMock()
            mock_http.post = AsyncMock(return_value=resp)
            mock_get.return_value = mock_http

            result = await client.upload(b"test content", "test.bin", tag="test")

        assert result["Hash"] == "QmTest123"
        assert result["Size"] == "1024"

    @pytest.mark.asyncio
    async def test_upload_progress_callback_reads_file_bytes(self, client, mock_response):
        resp = mock_response(json_data={"data": {"Hash": "QmTest123", "Name": "test.bin", "Size": "131072"}})
        progress = []

        async def fake_post(*args, **kwargs):
            file_obj = kwargs["files"]["file"][1]
            while file_obj.read(16 * 1024):
                pass
            return resp

        with patch.object(client, "_get_client") as mock_get:
            mock_http = AsyncMock()
            mock_http.post = AsyncMock(side_effect=fake_post)
            mock_get.return_value = mock_http

            await client.upload(
                b"x" * (128 * 1024),
                "test.bin",
                tag="test",
                on_progress=lambda sent, total: progress.append((sent, total)),
            )

        assert progress[0] == (0, 128 * 1024)
        assert progress[-1] == (128 * 1024, 128 * 1024)
        assert len(progress) > 2

    @pytest.mark.asyncio
    async def test_upload_car(self, client, mock_response):
        resp = mock_response(json_data={"data": {"Hash": "QmCarTest", "Size": "2048"}})

        with patch.object(client, "_get_client") as mock_get:
            mock_http = AsyncMock()
            mock_http.post = AsyncMock(return_value=resp)
            mock_get.return_value = mock_http

            result = await client.upload_car(
                b"car file bytes",
                tag="test",
                filename="kestrel_state__agent-1__20260620_120000.car",
            )

        assert result["Hash"] == "QmCarTest"
        files = mock_http.post.await_args.kwargs["files"]
        assert files["file"][0] == "kestrel_state__agent-1__20260620_120000.car"

    @pytest.mark.asyncio
    async def test_upload_car_progress_callback_reads_file_bytes(self, client, mock_response):
        resp = mock_response(json_data={"data": {"Hash": "QmCarTest", "Size": "131072"}})
        progress = []

        async def fake_post(*args, **kwargs):
            file_obj = kwargs["files"]["file"][1]
            while file_obj.read(32 * 1024):
                pass
            return resp

        with patch.object(client, "_get_client") as mock_get:
            mock_http = AsyncMock()
            mock_http.post = AsyncMock(side_effect=fake_post)
            mock_get.return_value = mock_http

            await client.upload_car(
                b"c" * (128 * 1024),
                tag="test",
                filename="export.car",
                on_progress=lambda sent, total: progress.append((sent, total)),
            )

        assert progress[0] == (0, 128 * 1024)
        assert progress[-1] == (128 * 1024, 128 * 1024)
        assert len(progress) > 2

    @pytest.mark.asyncio
    async def test_download(self, client, mock_response):
        resp = mock_response(content=b"file content here")

        with patch.object(client, "_get_client") as mock_get:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=resp)
            mock_get.return_value = mock_http

            data = await client.download("QmTest123")

        assert data == b"file content here"

    @pytest.mark.asyncio
    async def test_get_uploads(self, client, mock_response):
        file_list = [
            {"cid": "QmTest1", "fileName": "a.bin", "fileSizeInBytes": "100"},
            {"cid": "QmTest2", "fileName": "b.bin", "fileSizeInBytes": "200"},
        ]
        resp = mock_response(json_data={"fileList": file_list, "totalFiles": 2})

        with patch.object(client, "_get_client") as mock_get:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=resp)
            mock_get.return_value = mock_http

            result = await client.get_uploads()

        assert result["fileList"] == file_list
        assert result["totalFiles"] == 2

    @pytest.mark.asyncio
    async def test_get_deal_status(self, client, mock_response):
        resp = mock_response(json_data={"dealStatus": "active"})

        with patch.object(client, "_get_client") as mock_get:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=resp)
            mock_get.return_value = mock_http

            result = await client.get_deal_status("QmTest123")

        assert result["dealStatus"] == "active"

    @pytest.mark.asyncio
    async def test_delete_file_uses_file_id_param(self, client, mock_response):
        resp = mock_response(json_data={"data": {"deleted": True}})

        with patch.object(client, "_get_client") as mock_get:
            mock_http = AsyncMock()
            mock_http.delete = AsyncMock(return_value=resp)
            mock_get.return_value = mock_http

            result = await client.delete_file("file-uuid-123")

        assert result == {"deleted": True}
        mock_http.delete.assert_awaited_once_with(
            f"{client.API_URL}/api/user/delete_file",
            headers={
                "Authorization": "Bearer test-api-key",
                "Content-Type": "application/json",
            },
            params={"id": "file-uuid-123"},
        )

    @pytest.mark.asyncio
    async def test_get_balance(self, client, mock_response):
        resp = mock_response(json_data={"data": {"dataUsed": "1000", "dataLimit": "5000000000"}})

        with patch.object(client, "_get_client") as mock_get:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=resp)
            mock_get.return_value = mock_http

            result = await client.get_balance()

        assert result["data"]["dataUsed"] == "1000"
        assert result["data"]["dataLimit"] == "5000000000"

    @pytest.mark.asyncio
    async def test_get_auth_message(self, client, mock_response):
        resp = mock_response(json_data={"data": {"message": "Sign this"}})

        with patch.object(client, "_get_client") as mock_get:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=resp)
            mock_get.return_value = mock_http

            result = await client.get_auth_message("0xabc")

        assert result == "Sign this"
        mock_http.get.assert_awaited_once_with(
            f"{client.API_URL}/api/auth/get_message",
            params={"publicKey": "0xabc"},
        )

    @pytest.mark.asyncio
    async def test_get_auth_message_accepts_string_response(self, client, mock_response):
        resp = mock_response(json_data="Sign this")

        with patch.object(client, "_get_client") as mock_get:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=resp)
            mock_get.return_value = mock_http

            result = await client.get_auth_message("0xabc")

        assert result == "Sign this"

    @pytest.mark.asyncio
    async def test_create_api_key(self, client, mock_response):
        resp = mock_response(json_data="lh-key")

        with patch.object(client, "_get_client") as mock_get:
            mock_http = AsyncMock()
            mock_http.post = AsyncMock(return_value=resp)
            mock_get.return_value = mock_http

            result = await client.create_api_key("0xabc", "0xsig")

        assert result == "lh-key"
        mock_http.post.assert_awaited_once_with(
            f"{client.API_URL}/api/auth/create_api_key",
            json={"publicKey": "0xabc", "signedMessage": "0xsig"},
            headers={"Accept": "application/json"},
        )

    @pytest.mark.asyncio
    async def test_create_api_key_accepts_wrapped_response(self, client, mock_response):
        resp = mock_response(json_data={"data": {"apiKey": "lh-key"}})

        with patch.object(client, "_get_client") as mock_get:
            mock_http = AsyncMock()
            mock_http.post = AsyncMock(return_value=resp)
            mock_get.return_value = mock_http

            result = await client.create_api_key("0xabc", "0xsig")

        assert result == "lh-key"

    @pytest.mark.asyncio
    async def test_upload_error_handling(self, client, mock_response):
        resp = mock_response(status_code=401, json_data={"error": "Unauthorized"})

        with patch.object(client, "_get_client") as mock_get:
            mock_http = AsyncMock()
            mock_http.post = AsyncMock(return_value=resp)
            mock_get.return_value = mock_http

            with pytest.raises(httpx.HTTPStatusError):
                await client.upload(b"data", "test.bin")

    @pytest.mark.asyncio
    async def test_auth_headers(self, client):
        assert client._auth_headers == {"Authorization": "Bearer test-api-key"}

    @pytest.mark.asyncio
    async def test_close(self, client):
        # Should not raise even when no client created
        await client.close()

    @pytest.mark.asyncio
    async def test_upload_normalizes_flat_response(self, client, mock_response):
        """Test that responses without 'data' wrapper are returned as-is."""
        resp = mock_response(json_data={"Hash": "QmDirect", "Size": "512"})

        with patch.object(client, "_get_client") as mock_get:
            mock_http = AsyncMock()
            mock_http.post = AsyncMock(return_value=resp)
            mock_get.return_value = mock_http

            result = await client.upload(b"test", "test.bin")

        assert result["Hash"] == "QmDirect"


# ---------------------------------------------------------------------------
# #3189: the upload budget grows with the payload
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_upload_car_budget_is_proportional_to_the_payload(client, mock_response):
    """A 1.2 GB snapshot cannot cross a link in the flat 60 s default; for
    eighteen days every Lighthouse upload timed out with an empty message.
    The read and write budgets are sized by the payload at the floor rate;
    connect and pool stay at the default."""
    import builtins

    import httpx

    resp = mock_response(json_data={"data": {"Hash": "QmBig", "Size": "1"}})
    size = 1_209_462_784
    payload = b"x"  # never sent: post is a mock; only ITS length is faked

    def sized(obj):
        return size if obj is payload else builtins.len(obj)

    with patch.object(client, "_get_client") as mock_get:
        mock_http = AsyncMock()
        mock_http.post = AsyncMock(return_value=resp)
        mock_get.return_value = mock_http
        with patch("kestrel_sovereign.storage.providers.lighthouse_rest.len", create=True) as fake_len:
            fake_len.side_effect = sized
            await client.upload_car(payload, tag="t", filename="big.car")

    assert any(call.args == (payload,) for call in fake_len.call_args_list), (
        "the budget must be sized from the CAR payload, not another len()"
    )
    budget = mock_http.post.await_args.kwargs["timeout"]
    assert isinstance(budget, httpx.Timeout)
    expected = size / TRANSFER_FLOOR_BYTES_PER_SECOND
    assert budget.read == pytest.approx(expected) and budget.write == pytest.approx(expected)
    assert expected > 2000
    assert budget.connect == client.timeout and budget.pool == client.timeout


@pytest.mark.asyncio
async def test_upload_budget_is_sized_from_the_content_too(client, mock_response):
    """The sibling door: ``upload()`` carries arbitrary user content through
    the same client and had the flat default."""
    import builtins

    import httpx

    resp = mock_response(json_data={"data": {"Hash": "QmFile", "Size": "1"}})
    size = 600 * 1024 * 1024
    content = b"y"

    def sized(obj):
        return size if obj is content else builtins.len(obj)

    with patch.object(client, "_get_client") as mock_get:
        mock_http = AsyncMock()
        mock_http.post = AsyncMock(return_value=resp)
        mock_get.return_value = mock_http
        with patch("kestrel_sovereign.storage.providers.lighthouse_rest.len", create=True) as fake_len:
            fake_len.side_effect = sized
            await client.upload(content, filename="big.bin")

    assert any(call.args == (content,) for call in fake_len.call_args_list)
    budget = mock_http.post.await_args.kwargs["timeout"]
    assert isinstance(budget, httpx.Timeout)
    assert budget.write == pytest.approx(size / TRANSFER_FLOOR_BYTES_PER_SECOND)


@pytest.mark.asyncio
async def test_download_is_given_the_transfer_budget_when_the_size_is_known(client):
    """A cold-start restore of the same 1.2 GB CAR: the gateway assembles the
    object before the first byte, so a known size buys the same patience."""
    import httpx

    resp = MagicMock()
    resp.content = b"car"
    resp.raise_for_status = MagicMock()
    with patch.object(client, "_get_client") as mock_get:
        mock_http = AsyncMock()
        mock_http.get = AsyncMock(return_value=resp)
        mock_get.return_value = mock_http
        await client.download("QmBig", expected_bytes=1_209_462_784)
        sized = mock_http.get.await_args.kwargs["timeout"]
        await client.download("QmSmall")
        flat = mock_http.get.await_args.kwargs["timeout"]
        await client.download("QmSmall", timeout=7.0, expected_bytes=1_209_462_784)
        explicit = mock_http.get.await_args.kwargs["timeout"]

    assert isinstance(sized, httpx.Timeout)
    assert sized.read == pytest.approx(1_209_462_784 / TRANSFER_FLOOR_BYTES_PER_SECOND)
    assert flat == 120.0
    assert explicit == 7.0


def test_a_small_upload_keeps_the_default_budget(client):
    budget = client.transfer_timeout(1024)
    assert budget.read == client.timeout and budget.write == client.timeout


def test_the_budget_is_the_larger_of_the_default_and_the_payload_rate(client):
    at_floor = int(client.timeout * TRANSFER_FLOOR_BYTES_PER_SECOND)
    assert client.transfer_timeout(at_floor).write == pytest.approx(client.timeout)
    assert client.transfer_timeout(at_floor * 3).write == pytest.approx(client.timeout * 3)


def _gateway(body: bytes, *, declare_length: bool):
    """A Lighthouse gateway serving ``body``; ``seen`` records each request."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)

        async def chunks():
            for start in range(0, len(body), 10):
                yield body[start:start + 10]

        # Streamed, as a gateway sends it. Without a Content-Length only
        # counting what arrives can enforce a ceiling.
        headers = {"Content-Length": str(len(body))} if declare_length else {}
        return httpx.Response(200, content=chunks(), headers=headers)

    client = LighthouseRestClient(api_key="test-api-key")
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client, seen


@pytest.mark.asyncio
@pytest.mark.parametrize("declare_length", [True, False])
async def test_a_bounded_download_reads_up_to_its_ceiling(declare_length):
    client, seen = _gateway(b"x" * 100, declare_length=declare_length)

    assert await client.download("QmBody", max_bytes=100) == b"x" * 100
    [request] = seen
    assert request.url.path == "/ipfs/QmBody"
    # The ceiling counts the bytes sent, not what a compressed body expands to.
    assert request.headers["Accept-Encoding"] == "identity"


@pytest.mark.asyncio
@pytest.mark.parametrize("declare_length", [True, False])
async def test_a_bounded_download_stops_past_its_ceiling(declare_length):
    from kestrel_sovereign.storage.providers.lighthouse_rest import (
        LighthouseDownloadLimitError,
    )

    client, _ = _gateway(b"x" * 101, declare_length=declare_length)

    with pytest.raises(LighthouseDownloadLimitError):
        await client.download("QmBody", max_bytes=100)


@pytest.mark.asyncio
async def test_a_bounded_download_refuses_an_encoded_body():
    """A compressed body would be expanded before the ceiling could count
    it, so a bounded download reads identity bodies only (#2874)."""
    import gzip

    body = gzip.compress(b"x" * 1_000_000)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, headers={"Content-Encoding": "gzip"})

    client = LighthouseRestClient(api_key="test-api-key")
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    with pytest.raises(ValueError, match="identity"):
        await client.download("QmBody", max_bytes=len(body) + 10)


@pytest.mark.asyncio
async def test_listing_every_upload_keeps_only_records():
    from kestrel_sovereign.storage.providers.lighthouse_rest import list_all_uploads

    class Pages:
        async def get_uploads(self, last_key=None):
            # A junk entry last on a page still leaves the cursor at the
            # page's last record, so the listing goes on.
            return {
                None: {"fileList": ["junk", {"id": "f1", "cid": "Qm1"}, None]},
                "f1": {"fileList": [{"id": "f2", "cid": "Qm2"}]},
            }.get(last_key, {"fileList": []})

    assert await list_all_uploads(Pages()) == [
        {"id": "f1", "cid": "Qm1"},
        {"id": "f2", "cid": "Qm2"},
    ]


#: Emma's snapshot, and the 1.98 GB one that took 735 s from Lighthouse,
#: after a 502 and repeated timeouts, on 2026-12-03 (#4368).
SNAPSHOT_BYTES = 2_420_000_000


async def _let_deadlines_fire():
    for _ in range(3):
        await asyncio.sleep(0)  # A deadline the clock jump passed fires here.


def _slow_gateway(advance, *, waits, declare_length=None, header_wait=0.0, chunk=b"x" * 10):
    """A gateway that sends one ``chunk`` after each of ``waits`` (virtual
    seconds, ``advance``d on the loop's clock before the chunk). The first
    wait is the gateway assembling the object before its first byte;
    ``header_wait`` is one before even the response headers. ``declare_length``
    is the Content-Length it sends, if any."""

    async def handler(request: httpx.Request) -> httpx.Response:
        async def chunks():
            for wait in waits:
                advance(wait)
                await _let_deadlines_fire()
                yield chunk

        if header_wait:
            advance(header_wait)
            await _let_deadlines_fire()
        headers = {"Content-Length": str(declare_length)} if declare_length else {}
        return httpx.Response(200, content=chunks(), headers=headers)

    client = LighthouseRestClient(api_key="test-api-key")
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


#: The measured Lighthouse restore, played back: the gateway assembles for a
#: minute, then sends a chunk every 35 s, for 760 s in all.
TWELVE_MINUTE_RESTORE = [60.0] + [35.0] * 20


@pytest.mark.asyncio
@pytest.mark.parametrize("size_from", ["manifest", "content-length"])
async def test_a_snapshot_download_gets_the_time_its_size_buys(size_from):
    """A 2.42 GB snapshot that takes twelve minutes downloads whole: its size,
    from the manifest or the gateway's Content-Length, buys it ~77 minutes
    (#3189). A fixed bound (the 90 s cold-start budget this replaced) fails
    every such restore."""
    with virtual_loop_time() as advance:
        client = _slow_gateway(
            advance,
            waits=TWELVE_MINUTE_RESTORE,
            declare_length=SNAPSHOT_BYTES if size_from == "content-length" else None,
        )
        content = await client.download(
            "QmSnapshot",
            expected_bytes=SNAPSHOT_BYTES if size_from == "manifest" else None,
            stall_seconds=SNAPSHOT_DOWNLOAD_STALL_SECONDS,
        )

    assert content == b"x" * 10 * len(TWELVE_MINUTE_RESTORE)
    assert client.transfer_budget(SNAPSHOT_BYTES) > sum(TWELVE_MINUTE_RESTORE)


@pytest.mark.asyncio
@pytest.mark.parametrize("size_from", ["manifest", "content-length"])
async def test_a_snapshot_download_past_its_size_budget_is_abandoned(size_from):
    """The budget follows the size, wherever the size came from: the same
    twelve minutes is far past what a 10 MB snapshot buys (the 60 s
    default), so that download is abandoned and says why."""
    with virtual_loop_time() as advance:
        client = _slow_gateway(
            advance,
            waits=TWELVE_MINUTE_RESTORE,
            declare_length=10_000_000 if size_from == "content-length" else None,
        )
        with pytest.raises(LighthouseDownloadTimeoutError, match="did not finish within 60s"):
            await client.download(
                "QmSnapshot",
                expected_bytes=10_000_000 if size_from == "manifest" else None,
                stall_seconds=SNAPSHOT_DOWNLOAD_STALL_SECONDS,
            )


@pytest.mark.asyncio
async def test_a_download_that_stops_sending_is_abandoned():
    """After its first byte, a download that goes the stall interval without
    another is abandoned, long before its size budget runs out."""
    stall = SNAPSHOT_DOWNLOAD_STALL_SECONDS
    with virtual_loop_time() as advance:
        client = _slow_gateway(advance, waits=[60.0, 35.0, stall + 1, 35.0])
        with pytest.raises(LighthouseDownloadTimeoutError, match="stalled") as raised:
            await client.download(
                "QmSnapshot",
                expected_bytes=SNAPSHOT_BYTES,
                stall_seconds=stall,
            )

    assert "after 20 bytes" in str(raised.value)


@pytest.mark.asyncio
async def test_the_wait_for_the_first_byte_is_not_a_stall():
    """The gateway assembles the whole object before its first byte, and that
    wait grows with the payload (#3189): only the size budget bounds it."""
    with virtual_loop_time() as advance:
        client = _slow_gateway(
            advance, waits=[SNAPSHOT_DOWNLOAD_STALL_SECONDS * 5, 35.0]
        )
        content = await client.download(
            "QmSnapshot",
            expected_bytes=SNAPSHOT_BYTES,
            stall_seconds=SNAPSHOT_DOWNLOAD_STALL_SECONDS,
        )

    assert content == b"x" * 20


def client_budget(size):
    return LighthouseRestClient(api_key="k").transfer_budget(size)


@pytest.mark.asyncio
async def test_a_size_learned_after_a_slow_first_byte_is_counted_from_then():
    """Nothing named the size before the request (``LIGHTHOUSE_STATE_CID``),
    so the gateway's headers name it, after 100 s spent assembling the object
    (the 120 s request timeout allows that). A 10 MB snapshot buys 60 s,
    counted from the headers: counted from the request it would already be
    past, and a download httpx allowed would be abandoned on every attempt."""
    size = 10_000_000
    assert client_budget(size) == 60.0
    with virtual_loop_time() as advance:
        client = _slow_gateway(
            advance, header_wait=100.0, waits=[5.0, 5.0], declare_length=size
        )
        content = await client.download(
            "QmSnapshot", stall_seconds=SNAPSHOT_DOWNLOAD_STALL_SECONDS
        )

    assert content == b"x" * 20


@pytest.mark.asyncio
async def test_a_size_learned_after_a_slow_first_byte_still_bounds_the_body():
    """Counted from the headers, the 60 s a 10 MB snapshot buys still ends a
    body that takes longer than that."""
    with virtual_loop_time() as advance:
        client = _slow_gateway(
            advance, header_wait=100.0, waits=[35.0] * 4, declare_length=10_000_000
        )
        with pytest.raises(LighthouseDownloadTimeoutError, match="did not finish within 60s"):
            await client.download("QmSnapshot", stall_seconds=SNAPSHOT_DOWNLOAD_STALL_SECONDS)


#: One byte every 100 s: slower than any real transfer, and never quiet for
#: the 120 s stall interval, so only an overall bound ends it.
TRICKLE_SECONDS = 100.0


@pytest.mark.asyncio
@pytest.mark.parametrize("max_bytes", [None, MAX_SNAPSHOT_BYTES], ids=["no-ceiling", "restore"])
async def test_a_trickle_of_unknown_size_is_abandoned_by_name(max_bytes):
    """No size anywhere (no manifest, no upload record, chunked with no
    Content-Length): the download is held to the budget of the largest
    snapshot a restore takes, at the slowest rate a transfer is allowed. The
    gateway here would trickle a little past that budget, then finish; a
    download with no overall bound returns it instead of raising."""
    budget = client_budget(MAX_SNAPSHOT_BYTES)
    assert budget == MAX_SNAPSHOT_BYTES / TRANSFER_FLOOR_BYTES_PER_SECOND
    with virtual_loop_time() as advance:
        client = _slow_gateway(
            advance,
            waits=[TRICKLE_SECONDS] * (int(budget / TRICKLE_SECONDS) + 5),
            chunk=b"x",
        )
        with pytest.raises(LighthouseDownloadTimeoutError) as raised:
            await client.download(
                "QmSnapshot",
                max_bytes=max_bytes,
                stall_seconds=SNAPSHOT_DOWNLOAD_STALL_SECONDS,
            )

    assert (
        f"did not finish within {budget:.0f}s, the budget for a body of unknown "
        f"size, at most {MAX_SNAPSHOT_BYTES} bytes"
    ) in str(raised.value)


@pytest.mark.asyncio
async def test_a_guarded_download_of_unknown_size_stops_at_its_byte_ceiling():
    """The memory a restore holds is bounded even when nothing named the
    size: the read stops once the body passes ``max_bytes``."""
    with virtual_loop_time() as advance:
        client = _slow_gateway(advance, waits=[1.0] * 5)
        with pytest.raises(LighthouseDownloadLimitError, match="exceeds 25 bytes"):
            await client.download(
                "QmSnapshot", max_bytes=25, stall_seconds=SNAPSHOT_DOWNLOAD_STALL_SECONDS
            )
