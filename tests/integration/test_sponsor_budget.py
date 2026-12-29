import asyncio
import os
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import asyncpg
import pytest
from kestrel_sdk.spending import CostCeiling, Expense, SpendingWindow

from kestrel_sovereign.services.sponsor_budget import BudgetConflict, SponsorBudget
from tests.integration import test_execution_authority_postgres

native_pg = test_execution_authority_postgres.native_pg

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture
async def ledger(native_pg, request):
    _, _, schema = native_pg
    start = datetime.now(UTC) - timedelta(days=1)
    budget = SponsorBudget("campaign")
    limit = getattr(request, "param", None)
    window = SpendingWindow(
        "sponsor", start, start + timedelta(days=30), 120_000_000, limit or 0
    )
    async with asyncpg.create_pool(
        os.environ["TEST_POSTGRES_URL"],
        min_size=2,
        max_size=2,
        server_settings={"search_path": schema},
    ) as pool:
        async with pool.acquire() as conn, conn.transaction():
            await budget.install(conn)
            await budget.activate(conn, window, provider_limit=limit)
        yield pool, budget, window


async def test_two_hosts_race_for_last_funds_and_replay(ledger):
    pool, budget, window = ledger
    quote = CostCeiling(60_000_000, 59_000_000, 1_000_000)

    async def reserve(key):
        async with pool.acquire() as conn, conn.transaction():
            return await SponsorBudget("campaign").reserve(
                conn, window, key, b"user", quote
            )

    a, b = await asyncio.gather(reserve(b"a"), reserve(b"b"))
    assert a != b
    key = b"a" if a else b"b"
    assert not await reserve(key)
    async with pool.acquire() as conn, conn.transaction():
        assert (await budget.snapshot(conn)).remaining == 0

        async def claim(binding, amount=1):
            return await budget.claim(
                conn,
                window,
                key,
                binding,
                Expense.DELIVERY,
                amount,
                expires_at=window.ends_at,
            )

        assert not await claim(b"changed")
        assert not await claim(b"user", 59_000_001)
        assert await claim(b"user")
        assert not await claim(b"user")
        await budget.record_pending(conn, key, Expense.DELIVERY, b"wamid")
        assert (await budget.snapshot(conn)).held == 120_000_000
        await budget.pause(conn)
    async with pool.acquire() as conn, conn.transaction():
        other = SponsorBudget("campaign")
        assert not await other.claim(
            conn, window, key, b"user", Expense.MODEL, 5, expires_at=window.ends_at
        )
        assert not await other.confirm_delivery(conn, b"unknown")
        assert await other.confirm_delivery(conn, b"wamid")
        assert not await other.confirm_delivery(conn, b"wamid")
        await other.reconcile(conn, key, Expense.MODEL, 0)
        status = await other.snapshot(conn)
        assert (status.committed, status.held, status.remaining, status.paused) == (
            59_000_000,
            0,
            61_000_000,
            True,
        )
        assert not await other.reserve(
            conn, window, b"after", b"user", CostCeiling(1, 1, 1)
        )
        with pytest.raises(BudgetConflict):
            await other.reconcile(conn, key, Expense.DELIVERY, 0)


async def test_partial_costs_restart_expiry_and_unknown_outcomes(ledger):
    pool, budget, window = ledger
    async with pool.acquire() as conn, conn.transaction():
        assert await budget.reserve(
            conn, window, b"id", b"u", CostCeiling(400, 500, 100)
        )
        with pytest.raises(BudgetConflict):
            await budget.reconcile(conn, b"id", Expense.MODEL, 50)
        assert not await budget.claim(
            conn, window, b"id", b"u", Expense.MODEL, 400, expires_at=window.starts_at
        )
        assert await budget.claim(
            conn, window, b"id", b"u", Expense.MODEL, 400, expires_at=window.ends_at
        )
        assert await budget.reconcile(conn, b"id", Expense.MODEL, 151)
        assert await budget.claim(
            conn, window, b"id", b"u", Expense.DELIVERY, 500, expires_at=window.ends_at
        )
        with pytest.raises(BudgetConflict):
            await budget.reconcile(conn, b"id", Expense.DELIVERY, 501)
        with pytest.raises(BudgetConflict):
            await budget.activate(
                conn, replace(window, limit_micros=window.limit_micros + 1)
            )
        with pytest.raises(BudgetConflict):
            await budget.reserve(
                conn,
                replace(window, sponsor="other"),
                b"attack",
                b"u",
                CostCeiling(1, 1, 0),
            )
    async with pool.acquire() as conn, conn.transaction():
        status = await budget.activate(conn, window)
        assert status.held == 600 and status.committed == 151
        assert not await budget.reserve(conn, window, b"id", b"u", CostCeiling(1, 2, 0))
        assert not await budget.claim(
            conn, window, b"id", b"u", Expense.DELIVERY, 500, expires_at=window.ends_at
        )
        assert await budget.reconcile(conn, b"id", Expense.DELIVERY, 0)
        assert (await budget.snapshot(conn)).held == 100


async def test_missing_window_expired_future_and_rollback(ledger):
    pool, budget, window = ledger
    async with pool.acquire() as conn:
        with pytest.raises(RuntimeError):
            await budget.activate(conn, window)
        async with conn.transaction():
            with pytest.raises(BudgetConflict):
                await SponsorBudget("missing").reserve(
                    conn, window, b"id", b"u", CostCeiling(1, 1, 0)
                )
            for delta in (timedelta(days=-31), timedelta(days=31)):
                other = SponsorBudget(str(delta))
                shifted = replace(
                    window,
                    starts_at=window.starts_at + delta,
                    ends_at=window.ends_at + delta,
                )
                await other.activate(conn, shifted)
                assert not await other.reserve(
                    conn, shifted, b"id", b"u", CostCeiling(1, 1, 0)
                )
        with pytest.raises(TimeoutError):
            async with conn.transaction():
                assert await budget.reserve(
                    conn, window, b"id", b"u", CostCeiling(1, 1, 1)
                )
                raise TimeoutError
        assert (await budget.snapshot(conn)).held == 0


async def test_fixed_exposure_and_withdrawal_protect_claimed_work(ledger):
    pool, _, window = ledger
    budget = SponsorBudget("shared")
    window = replace(window, fixed_hold_micros=20_000_000)
    async with pool.acquire() as conn, conn.transaction():
        assert (await budget.activate(conn, window)).remaining == 100_000_000
        with pytest.raises(BudgetConflict):
            await budget.activate(conn, replace(window, fixed_hold_micros=0))
        assert not await budget.reserve(
            conn, window, b"x", b"one", CostCeiling(100_000_000, 1, 0)
        )
        assert await budget.reserve(conn, window, b"x", b"one", CostCeiling(40, 20, 10))
        assert await budget.reserve(conn, window, b"y", b"two", CostCeiling(50, 30, 0))
        assert await budget.claim(
            conn, window, b"x", b"one", Expense.MODEL, 40, expires_at=window.ends_at
        )
        await budget.cancel_binding(conn, b"one")
        await budget.cancel_binding(conn, b"one")
        assert (await budget.snapshot(conn)).held == 20_000_120
        assert not await budget.claim(
            conn, window, b"x", b"one", Expense.DELIVERY, 20, expires_at=window.ends_at
        )
        await budget.pause(conn)
        assert (await budget.snapshot(conn)).held == 20_000_040
        assert await budget.reconcile(conn, b"x", Expense.MODEL, 10)
        assert (await budget.snapshot(conn)).remaining == 99_999_990


@pytest.mark.parametrize("underreport", [True, False])
async def test_ten_people_fixed_hold_concurrent_statements_and_nonrenewal(
    ledger, underreport
):
    pool, _, window = ledger
    # A 30-day window across two calendar months. The fixed amount is a test fixture.
    budget = SponsorBudget("ten-people")
    start = datetime.now(UTC) - timedelta(days=16)
    window = replace(
        window,
        starts_at=start,
        ends_at=start + timedelta(days=30),
        fixed_hold_micros=20_000_000,
    )
    async with pool.acquire() as conn, conn.transaction():
        await budget.activate(conn, window)

    async def attempt(index):
        operation = index.to_bytes(4, "big")
        sponsor = SponsorBudget(budget.campaign)
        binding = bytes([index % 10])
        async with pool.acquire() as conn, conn.transaction():
            quote = CostCeiling(800_000, 150_000, 50_000)
            if not await sponsor.reserve(conn, window, operation, binding, quote):
                return {}
            result = {}
            for item in Expense:
                amount = quote.amount(item)
                assert await sponsor.claim(
                    conn,
                    window,
                    operation,
                    binding,
                    item,
                    amount,
                    expires_at=window.ends_at,
                )
                if index != 0:
                    assert await sponsor.reconcile(conn, operation, item, amount)
                result[operation, item] = amount
            return result

    first = await attempt(0)
    attempts = [first, *await asyncio.gather(*(attempt(n) for n in range(1, 120)))]
    charges = {k: v for attempt in attempts for k, v in attempt.items()}
    assert len(charges) == 300
    async with pool.acquire() as conn, conn.transaction():
        view = await budget.snapshot(conn)
        assert (view.committed, view.held, view.remaining) == (
            99_000_000,
            21_000_000,
            0,
        )
        assert not await budget.reserve(
            conn, window, b"extra", b"binding", CostCeiling(1, 0, 0)
        )
        assert await budget.audit_statement(
            conn, fixed_micros=20_000_000, charges=charges
        )
        with pytest.raises(BudgetConflict):
            await budget.activate(
                conn, replace(window, ends_at=window.ends_at + timedelta(days=1))
            )
        unknown = next(iter(first))
        charges[unknown] -= 1
        assert await budget.audit_statement(
            conn, fixed_micros=20_000_000, charges=charges
        )
        if underreport:
            settled = next(
                key for key in charges if key not in first and key[1] == Expense.MODEL
            )
            charges[settled] -= 1
        else:
            charges[unknown] += 2
        assert not await budget.audit_statement(
            conn, fixed_micros=20_000_000, charges=charges
        )
    async with pool.acquire() as conn, conn.transaction():
        after = await SponsorBudget(budget.campaign).snapshot(conn)
        assert after.paused and after.held + after.committed == 120_000_000
        assert not await budget.audit_statement(
            conn, fixed_micros=20_000_001, charges={}
        )


@pytest.mark.parametrize("ledger", [1_000_000], indirect=True)
async def test_attempts_partition_one_claim_across_workers_retries_and_restart(ledger):
    pool, budget, window = ledger
    expires = window.ends_at
    op, user = b"turn", b"owner"

    async def attempt(amount, *, binding=user, deadline=expires):
        async with pool.acquire() as conn, conn.transaction():
            return await SponsorBudget(budget.campaign).authorize_dispatch(
                conn, window, op, binding, amount, expires_at=deadline
            )

    async with pool.acquire() as conn, conn.transaction():
        await budget.install(conn)
        assert await budget.reserve(conn, window, op, user, CostCeiling(101, 50, 0))
    assert not await attempt(1)
    async with pool.acquire() as conn, conn.transaction():
        assert await budget.claim(
            conn, window, op, user, Expense.MODEL, 101, expires_at=expires
        )
    assert not await attempt(1, binding=b"other")
    assert not await attempt(1, deadline=window.starts_at)
    assert await attempt(0)
    with pytest.raises(ValueError):
        await attempt(-1)
    assert (await asyncio.gather(*(attempt(50) for _ in range(4)))).count(expires) == 2
    assert await attempt(1)
    assert not await attempt(1)
    async with pool.acquire() as conn, conn.transaction():
        assert (await budget.snapshot(conn)).held == window.fixed_hold_micros + 50
        await budget.reconcile(conn, op, Expense.MODEL, 12)
    assert not await attempt(0)
    async with pool.acquire() as conn, conn.transaction():
        assert await budget.reserve(
            conn, window, b"second", user, CostCeiling(101, 0, 0)
        )
        assert await budget.claim(
            conn, window, b"second", user, Expense.MODEL, 101, expires_at=expires
        )
        await budget.pause(conn)
        assert not await budget.authorize_dispatch(
            conn, window, b"second", user, 1, expires_at=expires
        )


@pytest.mark.parametrize("ledger", [1_000_000], indirect=True)
async def test_dispatch_scope_pins_binding_revocation_and_child_lifetime(ledger, tmp_path):
    from kestrel_sdk.spending import InferenceTariff

    from kestrel_sovereign.services.sponsor_dispatch import (
        DispatchAuthority,
        DispatchDenied,
        SponsorPolicy,
        ToolAllowance,
        current_dispatch,
        sponsored_dispatch,
    )

    pool, budget, window = ledger
    async with pool.acquire() as conn, conn.transaction():
        await budget.reserve(conn, window, b"bound", b"owner", CostCeiling(50, 0, 0))
        await budget.claim(
            conn,
            window,
            b"bound",
            b"owner",
            Expense.MODEL,
            50,
            expires_at=window.ends_at,
        )

    async def active(conn):
        return await conn.fetchval(
            "SELECT NOT paused FROM kestrel_sponsor_budgets WHERE campaign=$1",
            budget.campaign,
        )

    authority = DispatchAuthority(
        pool, budget, window, b"bound", b"owner", window.ends_at, active
    )
    policy = SponsorPolicy(
        model="deepseek/flash",
        provider_slug="provider",
        provider_context_tokens=2,
        credential="unit-test-sponsor-only",
        tariff=InferenceTariff(2, 1, 1, 1, 0),
        tools=(
            ToolAllowance(feature="Tasks", tool="list", micros=30),
            ToolAllowance(feature="MemoryFeature", tool="recall_recent", micros=0),
        ),
    )
    assert "unit-test-sponsor-only" not in repr(policy)
    assert (
        SponsorPolicy.model_validate_json(
            policy.model_dump_json().replace("**********", "unit-test-sponsor-only")
        )
        == policy
    )
    done = asyncio.Event()

    async def later():
        await done.wait()
        await current_dispatch().authorize(1)

    from contextlib import asynccontextmanager, suppress

    @asynccontextmanager
    async def nested():
        async with pool.acquire() as conn, conn.transaction():
            yield conn

    with sponsored_dispatch(replace(authority, checkout=nested), policy):
        with pytest.raises(DispatchDenied, match="top-level"):
            await current_dispatch().authorize(1)

    @asynccontextmanager
    async def suppressing():
        async with pool.acquire() as conn:
            with suppress(DispatchDenied):
                yield conn

    with sponsored_dispatch(replace(authority, checkout=suppressing), policy):
        with pytest.raises(DispatchDenied, match="did not commit"):
            await current_dispatch().authorize(51)
    assert (
        await pool.fetchval(
            "SELECT dispatched FROM kestrel_sponsor_expenses WHERE operation=$1",
            b"bound",
        )
        == 0
    )
    from kestrel_sovereign.features.memory.feature import MemoryFeature
    from kestrel_sovereign.kestrel_agent import KestrelAgent

    agent = KestrelAgent("did:test:budget", storage_path=str(tmp_path / "agent.db"))
    memory = MemoryFeature(agent)
    agent.features[memory.name] = memory
    agent._cached_features_prompt = agent._build_features_prompt_section()
    assert memory.tool_description in agent._assemble_post_build_system_prompt("test", None)
    with sponsored_dispatch(authority, policy):
        assert not agent._visible_known_tool_names()
        assert memory.tool_description not in agent._assemble_post_build_system_prompt("test", None)
        assert agent._build_features_prompt_section() == agent._cached_features_prompt
        agent._register_explored_feature_tools(memory)
        assert agent._visible_known_tool_names() == {"recall_recent"}
        assert "delete_conversation" in agent._known_tool_names()

        with pytest.raises(DispatchDenied, match="Complete companion setup"):
            await KestrelAgent._handle_bootstrap(None, "start")
        task = asyncio.create_task(later())
        await current_dispatch().tool(["Tasks", "list"])
        with pytest.raises(DispatchDenied):
            await current_dispatch().tool(["Tasks", "list"])
        with pytest.raises(DispatchDenied):
            await current_dispatch().tool(["Other", "list"])
        with pytest.raises(DispatchDenied), sponsored_dispatch(authority, policy):
            pytest.fail("nested grants are forbidden")
    assert current_dispatch() is None
    assert "delete_conversation" in agent._visible_known_tool_names()
    assert memory.tool_description in agent._assemble_post_build_system_prompt("test", None)
    done.set()
    with pytest.raises(DispatchDenied):
        await task
    async with pool.acquire() as conn, conn.transaction():
        await budget.pause(conn)
    with sponsored_dispatch(authority, policy), pytest.raises(DispatchDenied):
        await current_dispatch().authorize(1)


@pytest.mark.parametrize(
    ("stream", "withdraw"), [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("region", ["global", "us"])
@pytest.mark.parametrize("ledger", [1_000_000], indirect=True)
async def test_real_openrouter_client_uses_sponsor_and_debits_each_wire_attempt(
    ledger, stream, withdraw, region, monkeypatch, tmp_path
):
    import json
    import secrets

    import openai
    from kestrel_sdk.spending import InferenceTariff

    from kestrel_sovereign.llm.provider_registry import ProviderRegistry
    from kestrel_sovereign.llm.service import LLMService
    from kestrel_sovereign.llm.sponsor_transport import SponsorTransport
    from kestrel_sovereign.services.sponsor_dispatch import (
        DispatchAuthority,
        DispatchDenied,
        SponsorPolicy,
        current_dispatch,
        sponsored_dispatch,
    )

    pool, budget, window = ledger
    tariff = InferenceTariff(400000, 500, 750000, 4500000, 550)
    regional = region == "us"
    us_url = "https://us.openrouter.ai/api/v1"
    global_url = "https://openrouter.ai/api/v1"
    base_url, other_url = (us_url, global_url) if regional else (global_url, us_url)
    policy = SponsorPolicy(
        model="deepseek/deepseek-v4.1-flash-1214" if regional else "openai/gpt-5.4-mini",
        provider_slug="fireworks/us" if regional else "openai",
        provider_context_tokens=400000,
        credential=secrets.token_hex(24),
        tariff=tariff,
        region=region,
    )
    async with pool.acquire() as conn, conn.transaction():
        assert await budget.reserve(
            conn, window, b"operation", b"binding", CostCeiling(tariff.ceiling(), 0, 0)
        )
        assert await budget.claim(
            conn,
            window,
            b"operation",
            b"binding",
            Expense.MODEL,
            tariff.ceiling(),
            expires_at=window.ends_at,
        )

    async def active(conn):
        return await conn.fetchval("SELECT current_timestamp < $1", window.ends_at)

    with pytest.raises(ValueError, match="full context"):
        SponsorPolicy(
            model=policy.model,
            credential=policy.credential,
            tariff=tariff,
            provider_slug=policy.provider_slug,
            provider_context_tokens=400001,
        )
    registered = ProviderRegistry({})._build_route(
        "openrouter",
        "sponsored",
        {"is_cloud": True},
        {
            "adapter": "OpenRouterAdapter",
            "base_url": base_url + "/",
            "api_key": secrets.token_hex(24),
        },
    )
    assert registered is not None
    adapter = registered.adapter
    assert adapter.base_url == base_url
    grant = DispatchAuthority(
        pool, budget, window, b"operation", b"binding", window.ends_at, active
    )
    assert grant.reference == replace(grant).reference
    assert grant.reference != replace(grant, budget=SponsorBudget("other")).reference
    async with registered.client as owner:
        async with adapter._client_lifetime(owner) as original:
            assert original is owner
        with sponsored_dispatch(grant, policy):
            service = LLMService(agent_data_dir=tmp_path)
            original_routes = service.providers
            try:
                from kestrel_sovereign.kestrel_agent import KestrelAgent

                # Bind the real adapter under a host-defined route. The
                # catalog prefix is not the vendor selected for dispatch.
                service.config["route_priority"] = ["openrouter:sponsored"]
                route = {
                    "name": "openrouter:sponsored",
                    "vendor": "openrouter",
                    "route": "sponsored",
                    "adapter": adapter,
                    "client": owner,
                    "model": policy.model,
                    "base_url": base_url,
                    "is_local": False,
                    "is_cloud": True,
                }
                service.providers = []
                with pytest.raises(DispatchDenied, match="No eligible sponsor route"):
                    service.sponsored_model_override()
                service.providers = [route]
                agent = KestrelAgent(
                    "did:test:selector", storage_path=str(tmp_path / "route.db"), llm_service=service
                )
                override = await agent.check_solvency()
                assert override == f"{route['name']}/{policy.model}"
                routes, model = service.resolve_provider_routing(model_override=override)
                assert routes == [route]
                assert model == policy.model

                with pytest.raises(DispatchDenied, match="Unapproved sponsor model"):
                    await service.get_response_with_model("unapproved:latest", "", "Oi")
            finally:
                service.providers = original_routes
                await service.close()

            # Real provider leaf closes the coroutine without touching the
            # owner's client, even on the explicit-model path.
            attempt = owner.chat.completions.create(model=policy.model, messages=[])
            from kestrel_sovereign.llm.invocation_context import LLMInvocationContext

            with pytest.raises(DispatchDenied):
                await LLMService._run_provider_attempt(
                    None,
                    attempt,
                    "owner",
                    policy.model,
                    path="get_response_with_model",
                    invocation_context=LLMInvocationContext(),
                    route={"adapter": owner},
                )
            assert attempt.cr_frame is None
            guard = SponsorTransport(current_dispatch())
            from kestrel_sovereign.services.sponsor_dispatch import sponsor_routes

            public = {"adapter": adapter, "base_url": base_url}
            assert sponsor_routes(
                [
                    {"adapter": adapter, "base_url": "https://example.org/api/v1"},
                    {"adapter": adapter, "base_url": other_url},
                    {"adapter": adapter, "local": True},
                    public,
                ]
            ) == [public]
            if regional:
                async with openai.AsyncOpenAI(
                    api_key=owner.api_key, base_url=global_url
                ) as global_client:
                    implicit_global = {"adapter": adapter, "client": global_client}
                    assert sponsor_routes(
                        [implicit_global, {**public, "client": global_client}, public]
                    ) == [public]
            endpoint = {
                "tag": policy.provider_slug,
                "context_length": policy.provider_context_tokens,
                "pricing": {
                    "prompt": "0.00000075",
                    "completion": "0.0000045",
                    "input_cache_read": "0.000000075",
                },
            }
            catalog = {"id": policy.model, "endpoints": [endpoint]}
            guard.require_bounded_endpoints(catalog)
            with pytest.raises(DispatchDenied, match="missing"):
                guard.require_bounded_endpoints(
                    {**catalog, "endpoints": [{**endpoint, "tag": "other"}]}
                )
            for key, price in (
                ("input_cache_write", "0.0000015"),
                ("input_cache_write_1h", "0.000003"),
                ("input_cache_read", "0.000000751"),
                ("internal_reasoning", "0.0001"),
                ("input_cache_read", "NaN"),
                ("input_cache_read", "unknown"),
            ):
                other = {
                    **endpoint,
                    "tag": f"{policy.provider_slug}/variant",
                    "pricing": {**endpoint["pricing"], key: price},
                }
                with pytest.raises(DispatchDenied):
                    guard.require_bounded_endpoints(
                        {**catalog, "endpoints": [endpoint, other]}
                    )
            for invalid in ([], [{}], [{**endpoint, "context_length": 400001}]):
                with pytest.raises(DispatchDenied):
                    guard.require_bounded_endpoints({**catalog, "endpoints": invalid})
            with pytest.raises(DispatchDenied):
                guard.client("https://example.org/api/v1")
            with pytest.raises(DispatchDenied):
                guard.client(other_url)
            with pytest.raises(DispatchDenied):
                LLMService._resolve_concrete_model(
                    None, policy.model, {"adapter": owner}
                )
            with pytest.raises(DispatchDenied):
                guard.options("other/model", {})
            with pytest.raises(DispatchDenied):
                guard.options(
                    policy.model, {"extra_body": {"plugins": [{"id": "web"}]}}
                )
            for route in (
                {"is_local": True},
                {"base_url": "https://example.org/api/v1"},
            ):
                with pytest.raises(DispatchDenied):
                    LLMService._resolve_concrete_model(
                        None, policy.model, {"adapter": adapter, **route}
                    )
            async with openai.AsyncOpenAI(
                api_key=owner.api_key, base_url="https://example.org/api/v1"
            ) as gateway:
                with pytest.raises(DispatchDenied):
                    async with adapter._client_lifetime(gateway):
                        pytest.fail("private endpoint replaced")
                assert not gateway.is_closed()
            monkeypatch.setenv(
                "OPENAI_CUSTOM_HEADERS", f"Authorization: Bearer {owner.api_key}"
            )
            async with adapter._client_lifetime(owner) as client:
                assert (
                    client.api_key
                    == policy.credential.get_secret_value()
                    != owner.api_key
                )
                assert client.max_retries == 0 and not client._client.follow_redirects
                wire_guard = client._client._transport.guard
                assert wire_guard.dispatch is current_dispatch()
                assert (
                    client.default_headers["Authorization"]
                    == f"Bearer {client.api_key}"
                )
                opts = adapter._prepare_chat_completion_request(
                    {"max_completion_tokens": 900}, model=policy.model
                )
                assert opts["max_completion_tokens"] == 500
                body = dict(
                    model=policy.model,
                    stream=stream,
                    messages=[{"role": "user", "content": "Oi"}],
                    **opts.pop("extra_body"),
                    **opts,
                )
                assert body["session_id"] == grant.reference
                assert body["provider"]["only"] == [policy.provider_slug]
                if regional:
                    assert body["provider"]["zdr"] is True
                    assert body["provider"]["data_collection"] == "deny"
                    assert body["service_tier"] == "default"
                    assert client.default_headers["X-OpenRouter-Cache"] == "false"
                else:
                    assert "zdr" not in body["provider"]
                    assert "service_tier" not in body

                # Exercise the transport's guard offline without sending requests.
                async def check(*, headers=None, destination=None, **replace):
                    from openai._models import FinalRequestOptions

                    req = client._build_request(
                        FinalRequestOptions.construct(
                            method="post",
                            url="/chat/completions",
                            json_data={**body, **replace},
                            headers=headers or {},
                        )
                    )
                    if destination:
                        req.url = req.url.copy_with(host=destination)
                    assert json.loads(req.content)["stream"] is stream
                    await wire_guard.authorize(req)

                with pytest.raises(DispatchDenied, match="authorization"):
                    await check(headers={"Authorization": f"Bearer {owner.api_key}"})
                with pytest.raises(DispatchDenied, match="endpoint"):
                    await check(destination="openrouter.ai" if regional else "us.openrouter.ai")

                for invalid in (
                    {"provider": {}},
                    {"provider": {**body["provider"], "only": ["other"]}},
                    {"provider": {**body["provider"], "only": ["deepseek"]}},
                    {"provider": {**body["provider"], "allow_fallbacks": True}},
                    {"service_tier": "spot"},
                    {"n": 2},
                    {"max_completion_tokens": 501},
                    {"tools": [{"type": "web_search"}]},
                    {"plugins": [{}]},
                ):
                    with pytest.raises(DispatchDenied):
                        await check(**invalid)
                if regional:
                    with pytest.raises(DispatchDenied, match="authorization"):
                        await check(headers={"X-OpenRouter-Cache": "true"})
                    for policy_override in ({"zdr": False}, {"data_collection": "allow"}):
                        with pytest.raises(DispatchDenied, match="Unbounded"):
                            await check(provider={**body["provider"], **policy_override})
                if withdraw:
                    from kestrel_sovereign.execution_custody import (
                        bind_native_execution_admission,
                    )

                    async def stop_sponsor():
                        async with pool.acquire() as conn, conn.transaction():
                            await budget.pause(conn)

                    with (
                        bind_native_execution_admission(stop_sponsor),
                        pytest.raises(DispatchDenied),
                    ):
                        await check()
                    assert (
                        await pool.fetchval(
                            "SELECT dispatched FROM kestrel_sponsor_expenses WHERE operation=$1",
                            grant.operation,
                        )
                        == 0
                    )
                elif stream:
                    from kestrel_sovereign.execution_custody import (
                        bind_native_execution_admission,
                    )

                    entered_admission = False
                    until = datetime.now(UTC) + timedelta(seconds=1)
                    await pool.execute(
                        "UPDATE kestrel_sponsor_expenses SET dispatch_until=$1 WHERE operation=$2",
                        until,
                        grant.operation,
                    )

                    async def hold_until_expired():
                        nonlocal entered_admission
                        entered_admission = True
                        while (
                            remaining := (until - datetime.now(UTC)).total_seconds()
                        ) > 0:
                            await asyncio.sleep(remaining)

                    with (
                        bind_native_execution_admission(hold_until_expired),
                        pytest.raises(DispatchDenied, match="unavailable"),
                    ):
                        await check()
                    assert entered_admission
                    assert (
                        await pool.fetchval(
                            "SELECT dispatched FROM kestrel_sponsor_expenses WHERE operation=$1",
                            grant.operation,
                        )
                        == 0
                    )
                else:
                    await check()
                with pytest.raises(DispatchDenied):
                    await check()
            assert not owner.is_closed()


async def test_shared_provider_limit_cannot_reset_at_restart_or_change_of_turn(ledger):
    pool, _, original = ledger
    window = replace(original, fixed_hold_micros=100)
    budget = SponsorBudget("provider")
    async with pool.acquire() as conn, conn.transaction():
        await budget.activate(conn, window, provider_limit=90)
        for proposed in (None, 91, 101):
            with pytest.raises(BudgetConflict):
                await budget.activate(conn, window, provider_limit=proposed)
        for key in (b"first", b"second"):
            await budget.reserve(conn, window, key, key, CostCeiling(90, 0, 0))
            assert await budget.claim(
                conn, window, key, key, Expense.MODEL, 90, expires_at=window.ends_at
            )
    async with pool.acquire() as conn, conn.transaction(isolation="repeatable_read"):
        with pytest.raises(BudgetConflict, match="READ COMMITTED"):
            await budget.authorize_dispatch(
                conn, window, b"first", b"first", 70, expires_at=window.ends_at
            )
    async with pool.acquire() as conn, conn.transaction():
        assert await budget.authorize_dispatch(
            conn, window, b"first", b"first", 70, expires_at=window.ends_at
        )
    async with pool.acquire() as conn, conn.transaction():
        restarted = SponsorBudget("provider")
        await restarted.activate(conn, window, provider_limit=90)
        assert not await restarted.authorize_dispatch(
            conn, window, b"second", b"second", 21, expires_at=window.ends_at
        )
        assert await restarted.reconcile(conn, b"first", Expense.MODEL, 69)
        assert await restarted.authorize_dispatch(
            conn, window, b"second", b"second", 21, expires_at=window.ends_at
        )


async def test_reviewed_delivery_requires_the_original_authorized_upper_bound(ledger):
    pool, budget, window = ledger
    priced = SponsorBudget(budget.campaign, delivery_rate_micros=5)
    async with pool.acquire() as conn, conn.transaction():
        assert await priced.reserve(conn, window, b"key", b"owner", CostCeiling(0, 5, 0))
        assert not await priced.claim(
            conn, window, b"key", b"owner", Expense.DELIVERY, 4, expires_at=window.ends_at
        )
        assert not await priced.claim(
            conn, window, b"key", b"wrong", Expense.DELIVERY, 5, expires_at=window.ends_at
        )
        assert await priced.claim(
            conn, window, b"key", b"owner", Expense.DELIVERY, 5, expires_at=window.ends_at
        )
        await priced.record_pending(conn, b"key", Expense.DELIVERY, b"receipt")
        await priced.pause(conn)
        assert await budget.confirm_delivery(conn, b"receipt")
        assert (await budget.snapshot(conn)).committed == 5


@pytest.mark.parametrize("rate", [0, 2])
@pytest.mark.parametrize("check", ["statement", "reconcile"])
async def test_pending_delivery_cannot_exceed_its_claimed_rate(ledger, rate, check):
    pool, restarted, window = ledger
    sender = SponsorBudget(restarted.campaign, delivery_rate_micros=rate)
    async with pool.acquire() as conn, conn.transaction():
        assert await sender.reserve(conn, window, b"key", b"owner", CostCeiling(0, 5, 0))
        assert await sender.claim(
            conn, window, b"key", b"owner", Expense.DELIVERY, 5, expires_at=window.ends_at
        )
        await sender.record_pending(conn, b"key", Expense.DELIVERY, b"receipt")
    async with pool.acquire() as conn, conn.transaction():
        if check == "statement":
            assert await restarted.audit_statement(
                conn, fixed_micros=0, charges={(b"key", Expense.DELIVERY): rate}
            )
            assert not await restarted.audit_statement(
                conn, fixed_micros=0, charges={(b"key", Expense.DELIVERY): rate + 1}
            )
            assert (await restarted.snapshot(conn)).paused
        else:
            with pytest.raises(BudgetConflict, match="authorized upper bound"):
                await restarted.reconcile(conn, b"key", Expense.DELIVERY, rate + 1)
        assert (await restarted.snapshot(conn)).held == 5
        assert await restarted.confirm_delivery(conn, b"receipt")
        assert (await restarted.snapshot(conn)).committed == rate


async def test_pre_dispatch_schema_upgrades_on_old_host_restart(ledger):
    pool, budget, window = ledger
    async with pool.acquire() as conn, conn.transaction():
        assert await budget.reserve(
            conn, window, b"old", b"owner", CostCeiling(0, 5, 0)
        )
        assert await budget.claim(
            conn,
            window,
            b"old",
            b"owner",
            Expense.DELIVERY,
            5,
            expires_at=window.ends_at,
        )
        await budget.record_pending(conn, b"old", Expense.DELIVERY, b"late")
        await conn.execute(
            "ALTER TABLE kestrel_sponsor_budgets DROP COLUMN provider_limit"
        )
        await conn.execute(
            "ALTER TABLE kestrel_sponsor_expenses DROP COLUMN dispatched"
        )
        await conn.execute(
            "ALTER TABLE kestrel_sponsor_expenses DROP COLUMN dispatch_until"
        )
        assert (
            await budget.activate(conn, window, receipts_only=True)
        ).window == window
        assert not await conn.fetchval(
            "SELECT EXISTS(SELECT FROM pg_attribute WHERE attrelid='kestrel_sponsor_expenses'::regclass AND attname='dispatch_until' AND NOT attisdropped)"
        )
        assert await budget.reserve(
            conn, window, b"legacy", b"owner", CostCeiling(10, 0, 0)
        )
        assert await budget.claim(
            conn,
            window,
            b"legacy",
            b"owner",
            Expense.MODEL,
            10,
            expires_at=window.ends_at,
        )
        assert await budget.reconcile(conn, b"legacy", Expense.MODEL, 0)
        assert await budget.confirm_delivery(conn, b"late")
        assert await budget.audit_statement(
            conn,
            fixed_micros=0,
            charges={(b"legacy", Expense.MODEL): 0, (b"old", Expense.DELIVERY): 5},
        )
        assert not await budget.confirm_delivery(conn, b"late")
        assert (await budget.activate(conn, window)).committed == 5
        assert await budget.reserve(
            conn, window, b"key", b"owner", CostCeiling(1, 0, 0)
        )
        assert not await budget.authorize_dispatch(
            conn, window, b"key", b"owner", 1, expires_at=window.ends_at
        )
        assert (await budget.activate(conn, window, receipts_only=True)).held == 1


@pytest.mark.parametrize("ledger", [10], indirect=True)
async def test_reconstructed_grant_cannot_extend_original_claim(ledger):
    pool, budget, window = ledger
    async with pool.acquire() as conn, conn.transaction():
        assert await budget.reserve(
            conn, window, b"expiry", b"owner", CostCeiling(10, 0, 0)
        )
        until = window.ends_at - timedelta(hours=1)
        assert await budget.claim(
            conn, window, b"expiry", b"owner", Expense.MODEL, 10, expires_at=until
        )
        assert (
            await conn.fetchval("SELECT dispatch_until FROM kestrel_sponsor_expenses")
            == until
        )
        await conn.execute(
            "UPDATE kestrel_sponsor_expenses SET dispatch_until=clock_timestamp()"
        )
    async with pool.acquire() as conn, conn.transaction():
        assert not await SponsorBudget(budget.campaign).authorize_dispatch(
            conn, window, b"expiry", b"owner", 1, expires_at=window.ends_at
        )


async def test_receipts_before_first_install_cannot_create_a_ledger(ledger):
    pool, budget, window = ledger
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("SET LOCAL search_path = pg_catalog")
        with pytest.raises(BudgetConflict, match="No spending window"):
            await budget.activate(conn, window, receipts_only=True)
        assert await conn.fetchval(
            "SELECT to_regclass('kestrel_sponsor_budgets') IS NULL"
        )


async def test_legacy_claim_cannot_acquire_paid_authority(ledger):
    pool, budget, window = ledger
    async with pool.acquire() as conn, conn.transaction():
        with pytest.raises(BudgetConflict, match="No spending window"):
            await SponsorBudget("unused").activate(conn, window, receipts_only=True)
        assert await budget.reserve(conn, window, b"op", b"id", CostCeiling(100, 0, 0))
        assert await budget.claim(
            conn, window, b"op", b"id", Expense.MODEL, 100, expires_at=window.ends_at
        )
        assert not await budget.authorize_dispatch(
            conn, window, b"op", b"id", 1, expires_at=window.ends_at
        )


@pytest.mark.parametrize("ledger", [100], indirect=True)
async def test_statement_cannot_exceed_authorized_attempts(ledger):
    pool, budget, window = ledger
    async with pool.acquire() as conn, conn.transaction():
        assert await budget.reserve(conn, window, b"op", b"id", CostCeiling(100, 0, 0))
        assert await budget.claim(
            conn, window, b"op", b"id", Expense.MODEL, 100, expires_at=window.ends_at
        )
        assert await budget.authorize_dispatch(
            conn, window, b"op", b"id", 50, expires_at=window.ends_at
        )
        with pytest.raises(BudgetConflict):
            await budget.reconcile(conn, b"op", Expense.MODEL, 51)
        assert not await budget.audit_statement(
            conn, fixed_micros=0, charges={(b"op", Expense.MODEL): 51}
        )
        assert (await budget.snapshot(conn)).paused


async def test_provider_hold_is_counted_once_through_settlement_and_restart(ledger):
    pool, _, original = ledger
    window = replace(original, limit_micros=100, fixed_hold_micros=100)
    budget = SponsorBudget("prepaid")
    op, owner = b"one", b"owner"
    async with pool.acquire() as conn, conn.transaction():
        await budget.activate(conn, window, provider_limit=100)
        assert not await budget.reserve(
            conn, window, b"too much", owner, CostCeiling(101, 0, 0)
        )
        assert not await budget.reserve(
            conn, window, b"delivery", owner, CostCeiling(0, 1, 0)
        )
        assert await budget.reserve(conn, window, op, owner, CostCeiling(100, 0, 0))
        assert await budget.claim(
            conn, window, op, owner, Expense.MODEL, 100, expires_at=window.ends_at
        )
        assert await budget.authorize_dispatch(
            conn, window, op, owner, 100, expires_at=window.ends_at
        )
        pending = await budget.snapshot(conn)
        assert (
            pending.held == 100 and pending.remaining == pending.provider.remaining == 0
        )
        assert pending.provider.held == 100 and pending.provider.committed == 0
        assert await budget.reconcile(conn, op, Expense.MODEL, 80)
    async with pool.acquire() as conn, conn.transaction():
        view = await SponsorBudget("prepaid").activate(conn, window, provider_limit=100)
        assert (view.remaining, view.held, view.committed) == (0, 100, 0)
        assert (
            view.provider.remaining,
            view.provider.held,
            view.provider.committed,
        ) == (20, 0, 80)
        assert not await budget.reserve(
            conn, window, b"over", owner, CostCeiling(21, 0, 0)
        )
        assert await budget.reserve(conn, window, b"last", owner, CostCeiling(20, 0, 0))
        await budget.cancel_operation(conn, b"last")
        assert await budget.snapshot(conn) == view
        charges = {(op, Expense.MODEL): 80}
        assert await budget.audit_statement(conn, fixed_micros=0, charges=charges)
        assert not await budget.audit_statement(conn, fixed_micros=1, charges=charges)
        assert (await budget.snapshot(conn)).paused
