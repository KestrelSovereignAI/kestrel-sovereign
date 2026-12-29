"""Strategy tools hand back the exact arguments for a scoped recall_get."""

from types import SimpleNamespace

import pytest

from kestrel_sdk.tools.result import ToolResultStatus
from kestrel_sovereign.features.save.feature import SaveFeature
from kestrel_sovereign.features.strategic_memory.feature import StrategicMemoryFeature
from kestrel_sovereign.privacy import PrivacyMode
from kestrel_sovereign.storage.async_graph_store import record_graph_node_owner
from tests.utils.recall_storage import governed_storage


async def _features(directory, did, storage):
    directory.mkdir(exist_ok=True)
    features = {}
    agent = SimpleNamespace(
        did=did, agent_id=did, agent_data_dir=str(directory),
        storage=storage, features=features, get_feature=features.get,
    )
    strategy, save = StrategicMemoryFeature(agent), SaveFeature(agent)
    for feature in (strategy, save):
        await feature.initialize()
        features[feature.name] = feature
    return strategy, save


@pytest.mark.parametrize("owner", ["did:test:one", "did:test:two"])
async def test_search_references_round_trip_without_expanding_scope(tmp_path, owner):
    async with governed_storage(str(tmp_path / "owner.db"), owner) as (storage, _):
        strategy, save = await _features(tmp_path / "owner", owner, storage)
        pattern = await strategy.strategy_add_pattern("review the evidence")
        blocker = await strategy.strategy_add_blocker("#17", "review the hold")
        result = await strategy.strategy_search("review")
        assert result.status is ToolResultStatus.OK
        assert result.data["count"] == 2
        hits = {item["kind"]: item for item in result.data["matches"]}
        # Bind both identities to the same database, so the refused node exists.
        other_id = "did:test:other"
        async with governed_storage(str(tmp_path / "owner.db"), other_id) as (other, raw):
            _, foreign = await _features(tmp_path / "other", other_id, other)
            for kind, added, expected in (
                ("pattern", pattern, "review the evidence"),
                ("blocker", blocker, "review the hold"),
            ):
                hit = hits[kind]
                assert hit["id"] == added.data[f"{kind}_id"]
                assert hit["retired"] is False
                assert hit["projection_status"] == "unchecked"
                args = hit["recall_get"]
                assert set(args) == {"node_type", "item_id"}
                assert args["node_type"] == f"strategy_{kind}"
                assert args["item_id"] != hit["id"]
                read = await save.recall_get(**args)
                assert read.status is ToolResultStatus.OK, read.error
                assert read.data["result"]["properties"]["text"] == expected
                refused = await foreign.recall_get(**args)
                assert refused.status is ToolResultStatus.ERROR
                assert "not found" in refused.error
                assert refused.data["missing"] == "not_found"
                # Even a shared graph node still belongs to the writer's scope.
                await record_graph_node_owner(raw.db, args["item_id"], other_id)
                assert await raw.graph.get_node(args["item_id"]) is not None
                refused = await foreign.recall_get(**args)
                assert refused.status is ToolResultStatus.ERROR
                assert refused.data["missing"] == "foreign"


async def test_retired_search_hit_does_not_grant_historical_access(tmp_path):
    owner = "did:test:archive"
    async with governed_storage(str(tmp_path / "archive.db"), owner) as (storage, _):
        strategy, save = await _features(tmp_path, owner, storage)
        pattern = await strategy.strategy_add_pattern("original observation")
        blocker = await strategy.strategy_add_blocker("#18", "original hold")
        original = await strategy.strategy_search("original")
        await strategy.strategy_supersede_pattern(pattern.data["pattern_id"])
        await strategy.strategy_resolve_blocker(blocker.data["blocker_id"])
        assert (await strategy.strategy_search("original")).data["count"] == 0
        history = await strategy.strategy_search("original", include_retired=True)
        assert history.data["count"] == 2
        for hit in history.data["matches"]:
            assert hit["retired"] is True
            args = hit["recall_get"]
            assert args in [r["recall_get"] for r in original.data["matches"]]
            refused = await save.recall_get(**args)
            assert refused.data["missing"] == "retired"
            historical = await save.recall_get(**args, include_retired=True)
            assert historical.status is ToolResultStatus.OK, historical.error
            assert historical.data["result"]["properties"]["row_id"] == hit["id"]


async def test_search_does_not_invent_a_scope_when_identity_is_missing(tmp_path):
    strategy, _ = await _features(tmp_path, "", None)
    saved = await strategy.strategy_add_pattern("missing identity")
    hit, = (await strategy.strategy_search("missing")).data["matches"]
    assert hit["id"] == saved.data["pattern_id"]
    assert hit["recall_get"] is None
    assert hit["projection_reason"] == "no_agent_identity"


async def test_search_reference_cannot_bypass_a_privacy_transition(tmp_path):
    owner = "did:test:privacy"
    async with governed_storage(str(tmp_path / "privacy.db"), owner) as (storage, _):
        strategy, save = await _features(tmp_path, owner, storage)
        await strategy.strategy_add_pattern("restricted material")
        hit, = (await strategy.strategy_search("restricted")).data["matches"]
        storage.set_privacy_mode(PrivacyMode.ANONYMOUS)
        refused = await save.recall_get(**hit["recall_get"])
        assert refused.data["refused"] == "privacy"


async def test_textless_record_has_no_graph_address(tmp_path):
    strategy, _ = await _features(tmp_path, "did:test:blank", None)
    saved = await strategy.strategy_add_pattern("", source="incomplete")
    hit, = (await strategy.strategy_search("incomplete")).data["matches"]
    assert hit["id"] == saved.data["pattern_id"]
    assert hit["recall_get"] is None
    assert hit["projection_reason"] == "empty_text"


async def test_only_confirmed_unique_rows_offer_recall(tmp_path):
    strategy, _ = await _features(tmp_path, "did:test:partial", None)
    ledger = strategy._ledger
    unchanged = ledger.add_pattern("review confirmed")
    blank = ledger.add_pattern("")
    blank["id"] = unchanged["id"]
    edited = ledger.add_pattern("review old")
    duplicate = ledger.add_pattern("review duplicate")
    alias = ledger.add_pattern("unrelated text outside the search results")
    alias["id"] = f" {duplicate['id']} "
    assert ledger.save() is None
    edited["pattern"] = "review new"
    pending = ledger.add_pattern("review pending")
    hits = (await strategy.strategy_search("review")).data["matches"]
    by_id = {hit["id"]: hit for hit in hits}
    assert len(hits) == 4
    assert by_id[unchanged["id"]]["recall_get"] is not None
    for row, reason in (
        (pending, "unconfirmed_row"),
        (edited, "unconfirmed_row"),
        (duplicate, "ambiguous_id"),
    ):
        hit = by_id[row["id"]]
        assert hit["projection_status"] == "unavailable"
        assert hit["projection_reason"] == reason
        assert hit["recall_get"] is None
