"""Store-agnostic fail-closed drift matrix, run through the reference adapter.

The engine's defining behavior: when the live flag layer and the derived
span/mirror layer cannot be proven equal, serving is refused -- never
best-effort.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import pytest

from jaenys import (
    Guard,
    RedactionDriftError,
    adapter_status,
    assert_adapter_current,
    load_guard_from_adapter,
    verify_guard_current,
)
from jaenys.adapters import InMemoryAdapter, StoreAdapter


def make_adapter(flags: dict[int, int], span_members: set[int]) -> InMemoryAdapter:
    adapter = InMemoryAdapter(flags)
    adapter.rebuild_derived_layer(span_members=span_members)
    return adapter


def test_clean_sync_serves() -> None:
    adapter = make_adapter({1: 0, 2: 1, 3: 0, 4: 0}, span_members={3, 4})
    assert_adapter_current(adapter)  # must not raise


def test_protocol_is_satisfied_structurally() -> None:
    assert isinstance(InMemoryAdapter(), StoreAdapter)


def test_flag_added_without_rebuild_refuses() -> None:
    adapter = make_adapter({1: 0, 2: 1}, span_members=set())
    adapter.set_flag(1, 1)  # live edit, no rebuild
    with pytest.raises(RedactionDriftError, match="stale"):
        assert_adapter_current(adapter)


def test_flag_cleared_without_rebuild_refuses() -> None:
    adapter = make_adapter({1: 0, 2: 1}, span_members=set())
    adapter.set_flag(2, 0)  # mirror now claims more than the live layer
    with pytest.raises(RedactionDriftError, match="stale"):
        assert_adapter_current(adapter)


def test_missing_span_layer_with_flags_refuses() -> None:
    adapter = InMemoryAdapter({1: 1})  # never derived
    with pytest.raises(RedactionDriftError, match="unavailable"):
        assert_adapter_current(adapter)


def test_missing_span_layer_without_flags_refuses_without_a_receipt() -> None:
    adapter = InMemoryAdapter({1: 0, 2: 0})
    with pytest.raises(RedactionDriftError) as caught:
        assert_adapter_current(adapter)
    assert caught.value.code == "span_layer_unavailable"


def test_derived_empty_span_layer_without_flags_serves() -> None:
    adapter = InMemoryAdapter({1: 0, 2: 0})
    adapter.rebuild_derived_layer()
    assert_adapter_current(adapter)


def test_lost_empty_span_layer_after_flag_clear_refuses() -> None:
    adapter = InMemoryAdapter({1: 1})
    adapter.rebuild_derived_layer()
    adapter.set_flag(1, 0)
    adapter.drop_span_layer()

    with pytest.raises(RedactionDriftError) as caught:
        assert_adapter_current(adapter)

    assert caught.value.code == "span_layer_unavailable"


def test_dropped_span_layer_after_load_refuses() -> None:
    adapter = make_adapter({1: 1}, span_members={1})
    guard = load_guard_from_adapter(adapter)
    adapter.drop_span_layer()
    with pytest.raises(RedactionDriftError, match="unavailable"):
        verify_guard_current(adapter.flagged_ids(), guard)


def test_dropped_span_layer_after_load_refuses_without_flags() -> None:
    adapter = make_adapter({1: 0, 2: 0}, span_members={2})
    guard = load_guard_from_adapter(adapter)
    adapter.drop_span_layer()
    with pytest.raises(RedactionDriftError) as caught:
        verify_guard_current(adapter.flagged_ids(), guard)
    assert caught.value.code == "span_layer_unavailable"


def test_unreachable_store_refuses() -> None:
    adapter = make_adapter({1: 1}, span_members=set())
    adapter.available = False
    with pytest.raises(RedactionDriftError, match="unreachable"):
        assert_adapter_current(adapter)


def test_guard_reflects_drift_introduced_after_load() -> None:
    adapter = make_adapter({1: 0, 2: 1}, span_members={2})
    guard = load_guard_from_adapter(adapter)
    verify_guard_current(adapter.flagged_ids(), guard)  # in sync at load
    adapter.set_flag(1, 1)
    with pytest.raises(RedactionDriftError, match="stale"):
        verify_guard_current(adapter.flagged_ids(), guard)
    adapter.rebuild_derived_layer()
    verify_guard_current(adapter.flagged_ids(), guard)  # rebuild restores service


def test_membership_change_after_load_refuses() -> None:
    """A span re-derivation can change membership without touching any flag.

    A long-lived materialized guard must refuse rather than keep serving its
    stale frozen member set -- and must never silently adopt the new set,
    because callers may already hold predicates built from the old ids.
    """

    adapter = make_adapter({1: 0, 2: 1, 3: 0}, span_members={3})
    guard = load_guard_from_adapter(adapter)
    verify_guard_current(adapter.flagged_ids(), guard)  # in sync at load
    adapter.rebuild_derived_layer(span_members={1, 3})
    with pytest.raises(RedactionDriftError, match="membership"):
        verify_guard_current(adapter.flagged_ids(), guard)
    reloaded = load_guard_from_adapter(adapter)  # reloading adopts the new set
    verify_guard_current(adapter.flagged_ids(), reloaded)


def test_membership_shrink_after_load_also_refuses() -> None:
    adapter = make_adapter({1: 0, 2: 1, 3: 0}, span_members={1, 3})
    guard = load_guard_from_adapter(adapter)
    adapter.rebuild_derived_layer(span_members={3})
    with pytest.raises(RedactionDriftError, match="membership"):
        verify_guard_current(adapter.flagged_ids(), guard)


def test_hand_built_guard_without_freshness_source_fails_closed() -> None:
    guard = Guard(span_member_ids=frozenset({1}), span_layer_ready=True)
    with pytest.raises(RedactionDriftError, match="freshness"):
        verify_guard_current([5], guard)
    with pytest.raises(RedactionDriftError, match="freshness"):
        verify_guard_current([], guard)
    with pytest.raises(RedactionDriftError) as caught:
        guard.classify(2, 0)
    assert caught.value.code == "guard_refresh_missing"


def test_guard_refuses_canonical_duplicate_live_flag_ids() -> None:
    adapter = make_adapter({1: 1}, span_members={1})
    guard = load_guard_from_adapter(adapter)
    with pytest.raises(RedactionDriftError, match="canonical duplicate"):
        verify_guard_current(["1", "01"], guard)


def test_guard_snapshots_mutable_mapping_before_verification() -> None:
    class SwitchingRow(Mapping[str, object]):
        def __init__(self) -> None:
            self.reads = 0
            self.first = {
                "record_id": 1,
                "sensitive": 1,
                "body": "hidden body",
            }
            self.second = {
                "record_id": 2,
                "sensitive": 0,
                "body": "visible body",
            }

        def __getitem__(self, key: str) -> object:
            source = self.first if self.reads < len(self.first) else self.second
            self.reads += 1
            return source[key]

        def __iter__(self) -> Iterator[str]:
            return iter(self.first)

        def __len__(self) -> int:
            return len(self.first)

    adapter = make_adapter({1: 1, 2: 0}, span_members={1})
    guard = load_guard_from_adapter(adapter)
    assert guard.annotate_rows([SwitchingRow()]) == []


def test_guard_refuses_rows_from_a_stale_flag_snapshot() -> None:
    adapter = make_adapter({1: 0, 2: 0}, span_members=set())
    guard = load_guard_from_adapter(adapter)
    stale_row = {"record_id": 1, "sensitive": 0, "body": "synthetic"}
    adapter.set_flag(1, 1)
    adapter.rebuild_derived_layer()

    with pytest.raises(RedactionDriftError) as caught:
        guard.annotate_rows([stale_row])

    assert caught.value.code == "stale_input_flags"


def test_adapter_status_reports_refusal_and_counts() -> None:
    adapter = make_adapter({1: 0, 2: 1, 3: 0}, span_members={3})
    report = adapter_status(adapter)
    assert report["layers_in_sync"] is True
    assert report["counts"] == {"records": 3, "flagged": 1}
    assert report["unique_span_member_ids"] == 1

    adapter.set_flag(1, 1)
    report = adapter_status(adapter)
    assert report["layers_in_sync"] is False
    assert "stale" in report["refusal"]


def test_bound_guard_sanitizes_freshness_callback_failures() -> None:
    def broken_snapshot():
        raise RuntimeError("stored-record-content")

    guard = Guard(
        span_member_ids=frozenset(),
        span_layer_ready=True,
        _assert_current=broken_snapshot,
    )

    with pytest.raises(RedactionDriftError) as raised:
        guard.annotate_rows([{"record_id": 1, "sensitive": 0}])

    assert "stored-record-content" not in str(raised.value)


def test_guard_refresh_sanitizes_callback_failures() -> None:
    def broken_refresh():
        raise RuntimeError("stored-record-content")

    guard = Guard(
        span_member_ids=frozenset(),
        span_layer_ready=True,
        span_sources=("span_members",),
        _refresh=broken_refresh,
    )

    with pytest.raises(RedactionDriftError) as raised:
        verify_guard_current([], guard)

    assert "stored-record-content" not in str(raised.value)


def test_adapter_snapshot_mapping_failures_are_sanitized() -> None:
    class BrokenSnapshot(Mapping[str, object]):
        def __getitem__(self, _key: str) -> object:
            raise RuntimeError("stored-record-content")

        def __iter__(self) -> Iterator[str]:
            return iter(("record_ids",))

        def __len__(self) -> int:
            return 1

    class BrokenAdapter:
        name = "broken-adapter"

        def verification_state(self) -> Mapping[str, object]:
            return BrokenSnapshot()

    with pytest.raises(RedactionDriftError) as raised:
        assert_adapter_current(BrokenAdapter())

    assert "stored-record-content" not in str(raised.value)


def test_adapter_snapshot_property_failures_are_sanitized() -> None:
    class BrokenAdapter:
        name = "broken-adapter"

        @property
        def verification_state(self):
            raise RuntimeError("stored-record-content")

    with pytest.raises(RedactionDriftError) as raised:
        assert_adapter_current(BrokenAdapter())

    assert raised.value.code == "adapter_snapshot_missing"
    assert "stored-record-content" not in str(raised.value)
    assert raised.value.__cause__ is None


def test_guard_classifies_a_custom_id_from_one_coercion() -> None:
    class FlippingId:
        def __init__(self) -> None:
            self.calls = 0
            self.current = 0

        def __int__(self) -> int:
            self.calls += 1
            self.current = 1 if self.calls == 1 else 2
            return self.current

        def __eq__(self, other: object) -> bool:
            return other == self.current

    adapter = make_adapter({1: 0, 2: 0}, span_members={1})
    guard = load_guard_from_adapter(adapter)
    record_id = FlippingId()

    assert guard.classify(record_id, 0) == "hidden"  # type: ignore[arg-type]
    assert record_id.calls == 1


def test_guard_refresh_rejects_non_boolean_readiness_without_truth_coercion() -> None:
    class TruthBomb:
        def __bool__(self):
            raise RuntimeError("stored-record-content")

    guard = Guard(
        span_member_ids=frozenset(),
        span_layer_ready=True,
        span_sources=("span_members",),
        _refresh=lambda: (
            TruthBomb(),
            ("span_members",),
            frozenset(),
            frozenset(),
        ),
    )

    with pytest.raises(RedactionDriftError) as raised:
        verify_guard_current([], guard)

    assert raised.value.code == "span_layer_unavailable"
    assert "stored-record-content" not in str(raised.value)
    assert raised.value.__cause__ is None
