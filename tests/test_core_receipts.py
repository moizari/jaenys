from __future__ import annotations

import pytest

from jaenys import (
    LayerReceipt,
    RedactionDriftError,
    refusal_details,
    verify_drift_witness,
    verify_layer_sync,
)
from jaenys.core import span_member_digest, span_version_member_digest


def test_missing_witness_refuses_even_without_members() -> None:
    with pytest.raises(RedactionDriftError) as raised:
        verify_drift_witness(None, span_layer_ready=False)
    assert raised.value.code == "witness_unavailable"


def test_empty_span_refuses_zero_count_with_nonempty_digest() -> None:
    contradictory = LayerReceipt(
        member_count=0,
        member_digest=LayerReceipt.from_members([9]).member_digest,
    )
    with pytest.raises(RedactionDriftError) as raised:
        verify_drift_witness(
            contradictory,
            span_layer_ready=True,
            span_member_ids=[],
        )
    assert raised.value.code == "witness_mismatch"


def test_missing_span_refuses_a_valid_empty_receipt() -> None:
    with pytest.raises(RedactionDriftError) as raised:
        verify_drift_witness(
            LayerReceipt.from_members(()),
            span_layer_ready=False,
        )
    assert raised.value.code == "witness_span_unavailable"


@pytest.mark.parametrize(
    "witness",
    [
        (True, "0" * 64),
        (-1, "0" * 64),
        (1.5, "0" * 64),
        (1, "bad"),
        (1,),
    ],
)
def test_witness_tuple_is_fully_validated(witness: tuple[object, ...]) -> None:
    with pytest.raises(RedactionDriftError) as raised:
        verify_drift_witness(witness, span_layer_ready=False)
    assert raised.value.code == "invalid_receipt"


@pytest.mark.parametrize("count", [True, -1, 1.5, "1"])
def test_span_member_count_is_not_truncated(count: object) -> None:
    receipt = LayerReceipt.from_members([1])
    with pytest.raises(RedactionDriftError) as raised:
        verify_drift_witness(
            receipt,
            span_layer_ready=True,
            span_member_count=count,
        )
    assert raised.value.code == "invalid_receipt"


def test_witness_checks_count_and_digest_for_materialized_members() -> None:
    receipt = LayerReceipt(
        member_count=2,
        member_digest=LayerReceipt.from_members([1]).member_digest,
    )
    with pytest.raises(RedactionDriftError) as raised:
        verify_drift_witness(receipt, span_layer_ready=True, span_member_ids=[1])
    assert raised.value.code == "witness_mismatch"


def test_count_only_verification_refuses_even_when_the_count_matches() -> None:
    receipt = LayerReceipt.from_members([1])
    with pytest.raises(RedactionDriftError) as raised:
        verify_drift_witness(receipt, span_layer_ready=True, span_member_count=1)
    assert raised.value.code == "witness_unverifiable"
    assert refusal_details(raised.value)["remediation"] == (
        "Pass the complete span membership ids when verifying the witness."
    )


def test_emitted_refusal_codes_have_specific_remediation() -> None:
    codes = {
        "alias_required",
        "console_columns_missing",
        "console_command_unknown",
        "console_usage",
        "mapping_file_invalid",
        "console_config_invalid",
        "console_config_unwritable",
        "console_end_cues_missing",
        "console_policy_missing",
        "console_primary_unreadable",
        "console_project_missing",
        "console_source_columns_overlap",
        "console_start_cues_missing",
        "console_timeout_invalid",
        "console_timestamp_required",
        "database_paths_missing",
        "database_paths_overlap",
        "database_paths_unverifiable",
        "guard_mapping_mismatch",
        "guard_primary_mismatch",
        "guard_primary_transaction_active",
        "guard_primary_transaction_unknown",
        "guarded_read_transaction_active",
        "guarded_sql_multiple_statements",
        "guarded_sql_syntax_unsupported",
        "orphan_span_members",
        "primary_namespace_invalid",
        "primary_namespace_required",
        "primary_schema_missing",
        "primary_store_missing",
        "rebuild_generation_changed",
        "rebuild_in_progress",
        "rebuild_lock_unavailable",
        "rebuild_verification_failed",
        "reserved_alias",
        "source_snapshot_missing",
        "span_namespace_required",
        "span_store_missing",
        "sql_integer_noncanonical",
        "sql_snapshot_changed",
        "sql_snapshot_conflict",
        "sql_snapshot_execution_required",
        "sql_snapshot_missing",
        "sql_snapshot_unsupported",
        "staged_span_mismatch",
        "template_output_exists",
        "template_output_missing",
        "template_output_unwritable",
        "unchecked_sql_predicate",
        "writer_transaction_active",
    }
    fallback = refusal_details(RedactionDriftError("unknown", code="unknown"))["remediation"]

    for code in codes:
        details = refusal_details(RedactionDriftError("test", code=code))
        assert details["remediation"] != fallback


@pytest.mark.parametrize("members", ["12", b"12", bytearray(b"12"), {"1": 2}])
def test_member_receipt_refuses_scalar_and_mapping_collections(members: object) -> None:
    with pytest.raises(RedactionDriftError, match="collection of record ids"):
        LayerReceipt.from_members(members)  # type: ignore[arg-type]


@pytest.mark.parametrize("members", ["12", b"12", bytearray(b"12"), {"1": 2}])
def test_span_member_digest_refuses_scalar_and_mapping_collections(members: object) -> None:
    with pytest.raises(RedactionDriftError, match="collection of record ids"):
        span_member_digest(members)  # type: ignore[arg-type]


def test_layer_sync_refuses_a_scalar_live_flag_collection() -> None:
    with pytest.raises(RedactionDriftError, match="collection of record ids"):
        verify_layer_sync(
            "12",  # type: ignore[arg-type]
            span_layer_ready=True,
            span_sources=("span_members",),
            mirror_flagged_ids=frozenset({1, 2}),
        )


@pytest.mark.parametrize("members", [[(1,)], [(1, 2, 3)], [1], [{"version": 1, "id": 2}]])
def test_version_member_digest_refuses_malformed_pairs(members: object) -> None:
    with pytest.raises(RedactionDriftError, match="two-item pair"):
        span_version_member_digest(members)  # type: ignore[arg-type]


def test_layer_sync_sanitizes_iterator_failures() -> None:
    def broken_ids():
        yield 1
        raise RuntimeError("stored-record-content")

    with pytest.raises(RedactionDriftError) as raised:
        verify_layer_sync(
            broken_ids(),
            span_layer_ready=True,
            span_sources=("span_members",),
            mirror_flagged_ids=frozenset({1}),
        )

    assert "stored-record-content" not in str(raised.value)


@pytest.mark.parametrize("ready", ["false", 0, 1, None])
def test_layer_sync_requires_boolean_readiness(ready: object) -> None:
    with pytest.raises(RedactionDriftError):
        verify_layer_sync(
            [1],
            span_layer_ready=ready,  # type: ignore[arg-type]
            span_sources=("span_members",),
            mirror_flagged_ids=frozenset({1}),
        )


@pytest.mark.parametrize("ready", ["false", 0, 1, None])
def test_witness_requires_boolean_readiness(ready: object) -> None:
    receipt = LayerReceipt.from_members([1])
    with pytest.raises(RedactionDriftError):
        verify_drift_witness(
            receipt,
            span_layer_ready=ready,  # type: ignore[arg-type]
            span_member_ids=[1],
        )


@pytest.mark.parametrize("sources", ["span_members", ["span_members"], (7,), ("",)])
def test_layer_sync_rejects_malformed_span_sources(sources: object) -> None:
    with pytest.raises(RedactionDriftError):
        verify_layer_sync(
            [1],
            span_layer_ready=True,
            span_sources=sources,  # type: ignore[arg-type]
            mirror_flagged_ids=frozenset({1}),
        )


def test_witness_shape_failure_is_sanitized() -> None:
    class BrokenTuple(tuple):
        def __len__(self):
            raise RuntimeError("stored-record-content")

    with pytest.raises(RedactionDriftError) as raised:
        verify_drift_witness(
            BrokenTuple((0, "0" * 64)),
            span_layer_ready=True,
            span_member_ids=(),
        )

    assert raised.value.code == "invalid_receipt"
    assert "stored-record-content" not in str(raised.value)
    assert raised.value.__cause__ is None


def test_layer_receipt_rejects_integer_subclasses() -> None:
    class Count(int):
        pass

    with pytest.raises(RedactionDriftError) as raised:
        LayerReceipt(Count(0), "0" * 64)

    assert raised.value.code == "invalid_receipt"
