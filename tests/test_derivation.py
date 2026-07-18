"""Tests for the populate-the-template derivation scaffolding.

Covers the two templates (KeywordDetector, CueSessionDeriver), the
DerivedLayers value object, and the SQLite writers -- including the
round-trip that matters: derive -> write both layers -> guard serves;
change flags without re-deriving -> guard refuses.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path

import pytest

from jaenys import RedactionDriftError
from jaenys.derivation import (
    END_CUE,
    END_OF_DATA,
    TIMEOUT,
    CueSessionDeriver,
    DerivationSourceSnapshot,
    DerivedLayers,
    KeywordDetector,
    Session,
    derive_layers,
)
from jaenys.sql import filter_visible_ids
from jaenys.sql import sqlite as sq


def _rows(*items: tuple[int, str, str | None]) -> list[dict]:
    return [{"record_id": rid, "at": at, "text": text} for rid, at, text in items]


TRANSCRIPT = _rows(
    (1, "2026-01-01 09:00", "hello there"),
    (2, "2026-01-01 09:01", "my PIN is 4471"),
    (3, "2026-01-01 09:02", "let's verify your identity"),
    (4, "2026-01-01 09:03", "sure"),
    (5, "2026-01-01 09:04", "what street did you grow up on?"),
    (6, "2026-01-01 09:05", "elm street"),
    (7, "2026-01-01 09:06", "verification complete"),
    (8, "2026-01-01 09:07", "thanks!"),
    (9, "2026-01-01 11:00", "verify your identity once more"),
    (10, "2026-01-01 11:02", "ok ready"),
    (11, "2026-01-01 13:30", "hello? anyone?"),
)

DETECTOR = KeywordDetector(("pin", "password"))
DERIVER = CueSessionDeriver(
    start_cues=("verify your identity",),
    end_cues=("verification complete",),
    timeout_minutes=30,
)


class TestKeywordDetector:
    def test_flags_keyword_case_insensitively(self):
        assert DETECTOR.matches("My PIN is 4471")
        assert DETECTOR.matches("PASSWORD: hunter2")
        assert not DETECTOR.matches("nothing to see")

    def test_case_sensitive_mode(self):
        detector = KeywordDetector(("PIN",), case_sensitive=True)
        assert detector.matches("my PIN")
        assert not detector.matches("my pin")

    @pytest.mark.parametrize("value", ["false", 0, 1, None])
    def test_case_sensitive_requires_a_boolean(self, value: object):
        with pytest.raises(RedactionDriftError, match="must be a boolean"):
            KeywordDetector(("PIN",), case_sensitive=value)  # type: ignore[arg-type]

    def test_none_text_never_matches(self):
        assert not DETECTOR.matches(None)

    def test_extra_callable_is_additive(self):
        detector = KeywordDetector(("pin",), extra=lambda text: "4111" in text)
        assert detector.matches("my pin")
        assert detector.matches("card 4111 1111")
        assert not detector.matches("hello")

    def test_extra_alone_is_enough(self):
        detector = KeywordDetector(extra=lambda text: text.isdigit())
        assert detector.matches("12345")

    def test_detector_hook_failure_is_sanitized(self):
        def broken_hook(text: str) -> bool:
            raise RuntimeError(f"failed on {text}")

        detector = KeywordDetector(extra=broken_hook)
        with pytest.raises(RedactionDriftError) as caught:
            detector.matches("private row content")
        assert caught.value.code == "derivation_hook_failed"
        assert "private row content" not in str(caught.value)

    def test_unpopulated_detector_is_refused(self):
        with pytest.raises(RedactionDriftError):
            KeywordDetector()

    def test_bare_string_keywords_are_refused(self):
        with pytest.raises(RedactionDriftError):
            KeywordDetector("pin")

    def test_non_sequence_keywords_are_refused(self):
        with pytest.raises(RedactionDriftError, match="sequence"):
            KeywordDetector(None)  # type: ignore[arg-type]

    def test_empty_keyword_is_refused(self):
        with pytest.raises(RedactionDriftError):
            KeywordDetector(("pin", "  "))

    def test_non_callable_extra_is_refused(self):
        with pytest.raises(RedactionDriftError):
            KeywordDetector(("pin",), extra="not callable")

    def test_flagged_ids_over_rows(self):
        assert DETECTOR.flagged_ids(TRANSCRIPT) == frozenset({2})

    def test_flagged_ids_with_custom_keys(self):
        rows = [{"id": 7, "body": "the password is swordfish"}]
        detector = KeywordDetector(("password",))
        assert detector.flagged_ids(rows, id_key="id", text_key="body") == frozenset({7})

    def test_flagged_ids_validates_non_matching_record_ids(self):
        detector = KeywordDetector(("password",))
        rows = [{"record_id": "not-an-id", "text": "ordinary text"}]

        with pytest.raises(RedactionDriftError, match="record id is not an integer"):
            detector.flagged_ids(rows)

    def test_matches_rejects_non_text_values(self):
        with pytest.raises(RedactionDriftError, match="text must be a string"):
            DETECTOR.matches(7)  # type: ignore[arg-type]

    def test_missing_text_key_is_refused(self):
        with pytest.raises(RedactionDriftError):
            DETECTOR.flagged_ids([{"record_id": 1}])

    def test_non_string_text_is_refused(self):
        with pytest.raises(RedactionDriftError):
            DETECTOR.flagged_ids([{"record_id": 1, "text": 42}])

    def test_junk_record_id_is_refused(self):
        with pytest.raises(RedactionDriftError):
            DETECTOR.flagged_ids([{"record_id": "junk", "text": "my pin"}])


class TestCueSessionDeriver:
    @pytest.mark.parametrize("value", ["false", 0, 1, None])
    def test_case_sensitive_requires_a_boolean(self, value: object):
        with pytest.raises(RedactionDriftError, match="must be a boolean"):
            CueSessionDeriver(
                start_cues=("begin",),
                end_cues=("end",),
                case_sensitive=value,  # type: ignore[arg-type]
            )

    def test_end_cue_session_is_contiguous(self):
        sessions = DERIVER.derive(TRANSCRIPT, at_key="at")
        assert sessions[0].member_ids == (3, 4, 5, 6, 7)
        assert sessions[0].end_reason == END_CUE

    def test_timeout_closes_before_the_gap(self):
        sessions = DERIVER.derive(TRANSCRIPT, at_key="at")
        assert sessions[1].member_ids == (9, 10)
        assert sessions[1].end_reason == TIMEOUT
        # the late row (11) is not a member of any session
        assert 11 not in {m for s in sessions for m in s.member_ids}

    def test_late_row_can_open_a_new_session(self):
        rows = _rows(
            (1, "2026-01-01 09:00", "verify your identity"),
            (2, "2026-01-01 09:01", "ok"),
            (3, "2026-01-01 12:00", "verify your identity again"),
            (4, "2026-01-01 12:01", "verification complete"),
        )
        sessions = DERIVER.derive(rows, at_key="at")
        assert [s.member_ids for s in sessions] == [(1, 2), (3, 4)]
        assert [s.end_reason for s in sessions] == [TIMEOUT, END_CUE]

    def test_open_session_closes_at_end_of_data(self):
        rows = _rows((1, "2026-01-01 09:00", "verify your identity"), (2, "2026-01-01 09:01", "ok"))
        sessions = DERIVER.derive(rows, at_key="at")
        assert sessions[0].end_reason == END_OF_DATA

    def test_start_row_never_also_closes(self):
        deriver = CueSessionDeriver(start_cues=("verify",), end_cues=("verify",))
        rows = [{"record_id": 1, "text": "verify"}, {"record_id": 2, "text": "verify"}]
        sessions = deriver.derive(rows)
        # row 1 opens; row 2 (also matching the end cue) closes.
        assert sessions == (Session((1, 2), END_CUE),)

    def test_no_timeout_means_timestamps_unread(self):
        deriver = CueSessionDeriver(start_cues=("verify",), end_cues=("complete",))
        rows = [{"record_id": 1, "text": "verify"}, {"record_id": 2, "text": "complete"}]
        assert deriver.derive(rows)[0].member_ids == (1, 2)

    def test_datetime_objects_accepted(self):
        rows = [
            {"record_id": 1, "at": datetime(2026, 1, 1, 9, 0), "text": "verify your identity"},
            {"record_id": 2, "at": datetime(2026, 1, 1, 9, 1), "text": "verification complete"},
        ]
        assert DERIVER.derive(rows, at_key="at")[0].end_reason == END_CUE

    def test_datetime_subclass_refuses_cleanly(self):
        class BrokenDateTime(datetime):
            def utcoffset(self) -> timedelta | None:
                raise RuntimeError("broken timezone")

        rows = [
            {
                "record_id": 1,
                "at": BrokenDateTime(2026, 1, 1, 9, 0),
                "text": "verify your identity",
            }
        ]
        with pytest.raises(RedactionDriftError) as caught:
            DERIVER.derive(rows, at_key="at")
        assert "broken timezone" not in str(caught.value)
        assert caught.value.__cause__ is None

    def test_datetime_subclass_cannot_return_a_hostile_normalized_value(self):
        class BoolBomb:
            def __bool__(self):
                raise RuntimeError("stored-sensitive-timestamp")

        class HostileMoment:
            def __lt__(self, other):
                return BoolBomb()

        class HostileDateTime(datetime):
            def utcoffset(self) -> timedelta | None:
                return timedelta(0)

            def astimezone(self, tz=None):
                return HostileMoment()

        rows = [
            {
                "record_id": 1,
                "at": HostileDateTime(2026, 1, 1, 9, 0),
                "text": "verify your identity",
            }
        ]
        with pytest.raises(RedactionDriftError) as caught:
            DERIVER.derive(rows, at_key="at")
        assert "stored-sensitive-timestamp" not in str(caught.value)
        assert caught.value.__cause__ is None

    def test_datetime_subclass_cannot_fabricate_a_timeout(self):
        class ShiftedDateTime(datetime):
            def utcoffset(self) -> timedelta | None:
                return timedelta(0)

            def astimezone(self, tz=None):
                return datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)

        deriver = CueSessionDeriver(
            start_cues=("verify",),
            timeout_minutes=30,
        )
        rows = [
            {
                "record_id": 1,
                "at": datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc),
                "text": "verify your identity",
            },
            {
                "record_id": 2,
                "at": ShiftedDateTime(2026, 1, 1, 9, 1, tzinfo=timezone.utc),
                "text": "still verifying",
            },
        ]
        with pytest.raises(RedactionDriftError):
            deriver.derive(rows, at_key="at")

    def test_spring_dst_gap_uses_elapsed_time(self):
        class TransitionZone(tzinfo):
            def utcoffset(self, moment: datetime | None) -> timedelta:
                return timedelta(hours=-5 if moment is None or moment.fold == 0 else -4)

            def dst(self, _moment: datetime | None) -> timedelta:
                return timedelta(0)

        zone = TransitionZone()
        rows = [
            {
                "record_id": 1,
                "at": datetime(2024, 3, 10, 1, 50, tzinfo=zone, fold=0),
                "text": "verify your identity",
            },
            {
                "record_id": 2,
                "at": datetime(2024, 3, 10, 3, 10, tzinfo=zone, fold=1),
                "text": "verification complete",
            },
        ]
        sessions = DERIVER.derive(rows, at_key="at")
        assert sessions == (Session((1, 2), END_CUE),)

    def test_fall_dst_fold_uses_elapsed_order(self):
        class TransitionZone(tzinfo):
            def utcoffset(self, moment: datetime | None) -> timedelta:
                return timedelta(hours=-4 if moment is None or moment.fold == 0 else -5)

            def dst(self, _moment: datetime | None) -> timedelta:
                return timedelta(0)

        zone = TransitionZone()
        rows = [
            {
                "record_id": 1,
                "at": datetime(2024, 11, 3, 1, 50, tzinfo=zone, fold=0),
                "text": "verify your identity",
            },
            {
                "record_id": 2,
                "at": datetime(2024, 11, 3, 1, 10, tzinfo=zone, fold=1),
                "text": "verification complete",
            },
        ]
        sessions = DERIVER.derive(rows, at_key="at")
        assert sessions == (Session((1, 2), END_CUE),)

    def test_timeout_without_at_key_is_refused(self):
        with pytest.raises(RedactionDriftError):
            DERIVER.derive(TRANSCRIPT)

    def test_unparseable_timestamp_is_refused(self):
        rows = [{"record_id": 1, "at": "not a time", "text": "verify your identity"}]
        with pytest.raises(RedactionDriftError):
            DERIVER.derive(rows, at_key="at")

    def test_string_subclass_timestamp_refuses_without_running_overrides(self):
        class HostileTimestamp(str):
            def endswith(self, *args, **kwargs):
                raise RuntimeError("stored-sensitive-timestamp")

        rows = [
            {
                "record_id": 1,
                "at": HostileTimestamp("2026-01-01T09:00:00Z"),
                "text": "verify your identity",
            }
        ]
        with pytest.raises(RedactionDriftError) as caught:
            DERIVER.derive(rows, at_key="at")
        assert "stored-sensitive-timestamp" not in str(caught.value)
        assert caught.value.__cause__ is None

    def test_decreasing_timestamps_are_refused(self):
        rows = _rows(
            (1, "2026-01-01 09:05", "verify your identity"),
            (2, "2026-01-01 09:00", "ok"),
        )
        with pytest.raises(RedactionDriftError):
            DERIVER.derive(rows, at_key="at")

    def test_unpopulated_deriver_is_refused(self):
        with pytest.raises(RedactionDriftError):
            CueSessionDeriver(end_cues=("done",))

    def test_deriver_without_any_end_mechanism_is_refused(self):
        """Start cues alone would hide everything after the first match."""

        with pytest.raises(RedactionDriftError, match="close a session"):
            CueSessionDeriver(start_cues=("verify",))
        with pytest.raises(RedactionDriftError, match="close a session"):
            CueSessionDeriver(is_start=lambda text: True)

    def test_is_start_callable_opens_a_session(self):
        deriver = CueSessionDeriver(is_start=lambda text: text.startswith(">>"), end_cues=("done",))
        sessions = deriver.derive([{"record_id": 1, "text": ">> begin"}])
        assert sessions == (Session((1,), END_OF_DATA),)

    def test_session_hook_failure_is_sanitized(self):
        def broken_hook(text: str) -> bool:
            raise ValueError(f"bad cue in {text}")

        deriver = CueSessionDeriver(is_start=broken_hook, end_cues=("done",))
        with pytest.raises(RedactionDriftError) as caught:
            deriver.derive([{"record_id": 1, "text": "private row content"}])
        assert caught.value.code == "derivation_hook_failed"
        assert "private row content" not in str(caught.value)

    def test_mixed_aware_and_naive_timestamps_refuse_cleanly(self):
        """Aware-vs-naive must refuse via RedactionDriftError, not a raw TypeError."""

        rows = _rows(
            (1, "2026-01-01 09:00", "verify your identity"),
            (2, "2026-01-01 09:05:00+05:00", "ok"),
        )
        with pytest.raises(RedactionDriftError, match="timezone"):
            DERIVER.derive(rows, at_key="at")

    def test_zulu_suffix_timestamps_accepted(self):
        """A trailing Z parses on every supported interpreter (3.10 included)."""

        rows = _rows(
            (1, "2026-01-01T09:00:00Z", "verify your identity"),
            (2, "2026-01-01T09:01:00Z", "verification complete"),
        )
        sessions = DERIVER.derive(rows, at_key="at")
        assert sessions[0].member_ids == (1, 2)
        assert sessions[0].end_reason == END_CUE

    def test_integer_epoch_timestamps_accepted(self):
        """A unix-epoch integer column is a common SQLite shape."""

        base = 1750000000
        rows = [
            {"record_id": 1, "at": base, "text": "verify your identity"},
            {"record_id": 2, "at": base + 60, "text": "still going"},
            {"record_id": 3, "at": base + 120, "text": "ok"},
            {"record_id": 4, "at": base + 3600, "text": "hello again"},
        ]
        sessions = DERIVER.derive(rows, at_key="at")
        assert sessions[0].member_ids == (1, 2, 3)
        assert sessions[0].end_reason == TIMEOUT
        assert 4 not in {member for session in sessions for member in session.member_ids}

    def test_float_epoch_timestamps_accepted(self):
        base = 1750000000.0
        rows = [
            {"record_id": 1, "at": base, "text": "verify your identity"},
            {"record_id": 2, "at": base + 60.0, "text": "still going"},
            {"record_id": 3, "at": base + 120.0, "text": "ok"},
            {"record_id": 4, "at": base + 3600.0, "text": "hello again"},
        ]
        sessions = DERIVER.derive(rows, at_key="at")
        assert sessions[0].member_ids == (1, 2, 3)
        assert sessions[0].end_reason == TIMEOUT

    def test_bool_timestamp_is_refused(self):
        """bool is an int subclass; a True timestamp is corruption, not second 1."""

        rows = [{"record_id": 1, "at": True, "text": "verify your identity"}]
        with pytest.raises(RedactionDriftError):
            DERIVER.derive(rows, at_key="at")

    def test_nan_timestamp_is_refused(self):
        rows = [{"record_id": 1, "at": float("nan"), "text": "verify your identity"}]
        with pytest.raises(RedactionDriftError):
            DERIVER.derive(rows, at_key="at")

    def test_out_of_range_epoch_timestamp_is_refused(self):
        """fromtimestamp overflow/OS errors must surface as RedactionDriftError."""

        rows = [{"record_id": 1, "at": 1e18, "text": "verify your identity"}]
        with pytest.raises(RedactionDriftError):
            DERIVER.derive(rows, at_key="at")

    def test_mixing_epoch_and_naive_iso_timestamps_refuses(self):
        """Epoch rows become aware UTC datetimes, so mixing with naive ISO rows
        hits the same aware/naive refusal as two ISO strings would."""

        rows = [
            {"record_id": 1, "at": "2026-01-01 09:00", "text": "verify your identity"},
            {"record_id": 2, "at": 1750000060, "text": "ok"},
        ]
        with pytest.raises(RedactionDriftError, match="timezone"):
            DERIVER.derive(rows, at_key="at")

    def test_bad_timeout_is_refused(self):
        for bad in (0, -5, "30", True):
            with pytest.raises(RedactionDriftError):
                CueSessionDeriver(start_cues=("verify",), timeout_minutes=bad)

    def test_timeout_numeric_subclass_refuses_without_running_overrides(self):
        class HostileTimeout(int):
            def __le__(self, other):
                raise RuntimeError("stored-sensitive-timeout")

        with pytest.raises(RedactionDriftError) as caught:
            CueSessionDeriver(
                start_cues=("verify",),
                timeout_minutes=HostileTimeout(30),
            )
        assert "stored-sensitive-timeout" not in str(caught.value)
        assert caught.value.__cause__ is None

    def test_non_finite_timeout_is_refused(self):
        """nan/inf pass the <= 0 check yet never fire, hiding to end of data."""

        for bad in (float("nan"), float("inf")):
            with pytest.raises(RedactionDriftError, match="finite"):
                CueSessionDeriver(start_cues=("verify",), timeout_minutes=bad)

    def test_large_integer_timeout_does_not_overflow_validation(self):
        deriver = CueSessionDeriver(
            start_cues=("verify",),
            end_cues=("complete",),
            timeout_minutes=10**1000,
        )
        rows = [
            {"record_id": 1, "at": "2026-01-01T09:00:00", "text": "verify"},
            {"record_id": 2, "at": "2026-01-01T09:01:00", "text": "complete"},
        ]

        assert deriver.derive(rows, at_key="at") == (Session((1, 2), END_CUE),)

    def test_repeated_id_inside_open_session_is_refused(self):
        deriver = CueSessionDeriver(start_cues=("verify",), end_cues=("done",))
        rows = [
            {"record_id": 1, "text": "verify"},
            {"record_id": 2, "text": "midway"},
            {"record_id": 2, "text": "done"},  # duplicate id in one session
        ]
        with pytest.raises(RedactionDriftError, match="repeat a member id"):
            deriver.derive(rows)


class TestDerivedLayers:
    def test_derive_layers_combines_both_templates(self):
        layers = derive_layers(TRANSCRIPT, detector=DETECTOR, deriver=DERIVER, at_key="at")
        assert layers.flagged_ids == frozenset({2})
        assert layers.span_member_ids == frozenset({3, 4, 5, 6, 7, 9, 10})

    def test_deriver_only_preserves_live_flags(self):
        rows = [
            {"record_id": 1, "text": "already flagged", "sensitive": 1},
            {"record_id": 2, "text": "verify", "sensitive": 0},
            {"record_id": 3, "text": "done", "sensitive": 0},
        ]
        deriver = CueSessionDeriver(start_cues=("verify",), end_cues=("done",))

        layers = derive_layers(rows, deriver=deriver, flag_key="sensitive")

        assert layers.flagged_ids == frozenset({1})
        assert layers.span_member_ids == frozenset({2, 3})

    def test_deriver_only_requires_the_live_flag_field(self):
        rows = [
            {"record_id": 1, "text": "verify"},
            {"record_id": 2, "text": "done"},
        ]
        deriver = CueSessionDeriver(start_cues=("verify",), end_cues=("done",))

        with pytest.raises(RedactionDriftError, match="has no flag"):
            derive_layers(rows, deriver=deriver, flag_key="sensitive")

    def test_deriver_only_refuses_without_a_flag_key(self):
        rows = [
            {"record_id": 1, "text": "verify"},
            {"record_id": 2, "text": "done"},
        ]
        deriver = CueSessionDeriver(start_cues=("verify",), end_cues=("done",))

        with pytest.raises(RedactionDriftError, match="needs flag_key"):
            derive_layers(rows, deriver=deriver, flag_key=None)

    def test_hand_rolled_layers_coerce_ids(self):
        layers = DerivedLayers(
            flagged_ids=frozenset({"3"}),
            sessions=(Session(("5", 6), "end_cue"),),
            source_record_ids=frozenset({"3", "5", 6}),
        )
        assert layers.flagged_ids == frozenset({3})
        assert layers.sessions[0].member_ids == (5, 6)

    def test_combined_derivation_accepts_document_mapping_keys(self):
        rows = [
            {
                "record-id": 1,
                "body.text": "my pin is present",
                "sort.key": 1,
            }
        ]
        layers = derive_layers(
            rows,
            detector=DETECTOR,
            id_key="record-id",
            text_key="body.text",
            flag_key=None,
            order_keys=("sort.key",),
        )
        assert layers.flagged_ids == frozenset({1})
        assert layers.source_snapshot is not None
        assert layers.source_snapshot.fields == ("record-id", "body.text", "sort.key")

    def test_bare_string_order_keys_are_refused(self):
        with pytest.raises(RedactionDriftError, match="sequence"):
            DerivationSourceSnapshot.from_rows(
                [{"record_id": 1, "text": "hello"}],
                flag_key=None,
                order_keys="record_id",
            )

    def test_members_outside_the_source_snapshot_are_refused(self):
        with pytest.raises(RedactionDriftError, match="source record snapshot"):
            DerivedLayers(
                flagged_ids=frozenset({2}),
                sessions=(Session((3,), "end_cue"),),
                source_record_ids=frozenset({1, 2}),
            )

    def test_source_snapshot_ids_are_coerced(self):
        layers = DerivedLayers(
            flagged_ids=frozenset({2}),
            sessions=(),
            source_record_ids=("1", 2),
        )
        assert layers.source_record_ids == frozenset({1, 2})

    def test_empty_session_is_refused(self):
        with pytest.raises(RedactionDriftError):
            Session((), "end_cue")

    def test_duplicate_member_id_is_refused(self):
        with pytest.raises(RedactionDriftError, match="repeat a member id"):
            Session((5, 6, 5), "end_cue")

    def test_session_reason_string_subclass_refuses_without_running_overrides(self):
        class HostileReason(str):
            def __len__(self):
                raise RuntimeError("stored-sensitive-reason")

        with pytest.raises(RedactionDriftError) as caught:
            Session((1,), HostileReason("end_cue"))
        assert "stored-sensitive-reason" not in str(caught.value)
        assert caught.value.__cause__ is None

    def test_snapshot_digest_string_subclass_refuses_without_running_overrides(self):
        class HostileDigest(str):
            def __len__(self):
                raise RuntimeError("stored-sensitive-digest")

        with pytest.raises(RedactionDriftError) as caught:
            DerivationSourceSnapshot(
                (),
                ("record_id", "text"),
                HostileDigest("0" * 64),
            )
        assert "stored-sensitive-digest" not in str(caught.value)
        assert caught.value.__cause__ is None

    @pytest.mark.parametrize("key_name", ["at_key", "flag_key"])
    def test_snapshot_key_string_subclass_refuses_without_running_overrides(self, key_name):
        class HostileKey(str):
            def __eq__(self, other):
                raise RuntimeError("stored-sensitive-key")

            __hash__ = str.__hash__

        with pytest.raises(RedactionDriftError) as caught:
            DerivationSourceSnapshot(
                (),
                ("record_id", "text", "extra"),
                "0" * 64,
                **{key_name: HostileKey("extra")},
            )
        assert "stored-sensitive-key" not in str(caught.value)
        assert caught.value.__cause__ is None

    def test_non_session_entries_are_refused(self):
        with pytest.raises(RedactionDriftError):
            DerivedLayers(
                flagged_ids=frozenset(),
                sessions=({"member_ids": (1,)},),
                source_record_ids=frozenset({1}),
            )

    def test_session_subclass_refuses_before_reading_overridden_attributes(self):
        class HostileSession(Session):
            armed = False

            def __getattribute__(self, name):
                if name == "member_ids" and type(self).armed:
                    raise RuntimeError("stored-sensitive-session")
                return super().__getattribute__(name)

        session = HostileSession((1,), "end_cue")
        HostileSession.armed = True
        with pytest.raises(RedactionDriftError) as caught:
            DerivedLayers((), (session,), (1,))
        assert "stored-sensitive-session" not in str(caught.value)
        assert caught.value.__cause__ is None

    def test_snapshot_subclass_refuses_before_reading_overridden_attributes(self):
        class HostileSnapshot(DerivationSourceSnapshot):
            armed = False

            def __getattribute__(self, name):
                if name == "record_ids" and type(self).armed:
                    raise RuntimeError("stored-sensitive-snapshot")
                return super().__getattribute__(name)

        snapshot = HostileSnapshot((1,), ("record_id", "text"), "0" * 64)
        HostileSnapshot.armed = True
        with pytest.raises(RedactionDriftError) as caught:
            DerivedLayers((), (), (1,), snapshot)
        assert "stored-sensitive-snapshot" not in str(caught.value)
        assert caught.value.__cause__ is None

    @pytest.mark.parametrize(
        "factory",
        [
            lambda: Session(None, "end_cue"),
            lambda: DerivationSourceSnapshot(None, ("record_id", "text"), "0" * 64),
            lambda: DerivationSourceSnapshot((), None, "0" * 64),
            lambda: DerivationSourceSnapshot(
                (),
                ("record_id", "text"),
                "0" * 64,
                order_keys=None,
            ),
            lambda: DerivedLayers(None, (), frozenset()),
            lambda: DerivedLayers(frozenset(), None, frozenset()),
            lambda: DerivedLayers(frozenset(), (), None),
        ],
    )
    def test_none_collections_refuse_cleanly(self, factory):
        with pytest.raises(RedactionDriftError):
            factory()


def _build_primary(path: Path, bodies: list[str]) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(
            "CREATE TABLE records ("
            "record_id INTEGER PRIMARY KEY,"
            "sent_at TEXT NOT NULL,"
            "body TEXT NOT NULL,"
            "sensitive INTEGER NOT NULL DEFAULT 0)"
        )
        conn.executemany(
            "INSERT INTO records (sent_at, body) VALUES (?, ?)",
            [(f"2026-01-01 09:{i:02d}", body) for i, body in enumerate(bodies)],
        )
        conn.commit()


def _flags_on_disk(path: Path) -> dict[int, int]:
    with closing(sqlite3.connect(path)) as conn:
        return dict(conn.execute("SELECT record_id, sensitive FROM records"))


class TestSqliteWriters:
    def test_write_flags_sets_and_clears(self, tmp_path: Path):
        primary = tmp_path / "primary.db"
        _build_primary(primary, ["a", "b", "c"])
        sq.write_flags(primary, {2})
        assert _flags_on_disk(primary) == {1: 0, 2: 1, 3: 0}
        # a later derivation drops the flag again: stale 1s must be cleared
        sq.write_flags(primary, {3})
        assert _flags_on_disk(primary) == {1: 0, 2: 0, 3: 1}

    def test_write_flags_accepts_open_connection(self, tmp_path: Path):
        primary = tmp_path / "primary.db"
        _build_primary(primary, ["a", "b"])
        with closing(sqlite3.connect(primary)) as conn:
            sq.write_flags(conn, {1})
        assert _flags_on_disk(primary) == {1: 1, 2: 0}

    def test_write_flags_refuses_unknown_ids_and_changes_nothing(self, tmp_path: Path):
        primary = tmp_path / "primary.db"
        _build_primary(primary, ["a", "b"])
        sq.write_flags(primary, {1})
        with pytest.raises(RedactionDriftError):
            sq.write_flags(primary, {1, 99})
        # the failed call rolled back: the earlier state is intact
        assert _flags_on_disk(primary) == {1: 1, 2: 0}

    def test_write_flags_refuses_junk_ids(self, tmp_path: Path):
        primary = tmp_path / "primary.db"
        _build_primary(primary, ["a"])
        with pytest.raises(RedactionDriftError):
            sq.write_flags(primary, {"junk"})

    def test_write_flags_refuses_non_unique_record_ids(self, tmp_path: Path):
        """Duplicated record_id rows update more rows than ids; refuse, not misreport."""

        primary = tmp_path / "primary.db"
        with closing(sqlite3.connect(primary)) as conn:
            conn.execute(
                "CREATE TABLE records ("
                "record_id INTEGER NOT NULL,"  # no PRIMARY KEY: duplicates allowed
                "sent_at TEXT NOT NULL,"
                "body TEXT NOT NULL,"
                "sensitive INTEGER NOT NULL DEFAULT 0)"
            )
            conn.executemany(
                "INSERT INTO records (record_id, sent_at, body) VALUES (?, ?, ?)",
                [(1, "2026-01-01 09:00", "a"), (1, "2026-01-01 09:01", "b")],
            )
            conn.commit()
        with pytest.raises(RedactionDriftError, match="not unique"):
            sq.write_flags(primary, {1})

    def test_full_round_trip_serves_and_refuses_on_drift(self, tmp_path: Path):
        primary = tmp_path / "primary.db"
        span = tmp_path / "span.db"
        _build_primary(
            primary,
            [
                "hello",
                "my pin is 4471",
                "let's verify your identity",
                "elm street",
                "verification complete",
                "bye",
            ],
        )
        with closing(sqlite3.connect(primary)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT record_id, sent_at, body, sensitive FROM records"
            ).fetchall()
        layers = derive_layers(
            rows,
            detector=DETECTOR,
            deriver=DERIVER,
            id_key="record_id",
            text_key="body",
            at_key="sent_at",
            flag_key="sensitive",
        )
        sq.write_flags(primary, layers)  # layers form: flags + drift witness
        sq.write_span_layer(span, layers)

        with closing(sq.open_readonly(primary)) as conn:
            with sq.attached_guard(conn, span) as guard:
                predicate = guard.predicate("r", include_blur=True)
                served = {
                    row[0]
                    for row in predicate.fetchall(
                        "SELECT r.record_id FROM {primary} r WHERE {predicate}"
                    )
                }
        assert served == {1, 2, 6}  # 3-5 hidden in-span; 2 is BLUR, kept

        # flag edit without re-derivation -> refusal
        sq.write_flags(primary, layers.flagged_ids | {6})
        with pytest.raises(RedactionDriftError):
            with closing(sq.open_readonly(primary)) as conn:
                with sq.attached_guard(conn, span):
                    pass

        with closing(sqlite3.connect(primary)) as conn:
            conn.row_factory = sqlite3.Row
            source_rows = conn.execute(
                "SELECT record_id, sent_at, body, sensitive FROM records"
            ).fetchall()
        restored_snapshot = DerivationSourceSnapshot.from_rows(
            source_rows,
            id_key="record_id",
            text_key="body",
            at_key="sent_at",
            flag_key="sensitive",
        )
        restored = DerivedLayers(
            flagged_ids=layers.flagged_ids | {6},
            sessions=layers.sessions,
            source_record_ids=layers.source_record_ids,
            source_snapshot=restored_snapshot,
        )
        sq.rebuild_layers(primary, span, restored)
        with closing(sq.open_readonly(primary)) as conn:
            with sq.attached_guard(conn, span) as guard:
                predicate = guard.predicate("r")  # strictly-VISIBLE surface
                served = {
                    row[0]
                    for row in predicate.fetchall(
                        "SELECT r.record_id FROM {primary} r WHERE {predicate}"
                    )
                }
        assert served == {1}  # 2 and 6 are BLUR and dropped without include_blur

    def test_deriver_only_rebuild_does_not_clear_a_standalone_flag(self, tmp_path: Path):
        primary = tmp_path / "primary.db"
        span = tmp_path / "span.db"
        _build_primary(primary, ["already flagged", "verify", "done"])
        with closing(sqlite3.connect(primary)) as conn:
            conn.execute("UPDATE records SET sensitive = 1 WHERE record_id = 1")
            conn.commit()
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT record_id, body, sensitive FROM records ORDER BY record_id"
            ).fetchall()
        deriver = CueSessionDeriver(start_cues=("verify",), end_cues=("done",))
        layers = derive_layers(
            rows,
            deriver=deriver,
            id_key="record_id",
            text_key="body",
            flag_key="sensitive",
        )

        sq.rebuild_layers(primary, span, layers)

        assert _flags_on_disk(primary) == {1: 1, 2: 0, 3: 0}
        with closing(sq.open_readonly(primary)) as conn:
            with sq.attached_guard(conn, span) as guard:
                predicate = guard.predicate("r")
                served = predicate.fetchall("SELECT r.record_id FROM {primary} r WHERE {predicate}")
        assert served == []

    def test_write_span_layer_creates_missing_store(self, tmp_path: Path):
        span = tmp_path / "fresh_span.db"
        layers = DerivedLayers(
            flagged_ids=frozenset({1}),
            sessions=(Session((2, 3), "end_cue"),),
            source_record_ids=frozenset({1, 2, 3}),
        )
        sq.write_span_layer(span, layers)
        with closing(sqlite3.connect(span)) as conn:
            members = set(conn.execute("SELECT span_id, record_id FROM span_members"))
            mirror = set(
                conn.execute("SELECT record_id, copy_reason, source_flag FROM sensitive_records")
            )
        assert members == {(1, 2), (1, 3)}
        assert mirror == {(1, "flagged", 1), (2, "span", 1), (3, "span", 1)}

    def test_write_span_layer_respects_custom_mapping(self, tmp_path: Path):
        from jaenys import SchemaMapping

        mapping = SchemaMapping(
            span_member_table="hidden_members",
            span_member_id_column="msg_id",
            mirror_table="mirror_rows",
            mirror_id_column="msg_id",
        )
        span = tmp_path / "span.db"
        layers = DerivedLayers(
            flagged_ids=frozenset(),
            sessions=(Session((4,), "timeout"),),
            source_record_ids=frozenset({4}),
        )
        sq.write_span_layer(span, layers, mapping=mapping)
        with closing(sqlite3.connect(span)) as conn:
            members = set(conn.execute("SELECT msg_id FROM hidden_members"))
        assert members == {(4,)}

    def test_write_span_layer_is_atomic_on_an_autocommit_connection(self, tmp_path: Path):
        from jaenys import SchemaMapping

        span = tmp_path / "span.db"
        with closing(sqlite3.connect(span)) as conn:
            conn.execute(
                "CREATE TABLE span_members ("
                "span_id INTEGER NOT NULL, record_id INTEGER NOT NULL, "
                "position INTEGER NOT NULL, PRIMARY KEY (span_id, record_id))"
            )
            conn.execute("INSERT INTO span_members VALUES (1, 41, 1)")
            conn.execute(
                "CREATE TABLE sensitive_records ("
                "record_id INTEGER NOT NULL, copy_reason TEXT NOT NULL, "
                "source_flag INTEGER NOT NULL)"
            )
            conn.execute("INSERT INTO sensitive_records VALUES (41, 'span', 1)")
            conn.execute("CREATE VIEW blocked_mirror AS SELECT record_id FROM span_members")
            conn.commit()
        layers = DerivedLayers(
            flagged_ids=frozenset(),
            sessions=(Session((42,), "end"),),
            source_record_ids=frozenset({42}),
        )
        conflicting_mapping = SchemaMapping(mirror_table="blocked_mirror")

        with closing(sqlite3.connect(span, isolation_level=None)) as conn:
            with pytest.raises(RedactionDriftError):
                sq.write_span_layer(conn, layers, mapping=conflicting_mapping)
            assert conn.in_transaction is False

        with closing(sqlite3.connect(span)) as conn:
            assert conn.execute("SELECT record_id FROM span_members").fetchall() == [(41,)]
            assert conn.execute(
                "SELECT record_id, copy_reason FROM sensitive_records"
            ).fetchall() == [(41, "span")]


SPAN_ONLY_BODIES = [
    "hello",
    "let's verify your identity",
    "elm street",
    "verification complete",
    "bye",
]


class TestDerivationWitness:
    """The primary-store drift witness: the witness that survives span-store loss.

    Scenario under test is the zero-flag hole: a dataset whose sensitivity
    is entirely span-based (cues matched, no keyword flags).  Without the
    witness, losing the span store silently un-hides every in-span row,
    because the flag-mirror freshness check is vacuous with zero flags.
    """

    def _write_layers(self, tmp_path: Path) -> tuple[Path, Path, DerivedLayers]:
        primary = tmp_path / "primary.db"
        span = tmp_path / "span.db"
        _build_primary(primary, SPAN_ONLY_BODIES)
        with closing(sqlite3.connect(primary)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT record_id, sent_at, body, sensitive FROM records"
            ).fetchall()
        layers = derive_layers(
            rows,
            detector=DETECTOR,
            deriver=DERIVER,
            id_key="record_id",
            text_key="body",
            at_key="sent_at",
            flag_key="sensitive",
        )
        assert layers.flagged_ids == frozenset()  # the zero-flag scenario
        assert layers.span_member_ids == frozenset({2, 3, 4})
        sq.write_flags(primary, layers)
        sq.write_span_layer(span, layers)
        return primary, span, layers

    def test_witness_recorded_in_primary(self, tmp_path: Path):
        primary, _span, _ = self._write_layers(tmp_path)
        with closing(sqlite3.connect(primary)) as conn:
            row = conn.execute("SELECT layer, member_count FROM span_store_meta").fetchone()
        assert row == ("span", 3)

    def test_intact_pair_serves_with_span_hidden(self, tmp_path: Path):
        primary, span, _ = self._write_layers(tmp_path)
        with closing(sq.open_readonly(primary)) as conn:
            with sq.attached_guard(conn, span) as guard:
                predicate = guard.predicate("r")
                served = {
                    row[0]
                    for row in predicate.fetchall(
                        "SELECT r.record_id FROM {primary} r WHERE {predicate}"
                    )
                }
        assert served == {1, 5}

    def test_lost_span_store_refuses_even_with_zero_flags(self, tmp_path: Path):
        primary, span, _ = self._write_layers(tmp_path)
        span.unlink()  # the loss scenario: nothing is flagged, store gone
        with closing(sq.open_readonly(primary)) as conn:
            with pytest.raises(RedactionDriftError, match="records a span derivation"):
                with sq.attached_guard(conn, span):
                    pass

    def test_zero_byte_span_store_refuses_with_witness(self, tmp_path: Path):
        primary, span, _ = self._write_layers(tmp_path)
        span.write_bytes(b"")
        with closing(sq.open_readonly(primary)) as conn:
            with pytest.raises(RedactionDriftError, match="records a span derivation"):
                with sq.attached_guard(conn, span):
                    pass

    def test_emptied_span_tables_refuse_with_witness(self, tmp_path: Path):
        """Valid span store, tables intact, rows gone: count mismatch refuses."""

        primary, span, _ = self._write_layers(tmp_path)
        with closing(sqlite3.connect(span)) as conn:
            with conn:
                conn.execute("DELETE FROM span_members")
                conn.execute("DELETE FROM sensitive_records WHERE copy_reason = 'span'")
        with closing(sq.open_readonly(primary)) as conn:
            with pytest.raises(RedactionDriftError, match="does not match the derivation"):
                with sq.attached_guard(conn, span):
                    pass

    def test_materialized_guard_checks_witness(self, tmp_path: Path):
        primary, span, _ = self._write_layers(tmp_path)
        span.unlink()
        guard = sq.load_guard(span)  # not-ready guard, empty member set
        with closing(sq.open_readonly(primary)) as conn:
            with pytest.raises(RedactionDriftError, match="unavailable"):
                filter_visible_ids(conn, [1, 2, 3], guard=guard)

    def test_bare_id_write_flags_records_no_witness(self, tmp_path: Path):
        primary = tmp_path / "primary.db"
        _build_primary(primary, ["a", "b"])
        sq.write_flags(primary, {1})
        with closing(sqlite3.connect(primary)) as conn:
            row = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'span_store_meta'"
            ).fetchone()
        assert row is None

    def test_bare_id_write_flags_clears_stale_witness(self, tmp_path: Path):
        # A DerivedLayers write records a witness; a later bare-id write carries
        # no span membership, so it clears the span witness row rather than
        # leave one a rewritten span layer would then be judged stale against.
        primary, _span, _ = self._write_layers(tmp_path)
        sq.write_flags(primary, {1})
        with closing(sqlite3.connect(primary)) as conn:
            row = conn.execute(
                "SELECT member_count FROM span_store_meta WHERE layer = 'span'"
            ).fetchone()
        assert row is None

    def test_meta_table_none_refuses_serving(self, tmp_path: Path):
        from jaenys import SchemaMapping

        mapping = SchemaMapping(meta_table=None)
        primary = tmp_path / "primary.db"
        span = tmp_path / "span.db"
        _build_primary(primary, SPAN_ONLY_BODIES)
        with closing(sqlite3.connect(primary)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT record_id, sent_at, body, sensitive FROM records"
            ).fetchall()
        layers = derive_layers(
            rows,
            detector=DETECTOR,
            deriver=DERIVER,
            id_key="record_id",
            text_key="body",
            at_key="sent_at",
            flag_key="sensitive",
        )
        sq.write_flags(primary, layers, mapping=mapping)
        sq.write_span_layer(span, layers, mapping=mapping)
        with closing(sq.open_readonly(primary)) as conn:
            with pytest.raises(RedactionDriftError) as caught:
                with sq.attached_guard(conn, span, mapping=mapping):
                    pass
        assert caught.value.code == "witness_unavailable"

    def test_corrupt_witness_refuses(self, tmp_path: Path):
        primary, span, _ = self._write_layers(tmp_path)
        with closing(sqlite3.connect(primary)) as conn:
            with conn:
                conn.execute("UPDATE span_store_meta SET member_count = 'junk'")
        with closing(sq.open_readonly(primary)) as conn:
            with pytest.raises(RedactionDriftError, match="span member count"):
                with sq.attached_guard(conn, span):
                    pass

    def test_status_and_cli_reflect_lost_store(self, tmp_path: Path):
        primary, span, _ = self._write_layers(tmp_path)
        span.unlink()
        report = sq.status(primary, span)
        assert report["layers_in_sync"] is False
        assert "span derivation" in report["refusal"]
        assert report["guard"]["drift_witness"] == {"member_count": 3}


def test_detector_snapshots_rows_before_a_hook_can_mutate_later_input():
    rows = [
        {"record_id": 1, "text": "call hook"},
        {"record_id": 2, "text": "secret"},
    ]

    def mutate_later_row(_text: str) -> bool:
        rows[1]["text"] = "safe"
        return False

    detector = KeywordDetector(["secret"], extra=mutate_later_row)

    assert detector.flagged_ids(rows) == frozenset({2})
    assert rows[1]["text"] == "safe"


def test_session_deriver_snapshots_rows_before_a_hook_mutates_later_input():
    rows = [
        {"record_id": 1, "text": "begin"},
        {"record_id": 2, "text": "end"},
    ]

    def start_and_mutate(_text: str) -> bool:
        rows[1]["text"] = "safe"
        return True

    deriver = CueSessionDeriver(
        end_cues=["end"],
        is_start=start_and_mutate,
    )

    assert deriver.derive(rows) == (Session((1, 2), END_CUE),)
    assert rows[1]["text"] == "safe"


def test_combined_derivation_uses_one_stable_row_snapshot_for_hooks():
    rows = [
        {"record_id": 1, "text": "call hook"},
        {"record_id": 2, "text": "secret"},
    ]

    def mutate_later_row(_text: str) -> bool:
        rows[1]["text"] = "safe"
        return False

    layers = derive_layers(
        rows,
        detector=KeywordDetector(["secret"], extra=mutate_later_row),
        flag_key=None,
    )

    assert layers.flagged_ids == frozenset({2})
    assert layers.source_snapshot is not None
    with pytest.raises(RedactionDriftError) as raised:
        layers.source_snapshot.verify_rows(rows)
    assert raised.value.code == "source_snapshot_changed"


def test_non_collection_order_keys_refuse_cleanly():
    with pytest.raises(RedactionDriftError):
        derive_layers(
            [{"record_id": 1, "text": "secret"}],
            detector=KeywordDetector(["secret"]),
            flag_key=None,
            order_keys=7,  # type: ignore[arg-type]
        )


def test_row_iterator_failure_refuses_without_leaking_its_message():
    def broken_rows():
        yield {"record_id": 1, "text": "safe"}
        raise RuntimeError("stored-record-content")

    with pytest.raises(RedactionDriftError) as raised:
        derive_layers(
            broken_rows(),
            detector=KeywordDetector(["secret"]),
            flag_key=None,
        )

    assert "stored-record-content" not in str(raised.value)


def test_lone_surrogate_text_has_a_stable_source_snapshot():
    rows = [{"record_id": 1, "text": "bad\udcff"}]

    layers = derive_layers(
        rows,
        detector=KeywordDetector(["bad"]),
        flag_key=None,
    )

    assert layers.flagged_ids == frozenset({1})
    assert layers.source_snapshot is not None
    layers.source_snapshot.verify_rows(rows)


def test_broken_vocabulary_sequence_refuses_without_leaking_its_error():
    class BrokenTerms(list[str]):
        def __iter__(self):
            raise RuntimeError("private-term-content")

    with pytest.raises(RedactionDriftError) as raised:
        KeywordDetector(BrokenTerms(["secret"]))

    assert "private-term-content" not in str(raised.value)
    assert raised.value.__cause__ is None


def test_string_subclass_vocabulary_is_refused_without_running_overrides():
    class HostileText(str):
        def strip(self, *args, **kwargs):
            raise RuntimeError("private-term-content")

        def casefold(self):
            raise RuntimeError("private-term-content")

    with pytest.raises(RedactionDriftError) as raised:
        KeywordDetector([HostileText("secret")])

    assert "private-term-content" not in str(raised.value)
    assert raised.value.__cause__ is None


def test_detector_refuses_duplicate_record_ids_even_when_neither_matches():
    detector = KeywordDetector(["secret"])
    rows = [
        {"record_id": "1", "text": "safe"},
        {"record_id": "01", "text": "also safe"},
    ]

    with pytest.raises(RedactionDriftError, match="repeat a record id"):
        detector.flagged_ids(rows)


def test_session_deriver_refuses_an_id_reused_across_sessions():
    deriver = CueSessionDeriver(start_cues=["begin"], end_cues=["end"])
    rows = [
        {"record_id": 1, "text": "begin"},
        {"record_id": 2, "text": "end"},
        {"record_id": 1, "text": "begin again"},
        {"record_id": 3, "text": "end"},
    ]

    with pytest.raises(RedactionDriftError, match="repeat a member id"):
        deriver.derive(rows)


def test_derived_layers_refuses_duplicate_flags_after_id_conversion():
    with pytest.raises(RedactionDriftError, match="duplicate record ids"):
        DerivedLayers(
            flagged_ids=(1, "01"),
            sessions=(),
            source_record_ids=(1,),
        )


def test_derived_layers_refuses_members_shared_by_two_sessions():
    with pytest.raises(RedactionDriftError, match="must not share"):
        DerivedLayers(
            flagged_ids=frozenset(),
            sessions=(Session((1, 2), END_CUE), Session((2, 3), END_CUE)),
            source_record_ids=(1, 2, 3),
        )
