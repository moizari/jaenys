# Jaenys

[![CI](https://github.com/moizari/jaenys/actions/workflows/ci.yml/badge.svg)](https://github.com/moizari/jaenys/actions/workflows/ci.yml)
[![PyPI](https://raw.githubusercontent.com/moizari/jaenys/main/docs/badges/pypi.svg)](https://pypi.org/project/jaenys/)

**Redaction drift** is how redaction systems leak. Jaenys is a
span-aware, fail-closed visibility engine: when it cannot prove its two
sensitivity layers are in sync, it refuses to serve. It never silently
serves stale isolation.

Zero runtime dependencies. Bring your own database driver. Python 3.10+.
Apache-2.0.

Install the latest published release:

```
pip install jaenys
```

When a source checkout is newer than the published package, install that
checkout with `pip install .` so its code and documentation stay on the same
version.

---

## What is redaction drift?

Most data-protection tooling runs as a pipeline: detect sensitive content,
write the result somewhere, filter at serve time against that result. The
detection output and the serving filter are two separate pieces of state,
and nothing in the pipeline notices when they drift apart. That gap has a
name: **redaction drift**.

- A record gets re-flagged after review, but the derived exclusion index was
  built before the edit. The serving layer keeps using the stale index.
- A batch import adds flagged records; the job that rebuilds the exclusion
  layer fails halfway. Every query after that silently under-filters.
- The exclusion store is missing, unreadable, or a zero-byte placeholder.
  The filter finds nothing to exclude, so it excludes nothing.

In each case the system keeps answering queries, and every answer is a leak.
Detection missed nothing. The filter trusted state that no longer matched
reality and kept serving anyway: silent under-filtering, with no error to
page anyone.

On guarded serve paths, Jaenys closes that failure mode when the caller uses
a supported snapshot or adapter contract and republishes after every relevant
source or policy change. If the layers cannot be proven equal, the engine
raises instead of serving.

## The model: two layers, three states

Sensitivity is tracked at two independently maintained layers:

1. **The live flag layer** (primary store): a per-record flag
   (`sensitive = 1`) that answers "is *this record's own content*
   sensitive?" It changes immediately when a record is flagged or cleared.
   The flag domain is exactly **`{0, 1}`**: any other value (`2`, `-1`,
   junk text) is treated as corruption and refused, never served as
   "not flagged". SQL drivers may return native boolean values for binary
   columns such as SQL Server `BIT`; `False` and `True` are accepted as the
   same two domain values. The flag must still equal `0` or `1` when SQL
   compares it, so a PostgreSQL `BOOLEAN` column refuses; store the flag as
   `SMALLINT` or `INTEGER` there.
2. **The derived span layer** (span store): contiguous **spans**, stretches
   of records that are sensitive *as a group* because of surrounding
   context, even when individual rows in the stretch look harmless. Spans
   are recomputed by the caller's derivation step, together with a
   **mirror**: a snapshot of the flag layer as it was at derivation time.

Every record then resolves to exactly one of three visibility states:

| State | Condition | On normal surfaces |
|---|---|---|
| `VISIBLE` | not flagged, not in any span | served normally |
| `BLUR` | flagged, but outside every span | excluded by default; eligible only for a caller-provided redacted view |
| `HIDDEN` | inside a derived span | not served at all; existence masked |

The asymmetry is deliberate, and it is what **span-aware** means. A
standalone flagged record is a known, bounded disclosure that a caller may
deliver only through a redacted view. A span is a
*contextual* disclosure: serving any row from it (even an unflagged one)
reveals what the stretch was about. So in-span rows are excluded entirely,
and the span always wins over the individual flag.

## The guarantee: fail closed on drift

Freshness is checked through the mirror. Before serving, the engine compares
the **live** flagged-ID set against the **mirrored** flagged-ID set and
refuses (`RedactionDriftError`) unless they are provably equal:

- Flag set live but absent from the mirror: **refuse.** A new flag can
  imply a new span no stale member table knows to hide.
- Mirror claims a flag the live layer no longer has: **refuse.** The span
  layer was derived from a world that no longer exists.
- The span layer or its flag mirror is missing or unreadable: **refuse, even
  when no records are currently flagged.**
- The primary store's **drift witness** records span members, but the
  span store is missing, emptied, or no longer matches it: **refuse -- even
  with zero flagged records**, the one drift case the mirror alone cannot
  catch. SQL writers store the witness in the primary database. Adapter
  writers store an independent receipt outside the span collection or
  keyspace and publish both sides under one generation.
- Span **membership** changed since a reusable guard was loaded, because a
  re-derivation pulled records into (or out of) spans without touching any
  flag: **refuse.** A path-loaded guard never silently adopts the new set, so
  reload it after every derivation rebuild. The two-connection helper builds
  a fresh operation-scoped guard on every call.
- Store unreachable mid-verification: **refuse** (adapters must raise, never
  guess).

A refusal is a controlled fail-closed interruption. The process and primary
store remain available, but the guarded surface stays unavailable until the
caller re-runs its span derivation. The error message says exactly that.

| | typical filter-at-serve DLP | this engine |
|---|---|---|
| Detection output vs serving filter | trusted to agree | proven to agree on every serve |
| Stale exclusion index | silently under-filters | refuses to serve |
| Missing/corrupt exclusion store | filter matches nothing, serves everything | refuses to serve |
| Contextually sensitive stretches | per-record decisions only | contiguous spans hide whole stretches, including neutral rows inside |
| Flagged-but-deliverable records | binary allow/deny | explicit `BLUR` state for redacted presentation |

## More reading

- [The Redaction Drift Test Suite](https://github.com/moizari/jaenys/blob/main/docs/CONFORMANCE.md) lists the checks a
  redaction pipeline should pass.
- [Comparisons](https://github.com/moizari/jaenys/blob/main/docs/COMPARISONS.md) explains where Jaenys fits against
  scrub-once ingest, re-sync pipelines, permission-aware search, and
  Postgres RLS.
- [Best-effort redaction is a leak with a delay](https://github.com/moizari/jaenys/blob/main/docs/BEST_EFFORT_REDACTION.md)
  walks through the failure mode and the guard design.
- [Integration recipes](https://github.com/moizari/jaenys/blob/main/docs/INTEGRATION_RECIPES.md) cover safe application
  chokepoints, snapshot reads, framework handlers, and adapter receipts.

## Quickstart (SQLite, stdlib only)

Point a `SchemaMapping` at your table/column names, then let the guard build
your WHERE clause:

```python
from contextlib import closing

from jaenys import SchemaMapping
from jaenys.sql import sqlite

mapping = SchemaMapping(
    record_table="tickets",         # your names; defaults shown in the docs
    record_id_column="ticket_id",
    flag_column="sensitive",
)

with closing(sqlite.open_readonly("primary.db")) as conn:
    with sqlite.guarded_read(conn, "span.db", mapping=mapping) as guard:
        predicate = guard.predicate("t", include_blur=False)
        rows = predicate.fetchall(
            "SELECT t.* FROM {primary} t WHERE {predicate}"
        )
```

`guarded_read` verifies freshness and runs the served query in the same
SQLite read transaction. If a flag was edited without re-deriving the span
layer, the `with` line raises and no query runs. If a relevant value changes
later on the same connection, `fetchall` rechecks the layers and refuses
before returning rows. `include_blur=False` (the default) additionally drops
`BLUR` rows for strictly-`VISIBLE` surfaces.
`fetchall` replaces `{primary}` with a guarded subquery over the qualified
relation used during verification and `{predicate}` with the bound filter.
The subquery applies the same visibility predicate before the surrounding
query runs, so an accidental outer `OR` cannot expose rows the guard removed.
Both slots are required in SQL code, so an unqualified table cannot be
substituted through the connection search path. A second direct reference to
the mapped primary table also refuses; every primary read in the guarded
statement must pass through `{primary}`. A common table expression at the
statement root or inside a parenthesized query block may reuse the mapped
table name after its body reads through `{primary}`. PostgreSQL
Unicode-escaped identifiers and MySQL-family executable comments refuse
because the direct-table check cannot resolve them safely.
The check also reads caller fragments joined to the predicate with `.and_()`,
and a guarded query must be one statement. It follows the dialect's rules for
literals and comments, reads the text again under each server setting that
changes them (such as backslash escapes in MySQL or PostgreSQL strings), and
refuses when any reading finds a direct reference. It checks text only, so it
cannot see a table named inside dynamic SQL such as `EXEC` or `query_to_xml`,
or one read through a view. Guarded query text must come from application
code, never from end users.

The quickstart excludes both HIDDEN and BLUR rows, so raw flagged content
never leaves the repository method. A surface that intentionally supports
BLUR can set `include_blur=True`, but it must replace or withhold the flagged
fields before returning the row to a caller.

For path-loaded SQL guards and adapters, serve through the loaded guard
itself. `guard.annotate_rows` rechecks freshness, drops in-span rows, and
marks each kept row with `"blurred": True` or `False`:

```python
served = guard.annotate_rows(rows_as_dicts,
                             id_key="ticket_id", flag_key="sensitive")
# in-span rows are dropped; kept rows carry "blurred": True/False
```

The top-level `classify`, `annotate_rows`, and `filter_visible_rows`
compatibility functions refuse raw member sets because those sets carry no
proof of freshness. Use the methods on a loaded guard.

A path-loaded SQL guard must first be bound with `assert_guard_current`. Keep
that primary connection open and outside any caller-managed transaction while
using the guard's row helpers. Each helper check opens and closes its own fresh
read snapshot. If the driver cannot report transaction state, use
`filter_visible_ids` with an explicit `sql_read_snapshot` instead. Adapter
guards are bound to their adapter when loaded and do not need this SQL step.
Connection-based materialized guards are not reusable. Serve them through
`materialized_filter_visible_ids`, which opens a fresh primary snapshot first,
opens the span snapshot second, filters once, checks both transactions again,
and closes them before returning. `sqlite.load_guard(path)` owns a short span
snapshot for each refresh and remains reusable.

Do not send a BLUR row's raw sensitive fields to an ordinary client. Replace
them with a redacted value or route them through a separate authorized flow.

And check any SQLite pair from the command line (counts only, never record
content):

```
jaenys --primary-db primary.db --span-db span.db
```

(`python -m jaenys` does the same.) It exits `0` only when both stores
are found and the layers verify in sync, so it can gate shell pipelines
(`... && deploy`). Add `--summary` for a short table to read at a terminal
in place of the JSON report; the exit status is the same.

Once a project is set up in the console or shell (below), `jaenys status
--project` checks it without repeating the paths or a mapping file, and
`--console-config PATH` does the same for a named settings file. Plain
`jaenys status` never reads a saved project on its own, so a deploy gate
checks exactly what its command line names.

Run `jaenys` with no arguments for the guided setup. With the shell extra
installed (`pip install 'jaenys[shell]'`, which adds Textual) it opens a
full-screen shell: a store header with a live sync badge (IN SYNC, DRIFT,
NO SPAN LAYER, or PRIMARY MISSING), a Status tab with the visible, blur, and hidden counts, a
Vocabulary tab for keywords, cues, and the timeout, a Preview tab with the
hits for each keyword and cue, sessions by end reason, and the matched record
ids, and a Log tab. Commands go in the bottom bar or the command palette
(ctrl+p): `/open`, `/mapping`, `/keywords`, `/cues`, `/timeout`, `/preview`,
`/derive` (asks before rewriting both layers), `/verify`, `/status`,
`/export` (writes the policy as a Python snippet with marked spots for
custom callables), `/save`, `/help`, and `/quit`. Store checks, previews,
and rebuilds run in the background, so the screen stays responsive on a
large store; other commands wait until the running one finishes. The shell
shows counts, record ids, and your policy terms, never record text.

Without the extra, the same command opens the dependency-free plain console
with the same settings and checks. Both store their configuration in one
file in the operating system's user config directory; pass
`--console-config PATH` to use a specific file. `jaenys console` and
`jaenys shell` pick one explicitly. A policy may use keywords, session cues,
or both. `/config` in the plain console reports policy counts without
printing the configured terms. Database paths are saved as absolute paths,
so the saved project works from any directory. Both front ends point out a
missing store, table, or column as soon as it is saved, and a mistyped
command names the closest real one.

`jaenys derive --dry-run` prints the same counts-and-ids preview as JSON.
Keyword and cue hits are listed as counts in configured order, so a shared
CI log never shows the policy terms; add `--show-terms` to name them.
`jaenys derive` publishes the staged rebuild without prompting, so CI
can run the derivation the shell configured. It exits `0` only when the
published layers verify in sync.

Four runnable walkthroughs live in [`examples/`](https://github.com/moizari/jaenys/tree/main/examples):
`demo_sql_guard.py` (SQL path) and `demo_store_adapter.py` (adapter path)
each serve the three states, then flip a flag without re-deriving and show
the engine refusing. `demo_span_derivation.py` populates the two
derivation templates below and produces both layers from a raw transcript.
`demo_app_integration.py` wires the guard into an application route (see
"Wiring it into an app").

## Producing the layers: populate the templates

The engine never decides what is sensitive -- but you don't have to build
the deciding machinery from scratch. `jaenys.derivation` ships two
templates you populate with your own vocabulary, and the SQLite module
carries the matching writers:

```python
from jaenys.derivation import KeywordDetector, CueSessionDeriver, derive_layers
from jaenys.sql import sqlite

detector = KeywordDetector(keywords=("pin", "password", "card number"))
deriver = CueSessionDeriver(
    start_cues=("verify your identity",),
    end_cues=("verification complete",),
    timeout_minutes=30,            # inactivity also closes an open session
)

layers = derive_layers(rows, detector=detector, deriver=deriver,
                       id_key="ticket_id", text_key="body", at_key="sent_at",
                       flag_key="sensitive",
                       order_keys=("sent_at", "ticket_id"))

sqlite.rebuild_layers("primary.db", "span.db", layers, mapping=mapping)
```

The input rows must include the live flag field named by `flag_key`. The
SQLite publisher verifies the ordered IDs, text, timestamps, and existing
flags again inside its write transaction. If any source value changed while
derivation was running, publication refuses and the caller must derive again.
`order_keys` must name the ascending database sort used to produce and serve
the rows. Include a stable tie-breaker such as the record ID. When omitted,
the timestamp and record ID are used if `at_key` is set, otherwise the record
ID alone is used.

`KeywordDetector` flags records whose own text matches your terms.
`CueSessionDeriver` opens a session on a start cue, closes it on an end
cue or the inactivity timeout, and every row in between becomes a span
member -- however harmless it looks alone; each session records why it
ended (`end_cue` / `timeout` / `end_of_data`). The templates match exactly
what you populate them with: plain substring matching, case-insensitive by
default, no NLP. Anything a vocabulary can't express plugs in as a
callable (`extra=` on the detector, `is_start=` / `is_end=` on the
deriver) -- that is where a real classifier like Presidio composes in.

If `detector` is omitted, `derive_layers` preserves the live flags read from
`flag_key` while deriving spans. This is the safe form for a flag layer
maintained by another detector. Passing a detector replaces the flag layer
with that detector's decisions. A deriver-only call therefore requires a
present, valid `flag_key`; use a hand-built `DerivedLayers` value only when
the caller already owns equivalent source checks.

`rebuild_layers` records a **drift witness** in the primary store
(`SchemaMapping.meta_table`, default `span_store_meta`): the span-member
count and a digest of the member ids. Every SQL guard refuses if the span
store goes missing, is emptied, or stops matching the recorded derivation,
even when nothing is flagged. A ready layer without its mirror or witness is
incomplete and refuses normal output.

Re-run the derivation and `rebuild_layers` after every flag, record-content,
record-order, or detection-policy change. The guard can detect stale flags
and stale published membership, but it cannot infer that an unpublished
source change would alter the caller's derivation. The staged SQLite helper may leave service
temporarily unavailable if a publish fails, but it never makes a mismatched
pair serve. On Windows, close other connections to the span store before
publishing: the file swap fails while another process holds the file open.
For non-SQLite stores, feed the same
`layers` to your own writer in the adapter's documented shape
(`InMemoryAdapter.rebuild_derived_layer(span_members=layers.span_member_ids)`
is the reference).

## Backend verification

The core applies the same prove-or-refuse rules to every backend. A backend
only provides the full guarantee when its reader supplies one coherent
generation containing live flags, span members, the flag mirror, and an
independently stored receipt. The library imports **no** drivers. You pass in
the PEP 249 connection or client object you already have.

| Database | How | Verification level | Notes |
|---|---|---|---|
| SQLite | `jaenys.sql` (+ `sqlite`) | reference: full matrix in CI | |
| In-memory | `adapters.InMemoryAdapter` | reference: full matrix in CI | |
| PostgreSQL | `sql` with `POSTGRESQL` | live integration job plus SQL tests | Explicit dialect selection |
| MongoDB | `adapters.MongoDBAdapter` | live integration job plus contract tests | Current primary reads required |
| Redis | `adapters.RedisAdapter` | live integration job plus contract tests | Current primary reads required |
| MySQL | `sql` with `MYSQL` | implementation and golden SQL only | Not tested against a live service in this release; every mapped table must use InnoDB |
| SQL Server | `sql` with `MSSQL` | implementation and golden SQL only | Not tested against a live service in this release; the helper uses SERIALIZABLE and restores the prior level |
| DynamoDB | `adapters.DynamoDBAdapter` | fake-client contract tests only | Real client compatibility is not verified in this release |
| Couchbase | `adapters.CouchbaseAdapter` | fake-client contract tests only | Real client compatibility is not verified in this release; current primary reads are required |
| Firestore | `adapters.FirestoreAdapter` | fake-client contract tests only | Real client compatibility is not verified in this release |
| Oracle, TiDB, Redshift, Vitess | built-in SQL rendering dialects | rendering only | Guarded snapshots refuse as unverified |

Guarded SQL connections must read authoritative data or replicas with
synchronous read-after-write guarantees for published generations. A stable
but lagging primary replica and span replica can agree on the same old
generation, which does not prove currentness. Asynchronous SQL replicas are
unsupported serve sources.

**Reference** backends run the complete fail-closed and three-state matrix on
every CI run with no external services. The live integration job installs the
real PostgreSQL, MongoDB, and Redis drivers and runs backend-specific clean,
drift, and rebuild checks against service containers. Other entries expose an
implementation for evaluation, but this release does not claim live driver or
service compatibility for them. A rendering-only dialect is useful for
predicate inspection and composition, but it is not a guarded serve path.

### Upgrading from 0.1.1

`normal_record_predicate()` remains importable for compatibility, but it no
longer builds a serve predicate from a raw collection of span ids. Such a
collection has no mirror, witness, or snapshot proof, so 0.1.2 refuses the
call. Use `guard_for_connection()` inside
`sql_read_snapshot()` for a database-side predicate, or
`sqlite.attached_guard()` for a primary and span SQLite file. For a
path-loaded materialized guard, use `filter_visible_ids()` with the guard and
an explicit verified snapshot. For two open SQL connections, use
`materialized_filter_visible_ids()`. `not_in_span_predicate()` and
`flag_predicate()` remain low-level fragments for composing an already
guarded query. They are not serve chokepoints on their own.

Direct connection-based `load_guard()` calls now require active primary and
span snapshot tokens, in that order. The returned guard is scoped to one
operation and refuses the reusable row, status, and filtering APIs. The
`materialized_filter_visible_ids()` helper owns that lifecycle and is the
normal migration path. The path-based `sqlite.load_guard()` helper manages
short span reads itself and keeps the same call shape as 0.1.1.

### Extension point 1: PEP 249 SQL rendering via `Dialect`

SQL rendering differences fit in one small frozen value object: identifier
quoting, paramstyle, introspection strategy, and IN-list chunk size. A guarded
serve path also needs snapshot semantics, transaction continuity checks, and
catalog behavior that the library can verify. Unknown drivers can render
through a standards-leaning ANSI fallback via their mandatory `paramstyle`
attribute, but rendering support alone does not establish a safe snapshot.
Driver auto-detection also cannot distinguish services that reuse a
PostgreSQL or MySQL driver. Pass an explicit dialect in those deployments.
Selecting `dialect_for("redshift")`, `dialect_for("vitess")`,
`dialect_for("tidb")`, or `ORACLE` identifies the renderer, but
`sql_read_snapshot` still refuses because their guarded snapshot contracts
have not been verified. Passing a custom `begin_sql` does not bypass that
refusal.

```python
from jaenys import SchemaMapping
from jaenys.sql import Dialect, guard_for_connection, sql_read_snapshot

my_engine = Dialect(
    name="my_engine",
    paramstyle="numeric",        # any of the five PEP 249 styles
    quote_open='"', quote_close='"',
    introspection="information_schema",
    max_in_params=500,
)
mapping = SchemaMapping(
    primary_namespace="app",
    span_namespace="span_layer",
)
with sql_read_snapshot(
    conn,
    dialect=my_engine,
    begin_sql="BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY",
    assume_no_transaction=True,  # only on a fresh connection with no state API
    assume_transaction_active=True,  # only when that statement is known to open the read transaction
) as snapshot:
    guard = guard_for_connection(
        conn, mapping=mapping, dialect=my_engine, snapshot=snapshot
    )
    predicate = guard.predicate("r")
    rows = predicate.fetchall(
        "SELECT r.* FROM {primary} r WHERE {predicate}"
    )
```

The snapshot helper verifies that a transaction started whenever the driver
can report transaction state. A driver without that capability needs both
explicit assumptions above. Do not use either assumption for a pooled or
otherwise shared connection. SQLite uses a transaction-local setting to detect
a commit followed by a replacement transaction without changing caller
savepoints. SQL Server uses its current transaction identifier. Other SQL
paths use a savepoint for the same check, so callers must not create nested
savepoints while those snapshots are open. If continuity cannot be proved,
the snapshot refuses.

The MySQL path also checks that every mapped record, witness, and detected
span table uses InnoDB. Other storage engines refuse because MySQL cannot
provide the required consistent snapshot for them.

### Extension point 2: any other store via `StoreAdapter`

A store adapter exposes the original four reads and one coherent verification
read:

```python
class StoreAdapter(Protocol):
    def span_member_ids(self) -> frozenset[int] | None: ...  # None = unavailable
    def flagged_ids(self) -> frozenset[int]: ...
    def mirror_flagged_ids(self) -> frozenset[int] | None: ...
    def counts(self) -> dict[str, int]: ...
    def verification_state(self) -> Mapping[str, object]: ...
```

`verification_state()` returns `record_ids`, `span_member_ids`, `flagged_ids`,
`mirror_flagged_ids`, `span_receipt`, and exact `records` and `flagged` counts
from one proved publish generation. `record_ids` lets the engine reject orphan
span members and validate the counts. A serving state must include an
independent `LayerReceipt`, including an empty receipt for an intentionally
empty derived layer. Mirrorless, receiptless, building, or generation-changing
states refuse. Raise `RedactionDriftError` when the store is unreachable or
cannot provide a coherent read. Never return a guess.

Writers mark the next generation as building before changing flags, members,
or the mirror. They publish matching ready metadata only after all data and
the primary-side receipt are durable. See the storage recipe for the read and
publish order.

MongoDB, Redis, and Couchbase callers must configure current primary reads and
pass `current_reads=True` to the adapter. A stable but lagging replica can make
old data and old generation markers agree, so replica or eventually
consistent reads cannot prove freshness. For MongoDB, use
`adapter.find_visible(guard)` when reading records. It verifies, executes the
query immediately, then verifies and filters the returned documents again.
The query is sent without a generated span-id exclusion, so its BSON size does
not grow with the derived layer. The guard must come from that adapter. The
adapter performs one complete verification read before the query and one after
it. It does not expose a reusable visibility query.

The Redis adapter reads its four receipt fields as single-key operations with
state and generation checks on both sides. It does not issue a cross-slot
multi-key command, so the default key layout also works with Redis Cluster.

With that contract, `load_guard_from_adapter`, `assert_adapter_current`, and
`adapter_status` use the same verified state.
`InMemoryAdapter` is the reference implementation and the template; the test
suite's contract tests run against it and against client fakes for all five
shipped adapters.

## Two topologies

**Single connection, namespaced span layer**: the scalable chokepoint. The
span tables live in a schema/database the same connection can reach
(PostgreSQL schema, MySQL database, SQL Server `db.schema`, or SQLite
`ATTACH`). Set `SchemaMapping.primary_namespace` and
`SchemaMapping.span_namespace`; the guard pushes anti-joins into the WHERE
clause so the database excludes spans server-side. Non-SQLite SQL readers
require both namespaces so verification never follows a mutable search path:

```python
from jaenys import SchemaMapping
from jaenys.sql import POSTGRESQL, guard_for_connection, sql_read_snapshot


with sql_read_snapshot(conn, dialect=POSTGRESQL) as snapshot:
    guard = guard_for_connection(
        conn,
        mapping=SchemaMapping(
            primary_namespace="app",
            span_namespace="span_layer",
        ),
        dialect=POSTGRESQL,
        snapshot=snapshot,
    )
    predicate = guard.predicate("r")           # NOT EXISTS anti-joins inside
    rows = predicate.fetchall(
        "SELECT r.* FROM {primary} r WHERE {predicate}"
    )
```

The anti-join binds no ids, so the served query scales with the database. The
proof around it does not come free: a guarded read verifies both layers when
the guard is built and again before and after `fetchall` runs the query, and
each verification reads every primary id and flag once. Expect that cost to
grow with the primary table even when a query returns a few rows. The SQLite
writers index the record id in both span-layer tables. If you create those
tables yourself, index that column in each one, or the database may scan both
tables for every row it returns.

**Two connections, materialized guard**: the cross-store path. The helper
opens a primary snapshot, then a span snapshot, and compares the layers in
Python over ID sets. It can combine different supported engines, such as a
primary in PostgreSQL and a span layer in SQLite, including physically
isolated stores:

```python
from jaenys import SchemaMapping
from jaenys.sql import POSTGRESQL, SQLITE, materialized_filter_visible_ids

visible_ids = materialized_filter_visible_ids(
    primary_conn,
    span_conn,
    candidate_ids,
    mapping=SchemaMapping(primary_namespace="app"),
    primary_dialect=POSTGRESQL,
    span_dialect=SQLITE,
    origin="span store",
)
```

This path avoids cross-database SQL, but both connections must still meet the
documented snapshot, transaction-state, and introspection requirements.
Each call owns and closes one fresh snapshot pair.

## Wiring it into an app

The engine is a library, not a proxy: it protects exactly the queries that
are routed through it. Three rules make an integration safe end to end:

1. **One chokepoint.** Give the app a single data-access function (or
   layer) that applies the guard, and let no other code touch the store.
   Every surface built on top -- pages, search, exports -- is then
   filtered automatically, because it cannot reach the data any other way.
   A raw query that skips the predicate returns everything.
2. **Blur needs a safe view.** Deliverable-but-flagged rows are marked
   `"blurred": true`; the engine never alters text. Replace or withhold their
   sensitive fields before an ordinary client receives them. In-span rows
   need no presentation handling because they never arrive.
3. **Handle a refusal as a controlled interruption.** When the layers drift,
   the chokepoint raises `RedactionDriftError`. Catch it at the route boundary
   and answer "temporarily unavailable" (a 503). The app process and primary
   store stay up, while guarded content remains unavailable until the span
   derivation re-runs. Never catch-and-serve-anyway -- the refusal *is* the
   security feature.

[`examples/demo_app_integration.py`](https://github.com/moizari/jaenys/blob/main/examples/demo_app_integration.py) is
a runnable version of all three: a chokepoint route serving JSON, the blur
mark rendered, a drifted store answered with a 503, and the bypassing raw
query shown for contrast (counts only).

## `local_llm_guard`: constrain local model endpoints

The second, smaller package solves an adjacent problem: pipelines that
analyze sensitive data with a local model need a narrow endpoint and
transport policy. The helper proves that a parsed URL uses an allowed
scheme, host name, and port. Its bundled `urllib` opener also bypasses
environment proxies and refuses automatic redirects. It cannot prove DNS,
hosts-file, routing, or what a service forwards after receiving a request.

```python
from local_llm_guard import build_local_opener, enforce_local_redirect_url, enforce_local_url

base = enforce_local_url("http://localhost:11434")   # returns normalized URL
# raises LocalEndpointError for anything non-local:
#   remote hosts, localhost.evil.example, embedded credentials,
#   query strings, non-root paths, non-http(s) schemes

# The standard-library opener ignores environment proxies and does not
# follow redirects automatically.
opener = build_local_opener()

# Disable automatic redirects. Before following each Location value:
next_url = enforce_local_redirect_url(current_url, response_location)
```

Allowed hosts default to `localhost`, `127.0.0.1`, and `::1`. Container host
aliases are not accepted by default because their address depends on the
deployment. Pass `allowed_hosts=` only after verifying how an added name is
resolved in that environment.

Checking the base URL does not control an HTTP client's proxy or redirect
behavior. `build_local_opener()` provides a proxy-free, no-redirect transport
for `urllib`. With another client, disable environment proxies and automatic
redirects explicitly, then validate every redirect hop with
`enforce_local_redirect_url`. The redirect helper accepts local request paths
and query strings, strips fragments, and rejects a hop whose scheme, host,
port, or credentials are unsafe. Rejection messages do not repeat the URL.

It also ships hardened cleanup for local reasoning models whose output wraps
JSON in reasoning blocks and code fences: `strip_reasoning_blocks` (handles
unterminated blocks), `strip_json_wrapper`, and `parse_json_content`. Tags in
closed quotes, inline code, and backtick fences remain literal. Ambiguous
truncated quote and fence tails are handled conservatively. An unresolved
response boundary causes a refusal instead of a guess, and strict JSON parsing
rejects duplicate object keys and non-finite numbers. That is deliberately all
it does. For
schema-validated LLM calls, retries, and structured output, use
[Instructor](https://github.com/instructor-ai/instructor),
[Guardrails](https://github.com/guardrails-ai/guardrails), or
[Outlines](https://github.com/dottxt-ai/outlines).

## Non-goals

- **Not an entity detector.** The engine never decides *what* is sensitive;
  it governs visibility of whatever your flag layer and span derivation say.
  The `derivation` templates match exactly the keywords and cues you
  populate them with -- for real entity detection, compose with
  [Presidio](https://github.com/microsoft/presidio) or your own classifier
  (plug it in as the detector's `extra` callable).
- **Not an automatic span deriver.** Re-deriving spans and rewriting the
  mirror stays a caller-triggered pipeline step; the `derivation` module
  gives that step scaffolding, not autonomy. Nothing re-derives behind your
  back -- which is exactly what the freshness guarantee depends on.
  [`examples/demo_span_derivation.py`](https://github.com/moizari/jaenys/blob/main/examples/demo_span_derivation.py) is
  the worked walkthrough.
- **Not a proxy or gateway.** For routing/limiting LLM traffic, see
  [LiteLLM](https://github.com/BerriAI/litellm).
- **Not an ORM or query builder.** It hands you WHERE-clause predicates and
  filtered rows; your data access stays yours.

## Development

```
pip install -e . pytest ruff
python -m pytest            # full suite: stdlib only, no servers needed
ruff check .
```

Integration tests against live PostgreSQL/MongoDB/Redis activate via the
`JAENYS_*` environment variables listed above and skip cleanly without
them.

## License

Apache-2.0. See [LICENSE](https://github.com/moizari/jaenys/blob/main/LICENSE).
