# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.2] - 2026-12-23

- Added `sqlite.rebuild_layers`, which stages and verifies the span database
  before writing primary flags and the drift witness. It can replace a corrupt
  span file, restores the old bytes if the primary write fails, and preserves
  file metadata during replacement. Rebuilds refuse SQLite rollback, WAL, and
  shared-memory sidecars before replacement so recovery pages cannot overwrite
  the staged layer. The empty WAL file that a read-only connection leaves
  beside a WAL-mode span store is cleaned up first, so it does not block a
  rebuild.
- Added coherent SQL read snapshots. Snapshot-bound predicates execute through
  `fetchall`, recheck the verified layers before and after the query, and guard
  a qualified primary subquery so an outer condition cannot restore hidden
  rows. A relevant write on the guarded connection now refuses before output.
  SQLite transaction checks no longer disturb caller savepoints.
- Non-SQLite SQL reads now require fixed primary and span namespaces. SQL
  Server uses its current transaction identifier, PostgreSQL selects the
  correct start statement for the driver's autocommit mode, and MySQL pins
  repeatable read and requires InnoDB tables.
- Oracle, Redshift, TiDB, and Vitess remain rendering-only dialects. Their
  guarded snapshot entry points refuse until those transaction contracts are
  verified.
- SQL validation now rejects malformed or duplicate ids, nonbinary flags,
  mapping objects passed as positional parameters, ambiguous question-mark
  operators, unsafe aliases, empty versioned groups, and statements over the
  dialect parameter limit. Direct-table checks distinguish relation references,
  including SQLite's single-quoted relation form, from column names and result
  aliases. Nested common table expressions retain their normal scope.
  PostgreSQL Unicode-escaped identifiers and MySQL-family executable comments
  refuse because the direct-table check cannot resolve them safely. MySQL
  catalog checks follow the server's identifier case rules. Driver errors are
  converted to content-free refusals.
- Materialized two-connection reads now own a fresh primary-first snapshot pair
  for each operation. Reused, copied, reordered, replaced, or expired
  connection guards refuse.
- Core guards now require a drift witness. Missing or unreadable span data
  refuses even when no records are flagged, and the canonical empty digest is
  checked instead of trusting a zero count alone.
- Added `LayerReceipt` and coherent adapter verification states. Ready adapter
  generations require a complete mirror and an independently stored receipt.
  MongoDB, Redis, and Couchbase also require current primary reads.
- Redis receipt reads now work across cluster slots without changing the key
  layout. MongoDB guarded reads no longer put every span id into one query or
  repeat verification scans beyond the required before and after checks.
- Derivation now copies source rows once, preserves live flags when no detector
  is supplied, verifies an ordered source snapshot during publication, and
  normalizes aware timestamps before timeout checks. Hook failures and malformed
  inputs produce controlled refusals.
- SQLite layer writers reject wrong layer objects and active caller
  transactions. Record changes caused by triggers, missing ids, duplicate ids,
  and overlapping mapped roles roll the write back. Rebuilds refuse span files
  with multiple hard links before atomic replacement can detach another path.
- Local endpoint validation now rejects malformed allowlists, non-ASCII
  hostname aliases, empty ports, credentials, unsafe redirects, control
  characters, and surrounding whitespace without repeating rejected URL data.
  The standard-library opener disables proxies and automatic redirects.
- Reasoning cleanup now handles nested and crossed tags, quoted literal tags,
  malformed fences, large incomplete inputs, and ambiguous JSON boundaries.
  When an unmatched quote leaves it unclear whether a closing tag is real or
  quoted, the result is empty instead of text that may still be reasoning.
  Strict JSON parsing rejects duplicate object keys, non-finite numbers, and
  non-string response content.
- Top-level row helpers now refuse caller-supplied span member sets. Serving
  through a loaded guard remains the supported path because it verifies the
  live flags, mirror, witness, and input snapshot together.
- SQLite rebuild rollback now covers interrupts raised during the primary
  write. Attached-read cleanup converts detach failures into controlled
  refusals without replacing an exception raised by the caller. Generic SQL
  snapshots also restore partial setup after interrupts and preserve caller
  exceptions when cleanup fails.
- Repository hygiene checks now inspect annotated tag metadata and raw binary
  blobs in both the current tree and commit history. Local unreferenced Git
  objects are checked as well.
- Added the dependency-free guided console, `jaenys inspect`,
  `jaenys template`, `jaenys --version`, counts-only refusal details, and
  atomic configuration replacement. Configuration permissions are applied
  before replacement, so a permission failure leaves the prior file unchanged.
  Mapping and console configuration files reject duplicate JSON object keys.
  Noninteractive Windows runs now refuse instead of treating a closed input
  stream as success.
- Added live PostgreSQL, MongoDB, and Redis integration jobs. Release jobs test
  extracted archives and isolated wheel installs, validate metadata, check
  dependency health, and require the release tag to match the default branch
  head. Verification and builds run without publishing credentials, and only
  verified artifacts enter the credentialed publishing job.
- Guarded SQL reads now accept common table expressions that shadow the mapped
  primary table after reading through the guarded primary slot, including
  expressions inside parenthesized query blocks. Raw references inside the
  expression and qualified primary references still refuse.
- Quoted common table expression names now retain their case during
  direct-table checks. A case-distinct name cannot hide a direct reference to
  the mapped primary table from the guarded-query check.
- SQL mirror reads now validate every record id and source flag before using
  the mirror. Corruption on a row whose reason is `span` refuses instead of
  passing unnoticed.
- Wheel and source builds use Core Metadata 2.4 so strict metadata validation
  succeeds with the release toolchain.
- Expanded repository checks to cover public paths, workflow pins, commit
  metadata, and full history. Public prose and errors use plain punctuation and
  keep private development terms out of tracked files.
- Fixed DynamoDB scan completion when the final response includes an empty
  `LastEvaluatedKey`.
- Fixed PostgreSQL placeholder rendering for a question mark inside a
  dollar-quoted string, which was counted as a parameter. Unquoted identifiers
  that contain dollar signs still render as names.
- Fixed guarded SQLite reads that slowed down with the square of the store
  size. The span-layer tables had no index on the record id, so every row
  scanned both of them, and a read of 100,000 records took minutes. The layer
  writers now add the index. A span store written by an earlier version gets
  it on the next rebuild.
- SQLite file replacement now flushes the published file and its parent
  directory before reporting success.
- The guided console now refuses an empty project setup instead of saving it
  and asking the user to run setup again.
- Attached SQL reads now refuse when a span id, a span group version, or a
  primary flag converts to the right integer in Python but does not compare
  equal to it in SQL. SQLite columns declared without a type do not convert
  between text and integers, so a text id could slip past the anti-join and
  serve an in-span row, and a text version could drop a whole versioned span.
- The guarded-query check now finds a direct primary-table reference listed
  after a join condition (`JOIN q ON a = b, records x`) and after MySQL's
  `STRAIGHT_JOIN`.
- Read snapshots now end their transaction on connections whose driver skips
  `rollback()` in autocommit mode, such as sqlite3 opened with
  `autocommit=True` and psycopg2 with autocommit enabled. The open read
  transaction had blocked writers and refused every later guarded read on the
  connection. A sqlite3 connection opened with `autocommit=False` refuses with
  a message that names that mode.
- An outer table alias spelled like the span namespace (for example the
  default attach name) no longer breaks the guarded primary subquery.
- Added the full-screen shell as the `shell` packaging extra
  (`pip install 'jaenys[shell]'`, built on Textual). It shows the store pair
  with a live sync badge, a counts dashboard, an editable vocabulary, a dry-run
  preview with hit counts for each keyword and cue, sessions by end reason, and
  matched record ids, and a log. Store checks, previews, and rebuilds run in
  the background so the screen stays responsive. `/derive` asks before it
  rewrites both layers and reminds the operator to reload loaded guards. `/export` writes the policy
  as a Python derivation snippet. The shell shows counts, ids, and policy
  terms, never record text. Bare `jaenys` opens it when the extra is installed
  and falls back to the plain console, which shares its settings file,
  otherwise. The engine keeps zero runtime dependencies.
- Added `jaenys derive`, the noninteractive twin of the shell's derive:
  `--dry-run` prints the counts-and-ids preview as JSON, with hit counts listed
  in configured order unless `--show-terms` names the policy terms, and a plain
  run publishes the staged rebuild and exits 1 unless the layers verify in
  sync. Bare `jaenys` opens the shell only for a supported Textual release and
  falls back to the plain console otherwise.
- The console and the SQLite publisher order text-stored integer ids by value,
  not as strings, so a session no longer skips its real neighbours when ids
  reach two digits.
- The guarded-query check now reads query text by each dialect's rules for
  literals and comments, and again under each server setting that changes
  them, such as backslash escapes in MySQL and PostgreSQL strings and a
  carriage return ending a line comment. It refuses when any reading finds a
  direct primary-table reference. A quote inside a comment, a dollar-quoted
  string, an escaped quote, a SQLite bracketed name, or a PostgreSQL array
  bracket could otherwise hide a raw reference from the check. The check now
  runs in linear time: a 16 KB query that took about 48 seconds to scan takes
  milliseconds.
- The guarded-query check now finds a primary-table reference after SQL
  Server `APPLY`, after `MERGE` or `DELETE` written without `INTO` or `FROM`
  (with or without `TOP (n)`), and after MySQL `HANDLER`. Caller fragments
  joined to a guard predicate with `.and_()` or `combine_predicates` are
  checked like the query around them. A guarded query with a second statement
  refuses with `guarded_sql_multiple_statements`.
- The guarded-query check now follows a comma-separated table list past a
  column named like a clause (`ON a.offset = b.offset, records raw`), a quoted
  or qualified clause word, and a MySQL index hint. It also finds a table named
  after a bare `IN`, inside an ODBC `{OJ ...}` escape, or with an empty
  qualifier such as `db..records`. SQLite runs several of these forms, and each
  one could have read the primary table without the guard.
- Guarded SQL reads now check the primary ids and flags in one pass per
  verification instead of three, and `predicate()` only confirms that the
  verified snapshot is still open, because `fetchall()` verifies before and
  after the query. On a 200,000-record store one guarded read went from about
  1.9 seconds to about 0.5 seconds.
- Fixed the SQLite layer writers on sqlite3 connections opened with
  `autocommit=True`. Each statement committed on its own, so a refused
  `write_flags` or `write_span_layer` reported that nothing had changed after
  it had already replaced stored rows. The writers now commit or roll back
  their own transaction in every connection mode.
- Status now reports a span store that cannot be loaded through its refusal
  fields, like primary corruption, instead of exiting with only a message. A
  mapping that names a missing primary id or flag column refuses with
  `primary_schema_missing` and null counts instead of reading as malformed
  flags. SQL driver errors now say the store may not match the configured
  mapping, and the README notes that a PostgreSQL `BOOLEAN` flag column is not
  supported. SQLite generated columns count as existing columns.
- The console and the shell expand `~` in database paths when settings are
  saved or loaded, and in the `/export` target, so a path that passes
  validation also opens.
  `jaenys derive --show-terms` without `--dry-run` is now a usage error
  instead of a silent publish, and the shell shows a damaged span store as
  drift rather than as a missing layer.
- `rebuild_verification_failed` now has its own remediation. The `shell` extra
  declares Rich, which the shell imports directly. CI runs with a read-only
  token and a pinned ruff, and ruff now enforces the 100-column limit.
- The console and the shell now save database paths as absolute paths. The
  settings file lives in the user config directory, so a relative path saved
  as typed pointed at a different file whenever a later command ran from
  another directory. A hand-written settings file may still use relative
  paths, which resolve against the current directory.
- `jaenys status` and `jaenys inspect` can check the project the console or
  shell saved: `--project` reads the default settings file and
  `--console-config PATH` reads a named one, using the saved stores and the
  saved table and column names. A saved project is never picked up without
  one of those options, so a deploy gate checks what its command line names.
- Added `jaenys status --summary`, a short aligned table for reading at a
  terminal, with the same exit status as the JSON report. `/status` in the
  plain console prints that table and names the next step; `/status json`
  prints the full report. A path the output encoding cannot hold prints with
  escapes instead of stopping the report.
- An option passed to a command it does not belong to is now a usage error, so
  `jaenys derive --primary-db other.db` cannot ignore the path and publish to
  the saved project. An option with an empty value, such as an unset variable
  in a script, is a usage error too.
- A policy of keywords alone no longer reads the configured timestamp column,
  so one empty or unparsable timestamp does not refuse a derivation that never
  uses it. Session policies still require every timestamp. The shell export
  leaves the column out in the same case.
- Derivation from the console, the shell, and `jaenys derive` now checks that
  the configured columns exist and refuses with `console_columns_missing`,
  naming the missing column. SQLite reads an unknown quoted name as a string
  literal, so a mistyped column used to surface as "row 1 has no text". A
  missing primary store refuses with `primary_store_missing`. `/start`,
  `/open`, and `/mapping` point out a missing store, table, or column as soon
  as it is saved. Column names may differ from the table's own spelling in
  letter case, as SQLite allows.
- Mistyped console and shell commands refuse with `console_command_unknown`
  and name the closest real command. Wrong arguments refuse with
  `console_usage`, and mapping file problems with `mapping_file_invalid`,
  where all three used to carry the general `redaction_drift` code. Bare
  `/cues` lists both kinds of cue.
- A settings file that cannot be loaded now says why: invalid JSON, an unknown
  setting, or the setting with the wrong type. The message names the setting
  and never a stored value. `status`, `inspect`, and `derive` refuse a
  `--console-config` path that does not exist instead of reporting that no
  project is configured.
- The PyPI badge in the README often showed as a broken image on GitHub,
  because GitHub's image proxy gave up on the live badge before it loaded. The
  badge is now a file in the repository, updated with each release.

## [0.1.1] - 2026-07-10

- Fixed SQL serve paths so malformed primary ids and flags refuse before a
  predicate can be used. Validation streams through the primary table rather
  than materializing it in memory.
- Fixed document adapters to reject duplicate mapped record ids before they
  collapse into a set during freshness checks.
- Fixed versioned span detection to require the join key on both source tables,
  so incomplete schemas refuse before query execution.
- Added SQL Server `database.schema` namespace support for cross-database span
  layers and information-schema checks.
- Made generic SQL status reports include layer-sync state, and removed raw
  stored values from refusal messages.
- Fixed MongoDB filters to include BSON boolean flags, which the core accepts as
  the flag domain values `0` and `1`.
- Updated the trusted-publishing workflow to Python 3.14 and current GitHub
  Actions releases that run on Node 24.
- Added `docs/CONFORMANCE.md`, `docs/COMPARISONS.md`, and
  `docs/BEST_EFFORT_REDACTION.md`.

## [0.1.0] - 2026-07-03

Initial release.

- Added the store-neutral two-layer model, the `VISIBLE`, `BLUR`, and `HIDDEN`
  states, and fail-closed freshness verification.
- Added PEP 249 SQL support with SQLite as the reference backend, plus
  PostgreSQL, MySQL, SQL Server, Oracle, and generic ANSI rendering.
- Added in-memory, MongoDB, Redis, DynamoDB, Couchbase, and Firestore adapters
  without runtime driver imports.
- Added keyword and cue-session derivation templates, SQLite layer writers, a
  counts-only command-line status check, and runnable integration examples.
- Added the drift witness, which records span membership in the primary store
  so a missing or emptied span store cannot pass as current.
- Added the `local_llm_guard` helpers for local endpoint checks and response
  cleanup.
- Added type information for both packages. The distribution supports Python
  3.10 and later, has no runtime dependencies, and uses the Apache-2.0 license.
