# Security Policy

## What counts as a vulnerability here

This library's entire purpose is a guarantee: **records inside derived spans
are never served on normal surfaces, strict paths exclude standalone flagged
records, and unprovable layer state refuses instead of serving.** A
blur-inclusive path is safe only when the caller replaces or withholds the
flagged fields before delivery. Anything that breaks those rules is a
security vulnerability, including:

- any way to make a serve-path helper (`predicate`, `annotate_rows`,
  `filter_visible_ids`, `materialized_filter_visible_ids`, or an adapter
  read) return `HIDDEN`-state rows, or make a strict path return a
  `BLUR`-state row;
- any state (drift, corruption, unreachable store, junk data, crafted
  mapping/identifier input) that is served best-effort instead of raising
  `RedactionDriftError`;
- SQL or query-operator injection through mapping names, aliases,
  namespaces, or dialect fields;
- record content leaking into refusal messages, status reports, or logs
  (status reports are counts-only; refusal messages may name a record id or a
  stored value's type, never record content);
- `local_llm_guard.enforce_local_url` accepting a hostname outside the
  configured local allowlist.

Crashes, misleading errors on already-refused paths, and performance issues
are ordinary bugs; please open a regular issue for those.

## Reporting

Please **do not open a public issue for vulnerabilities.** Instead use
GitHub's private reporting: **Security > Report a vulnerability** on the
repository. You should receive an acknowledgement within a few days.

If the private reporting option is unavailable, email
[moiz.ari@outlook.com](mailto:moiz.ari@outlook.com) with
`Jaenys security report` in the subject. Do not include production records,
credentials, or other sensitive data.

Include a minimal reproduction. The synthetic-fixture helpers in
`tests/conftest.py` are usually enough to demonstrate any leak.

## Supported versions

| Version | Supported |
|---|---|
| latest 0.1.x | yes |
| anything older | no, upgrade first |

## Design notes relevant to auditors

- Guarded serve and status paths are read-only against both stores. Layer
  publication is separate and explicit through the writer functions and
  console rebuild flow. The package has **zero runtime dependencies**.
  Identifiers pass an allowlist (`validate_name`) before any quoting; all
  values are bound parameters, never interpolated.
- Supported SQL paths keep verification and serving in a stable read
  transaction. The two-connection helper pins the primary view before it
  opens the span snapshot, then rechecks both before returning.
- Guarded SQL connections must read authoritative data or replicas with
  synchronous currentness guarantees. Two lagging asynchronous replicas can
  agree on an old generation, so they are not supported serve sources.
- Stored ids/flags are coerced fail-closed; the flag domain is exactly
  `{0, 1}`, and refusal messages report offending value types rather than
  their contents.
- `fetchall()` reads guarded query text under every lexical reading its
  dialect allows, including server settings that change where a literal or
  comment ends, and refuses when any reading names the mapped primary table
  outside `{primary}`. Combined predicate fragments are read the same way,
  and a guarded query must be one statement. The check sees text only, so a
  table named inside dynamic SQL or read through a view is out of its reach:
  guarded query text must come from application code, not from end users.
