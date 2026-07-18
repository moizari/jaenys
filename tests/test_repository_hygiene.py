"""Public repository language checks collected by the normal test suite."""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DIRECTORIES = ("src", "tests", "examples", "docs", ".github")
PUBLIC_ROOT_FILES = {
    ".gitattributes",
    ".gitignore",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "LICENSE",
    "NOTICE",
    "README.md",
    "SECURITY.md",
    "pyproject.toml",
}
GENERATED_DIRECTORIES = {"__pycache__", ".pytest_cache", ".ruff_cache", "build", "dist"}
PUBLIC_BINARY_SUFFIXES = {
    ".gif",
    ".gz",
    ".ico",
    ".jpeg",
    ".jpg",
    ".pdf",
    ".png",
    ".ttf",
    ".webp",
    ".woff",
    ".woff2",
    ".zip",
}

# Terms are stored as digests so the checker does not contain the text it rejects.
# Each tuple is (character count, SHA-256 digest).
PROHIBITED_MARKER_DIGESTS = frozenset(
    {
        (4, "7e73b026cfd1b008c5580cc3d1d65bf7e59e70f8fd934508c40ad473835ea22a"),
        (5, "57de4cf40144bdf7d00010f2f5557a7d642c2b9705309bfade167dd313e2ca93"),
        (6, "5d72436256ada53828b51895a94bb8489e9f1ac4fe937a8024ef1594e7045ff6"),
        (6, "7d3194f79e645c42e4396dda38be04766810ec6a00d00aced3ffc2a0a1f1a9ef"),
        (6, "c857d09db23e6822e3600bc06ad8d58f92ed62bc8efd81c753f77048662cb97d"),
        (7, "3ea125d0bff386e6754b3782b300016fc79a9cf8f8669c0a5c3db64467ddb681"),
        (7, "908ada823720127cf28f41f092efaea52d1bd2e177927145920c3a1107f928d1"),
        (8, "b200592c45d4fef78ed1b5457d4c329effc4611797fa117195e35c2ea18faaf6"),
        (8, "c370f4e5287e29eef416b8f97fb71db781c878139418849db684665401168ab7"),
        (9, "3abb171b8c98aaa97b615f6ee5e8578bec07be1cc70848342d688f4daf2da739"),
        (9, "c70eca6b0f88f44d81a41311647e50fda1ac454ec04ffd442b0eb4743a993131"),
        (10, "3d9a700e3590d5909f027641c693465998cd155a3a23de1cce3c14de260e4d66"),
        (14, "2e8aae79d9566c6391cbf216d0b40760bde9bd51a6c5b0b970a248f679cd718f"),
        (14, "7813670ff886c2f9397c151cf25b097663b3b1edda5c403ebf162982972b2c8e"),
        (3, "053ea4804ef1bb33d4a3d6fb024a614b6d257cebc2bc7cd915da9c9522f37ffc"),
        (7, "60965168ce762e949600281ba6d01fee136e5b6e8257b1f216f9025ed324474c"),
        (12, "746d1113c358e1c93874b12761fba6298d99d01aec38a47f13df47b94d129b37"),
        (13, "7086a5e04b87f69a2af70092fc9f8205243f75d4bb1afe5f26b102f73b9eff09"),
        (15, "9760d607e65eafcf2cef66bf6b6d00e2c2707e9d4bebe4ab2752bfd16233adb6"),
        (17, "14e5076c340152e5ee6ae3ceeec40c784c3f8a6ba69377cb0c78664170381341"),
        (23, "803b3eb2b6af027151950019f2d5ede506a6636a9eafd262b27c23e3f834056f"),
    }
)
BANNED_DASHES = ("\u2013", "\u2014")
BANNED_DASH_BYTES = tuple(dash.encode("utf-8") for dash in BANNED_DASHES)
EXPECTED_COMMIT_AUTHOR = "Moiz Ari <moiz.ari@outlook.com>"
ACTION_USE = re.compile(r"^\s*(?:-\s*)?uses:\s*([^#\s]+)", re.MULTILINE)
FULL_REVISION = re.compile(r"[0-9a-f]{40}")
PACKAGE_VERSION = re.compile(r'^__version__ = "([^"]+)"$', re.MULTILINE)
CHANGELOG_VERSION = re.compile(r"^## \[([^\]]+)\]", re.MULTILINE)
CONFORMANCE_SCENARIO = re.compile(r"^\|\s*(\d+)\s*\|", re.MULTILINE)


def _public_text_files() -> list[Path]:
    files: set[Path] = set()
    for directory_name in PUBLIC_DIRECTORIES:
        directory = REPOSITORY_ROOT / directory_name
        if not directory.exists():
            continue
        files.update(
            path
            for path in directory.rglob("*")
            if (path.is_file() or path.is_symlink())
            and path.suffix.lower() not in PUBLIC_BINARY_SUFFIXES
            and not any(
                part in GENERATED_DIRECTORIES or part.endswith(".egg-info")
                for part in path.relative_to(REPOSITORY_ROOT).parts
            )
        )
    files.update(
        path
        for name in PUBLIC_ROOT_FILES
        if (path := REPOSITORY_ROOT / name).exists()
        and (path.is_file() or path.is_symlink())
        and path.suffix.lower() not in PUBLIC_BINARY_SUFFIXES
    )
    return sorted(files)


@lru_cache(maxsize=8)
def _marker_digest_groups(
    markers: frozenset[tuple[int, str]],
) -> tuple[tuple[int, frozenset[bytes]], ...]:
    grouped: dict[int, set[str]] = {}
    for length, expected in markers:
        grouped.setdefault(length, set()).add(expected)
    result: list[tuple[int, frozenset[bytes]]] = []
    for length, expected in sorted(grouped.items()):
        result.append((length, frozenset(bytes.fromhex(digest) for digest in expected)))
    return tuple(result)


@lru_cache(maxsize=512)
def _has_prohibited_marker_for(
    value: str,
    markers: frozenset[tuple[int, str]],
) -> bool:
    folded = value.casefold()
    groups = _marker_digest_groups(markers)
    try:
        encoded = folded.encode("ascii")
    except UnicodeEncodeError:
        encoded = None
    if encoded is not None:
        view = memoryview(encoded)
        for length, expected in groups:
            for index in range(len(encoded) - length + 1):
                candidate = view[index : index + length]
                if hashlib.sha256(candidate).digest() in expected:
                    return True
        return False
    for length, expected in groups:
        for index in range(len(folded) - length + 1):
            candidate = folded[index : index + length].encode("utf-8")
            if hashlib.sha256(candidate).digest() in expected:
                return True
    return False


def _has_prohibited_marker(value: str) -> bool:
    return _has_prohibited_marker_for(value, PROHIBITED_MARKER_DIGESTS)


def _binary_has_prohibited_marker(value: bytes) -> bool:
    folded = value.lower()
    for length, expected in _marker_digest_groups(PROHIBITED_MARKER_DIGESTS):
        for index in range(len(folded) - length + 1):
            candidate = folded[index : index + length]
            if hashlib.sha256(candidate).digest() in expected:
                return True
    return False


def _binary_content_offenders(value: bytes, *, label: str) -> list[str]:
    offenders: list[str] = []
    if _binary_has_prohibited_marker(value):
        offenders.append(f"{label}: prohibited marker in binary content")
    if any(dash in value for dash in BANNED_DASH_BYTES):
        offenders.append(f"{label}: prohibited dash in binary content")
    return offenders


def _tag_content_offenders(value: bytes, *, ref_name: str) -> list[str]:
    try:
        content = value.decode("utf-8")
    except UnicodeDecodeError:
        return [f"{ref_name}: annotated tag is not readable UTF-8 text"]
    offenders: list[str] = []
    tagger_line = next(
        (
            line.removeprefix("tagger ")
            for line in content.splitlines()
            if line.startswith("tagger ")
        ),
        None,
    )
    if tagger_line is None:
        offenders.append(f"{ref_name}: annotated tag has no tagger")
    else:
        identity, separator, _timestamp = tagger_line.rpartition(" ")
        if separator:
            identity, separator, _timezone = identity.rpartition(" ")
        if not separator or identity != EXPECTED_COMMIT_AUTHOR:
            offenders.append(f"{ref_name}: unexpected annotated tagger")
    if _has_prohibited_marker(content):
        offenders.append(f"{ref_name}: prohibited marker in annotated tag")
    if any(dash in content for dash in BANNED_DASHES):
        offenders.append(f"{ref_name}: prohibited dash in annotated tag")
    return offenders


def _commit_content_offenders(value: bytes, *, object_id: str) -> list[str]:
    try:
        content = value.decode("utf-8")
    except UnicodeDecodeError:
        return [f"{object_id}: commit is not readable UTF-8 text"]
    offenders: list[str] = []
    headers, separator, _message = content.partition("\n\n")
    if not separator:
        offenders.append(f"{object_id}: commit has no message separator")
    for field in ("author", "committer"):
        line = next(
            (
                candidate.removeprefix(f"{field} ")
                for candidate in headers.splitlines()
                if candidate.startswith(f"{field} ")
            ),
            None,
        )
        identity = None
        if line is not None:
            before_timezone, timezone_separator, _timezone = line.rpartition(" ")
            if timezone_separator:
                identity, timestamp_separator, _timestamp = before_timezone.rpartition(" ")
                if not timestamp_separator:
                    identity = None
        if identity != EXPECTED_COMMIT_AUTHOR:
            offenders.append(f"{object_id}: unexpected commit {field}")
    if _has_prohibited_marker(content):
        offenders.append(f"{object_id}: prohibited marker in commit")
    if any(dash in content for dash in BANNED_DASHES):
        offenders.append(f"{object_id}: prohibited dash in commit")
    return offenders


def _read_git_objects(
    object_rows: list[tuple[str, str]],
) -> dict[str, tuple[str, bytes]]:
    if not object_rows:
        return {}
    result = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "cat-file", "--batch"],
        input="".join(f"{object_id}\n" for object_id, _kind in object_rows).encode("ascii"),
        check=True,
        capture_output=True,
    )
    contents: dict[str, tuple[str, bytes]] = {}
    cursor = 0
    expected_kinds = dict(object_rows)
    for requested_id, requested_kind in object_rows:
        header_end = result.stdout.find(b"\n", cursor)
        if header_end < 0:
            raise ValueError("missing Git object header")
        header = result.stdout[cursor:header_end].decode("ascii").split()
        if len(header) != 3:
            raise ValueError("invalid Git object header")
        object_id, kind, raw_size = header
        if object_id != requested_id or kind != requested_kind:
            raise ValueError("unexpected Git object")
        size = int(raw_size)
        start = header_end + 1
        end = start + size
        if end >= len(result.stdout) or result.stdout[end : end + 1] != b"\n":
            raise ValueError("truncated Git object")
        contents[requested_id] = (expected_kinds[requested_id], result.stdout[start:end])
        cursor = end + 1
    if cursor != len(result.stdout):
        raise ValueError("unexpected trailing Git object data")
    return contents


def _read_git_blobs(blob_ids: list[str]) -> dict[str, bytes]:
    rows = [(blob_id, "blob") for blob_id in blob_ids]
    return {object_id: content for object_id, (_kind, content) in _read_git_objects(rows).items()}


def _language_offenders(files: list[Path]) -> list[str]:
    offenders: list[str] = []
    for path in files:
        relative_path = path.relative_to(REPOSITORY_ROOT)
        folded_path = str(relative_path).casefold()
        if _has_prohibited_marker(folded_path):
            offenders.append(f"{relative_path}: prohibited marker in path")
        if any(dash in str(relative_path) for dash in BANNED_DASHES):
            offenders.append(f"{relative_path}: prohibited dash in path")
        if path.is_symlink():
            offenders.append(f"{relative_path}: public file must not be a symlink")
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            offenders.append(f"{relative_path}: could not read as UTF-8 text")
            continue
        if _has_prohibited_marker(text):
            offenders.append(f"{relative_path}: prohibited marker")
        if any(dash in text for dash in BANNED_DASHES):
            offenders.append(f"{relative_path}: prohibited dash")
    return offenders


def _tracked_path_offenders(paths: list[str]) -> list[str]:
    public_directories = {name.casefold() for name in PUBLIC_DIRECTORIES}
    public_root_files = {name.casefold() for name in PUBLIC_ROOT_FILES}
    offenders: list[str] = []
    for path in paths:
        parts = path.replace("\\", "/").split("/")
        root_name = parts[0].casefold()
        if len(parts) == 1 and root_name not in public_root_files:
            offenders.append(f"{path}: unapproved root file is tracked")
        if len(parts) > 1 and root_name not in public_directories:
            offenders.append(f"{path}: unapproved root directory is tracked")
        if _has_prohibited_marker(path):
            offenders.append(f"{path}: prohibited marker in tracked path")
        if any(dash in path for dash in BANNED_DASHES):
            offenders.append(f"{path}: prohibited dash in tracked path")
    return offenders


def test_public_repository_language() -> None:
    files = _public_text_files()
    assert files, "public repository scan found no files"

    offenders = _language_offenders(files)
    assert not offenders, "public repository language check failed:\n" + "\n".join(offenders)


def test_release_versions_agree() -> None:
    package_versions: list[str] = []
    for relative_path in (
        Path("src") / "jaenys" / "__init__.py",
        Path("src") / "local_llm_guard" / "__init__.py",
    ):
        text = (REPOSITORY_ROOT / relative_path).read_text(encoding="utf-8")
        matches = PACKAGE_VERSION.findall(text)
        assert len(matches) == 1, f"{relative_path} must declare one package version"
        package_versions.append(matches[0])

    changelog = (REPOSITORY_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    changelog_versions = CHANGELOG_VERSION.findall(changelog)
    assert changelog_versions, "CHANGELOG.md has no release heading"
    assert package_versions[0] == package_versions[1] == changelog_versions[0]


def test_conformance_scenario_numbers_are_unique_and_contiguous() -> None:
    text = (REPOSITORY_ROOT / "docs" / "CONFORMANCE.md").read_text(encoding="utf-8")
    numbers = [int(value) for value in CONFORMANCE_SCENARIO.findall(text)]

    assert numbers == list(range(1, len(numbers) + 1))


def test_workflow_actions_use_immutable_revisions() -> None:
    workflow_directory = REPOSITORY_ROOT / ".github" / "workflows"
    workflow_files = sorted(workflow_directory.glob("*.yml"))
    workflow_files.extend(sorted(workflow_directory.glob("*.yaml")))
    assert workflow_files, "no workflow files found"

    offenders: list[str] = []
    for path in workflow_files:
        text = path.read_text(encoding="utf-8")
        for action in ACTION_USE.findall(text):
            if action.startswith("./"):
                continue
            _, separator, revision = action.rpartition("@")
            if not separator or FULL_REVISION.fullmatch(revision) is None:
                relative_path = path.relative_to(REPOSITORY_ROOT)
                offenders.append(f"{relative_path}: {action} is not pinned to a full revision")

    assert not offenders, "workflow action pin check failed:\n" + "\n".join(offenders)


def test_publish_requires_the_default_branch_head() -> None:
    workflow = (REPOSITORY_ROOT / ".github" / "workflows" / "publish.yml").read_text(
        encoding="utf-8"
    )

    assert 'BRANCH_COMMIT=$(git rev-parse "origin/$DEFAULT_BRANCH")' in workflow
    assert 'test "$RELEASE_COMMIT" = "$BRANCH_COMMIT"' in workflow
    assert "merge-base --is-ancestor" not in workflow


def test_publish_runs_live_backend_checks() -> None:
    workflow = (REPOSITORY_ROOT / ".github" / "workflows" / "publish.yml").read_text(
        encoding="utf-8"
    )

    assert "Run live integration tests" in workflow
    assert "tests/test_integration_postgres.py" in workflow
    assert "tests/test_integration_mongo_redis.py" in workflow
    assert "JAENYS_PG_DSN:" in workflow
    assert "JAENYS_MONGO_URI:" in workflow
    assert "JAENYS_REDIS_URL:" in workflow


def test_publish_keeps_oidc_permission_out_of_verification() -> None:
    workflow = (REPOSITORY_ROOT / ".github" / "workflows" / "publish.yml").read_text(
        encoding="utf-8"
    )
    verification, separator, publishing = workflow.partition("\n  publish:\n")

    assert separator
    assert "  verify:\n" in verification
    assert "id-token: write" not in verification
    assert "actions/upload-artifact@" in verification
    assert "needs: verify" in publishing
    assert publishing.count("id-token: write") == 1
    assert "contents: read" not in publishing
    assert "actions/download-artifact@" in publishing
    assert "pip install" not in publishing
    assert "pytest" not in publishing
    assert "actions/checkout@" not in publishing
    assert "python -m build" not in publishing


def test_legacy_console_config_is_ignored() -> None:
    ignore = (REPOSITORY_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".jaenys.json" in ignore


def test_tracked_paths_exclude_private_files_and_markers() -> None:
    if not (REPOSITORY_ROOT / ".git").exists():
        pytest.skip("source archive has no Git index")
    try:
        result = subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "ls-files", "-z"],
            check=True,
            capture_output=True,
        )
    except FileNotFoundError:
        pytest.skip("git is not installed")
    except subprocess.CalledProcessError:
        pytest.fail("could not inspect tracked repository paths", pytrace=False)

    try:
        decoded_paths = result.stdout.decode("utf-8")
    except UnicodeDecodeError:
        pytest.fail("tracked repository paths are not valid UTF-8", pytrace=False)
    paths = [path for path in decoded_paths.split("\0") if path]
    offenders = _tracked_path_offenders(paths)
    for path_text in paths:
        if Path(path_text).suffix.lower() not in PUBLIC_BINARY_SUFFIXES:
            continue
        path = REPOSITORY_ROOT / path_text
        if path.is_symlink():
            continue
        try:
            content = path.read_bytes()
        except OSError:
            offenders.append(f"{path_text}: tracked binary file is unreadable")
            continue
        offenders.extend(_binary_content_offenders(content, label=path_text))

    assert not offenders, "tracked repository path check failed:\n" + "\n".join(offenders)


def test_repository_history_has_clean_public_metadata_and_content() -> None:
    if not (REPOSITORY_ROOT / ".git").exists():
        pytest.skip("source archive has no Git history")
    try:
        shallow = subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "--is-shallow-repository"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if shallow == "true":
            pytest.fail("repository history check requires a full clone", pytrace=False)
        commits = subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "rev-list", "--all"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        tag_rows = subprocess.run(
            [
                "git",
                "-C",
                str(REPOSITORY_ROOT),
                "for-each-ref",
                "--format=%(objecttype)%00%(objectname)%00%(refname)",
                "refs/tags",
            ],
            check=True,
            capture_output=True,
        ).stdout.splitlines()
    except FileNotFoundError:
        pytest.skip("git is not installed")
    except subprocess.CalledProcessError:
        pytest.fail("could not inspect repository history", pytrace=False)
    assert commits, "repository history contains no commits"

    offenders: list[str] = []
    blob_sources: dict[str, tuple[str, str]] = {}
    for raw_row in tag_rows:
        try:
            object_type, object_id, raw_ref_name = raw_row.split(b"\0", 2)
            ref_name = raw_ref_name.decode("utf-8")
        except (UnicodeDecodeError, ValueError):
            pytest.fail("could not read repository tags", pytrace=False)
        if _has_prohibited_marker(ref_name):
            offenders.append(f"{ref_name}: prohibited marker in tag name")
        if any(dash in ref_name for dash in BANNED_DASHES):
            offenders.append(f"{ref_name}: prohibited dash in tag name")
        if object_type != b"tag":
            continue
        try:
            tag_content = subprocess.run(
                ["git", "-C", str(REPOSITORY_ROOT), "cat-file", "tag", object_id.decode("ascii")],
                check=True,
                capture_output=True,
            ).stdout
        except (UnicodeDecodeError, subprocess.CalledProcessError):
            pytest.fail(f"could not read annotated tag {ref_name}", pytrace=False)
        offenders.extend(_tag_content_offenders(tag_content, ref_name=ref_name))

    for commit in commits:
        try:
            metadata = subprocess.run(
                [
                    "git",
                    "-C",
                    str(REPOSITORY_ROOT),
                    "show",
                    "-s",
                    "--format=%an <%ae>%x00%cn <%ce>%x00%B",
                    commit,
                ],
                check=True,
                capture_output=True,
            ).stdout.decode("utf-8")
            author, committer, message = metadata.split("\0", 2)
            tree = subprocess.run(
                ["git", "-C", str(REPOSITORY_ROOT), "ls-tree", "-r", "-z", commit],
                check=True,
                capture_output=True,
            ).stdout
        except (subprocess.CalledProcessError, UnicodeDecodeError):
            pytest.fail(f"could not read commit {commit}", pytrace=False)
        if author.strip() != EXPECTED_COMMIT_AUTHOR:
            offenders.append(f"{commit}: unexpected commit author")
        if committer.strip() != EXPECTED_COMMIT_AUTHOR:
            offenders.append(f"{commit}: unexpected commit committer")
        if _has_prohibited_marker(message):
            offenders.append(f"{commit}: prohibited marker in commit message")
        if any(dash in message for dash in BANNED_DASHES):
            offenders.append(f"{commit}: prohibited dash in commit message")

        entries = [entry for entry in tree.split(b"\0") if entry]
        paths: list[str] = []
        blob_paths: list[tuple[str, str]] = []
        try:
            for entry in entries:
                header, raw_path = entry.split(b"\t", 1)
                mode, kind, blob_id = header.decode("ascii").split()
                path = raw_path.decode("utf-8")
                paths.append(path)
                if mode == "120000":
                    offenders.append(f"{commit}:{path}: tracked history contains a symlink")
                if kind == "blob":
                    blob_paths.append((blob_id, path))
        except (UnicodeDecodeError, ValueError):
            pytest.fail(f"commit {commit} has an unreadable tree", pytrace=False)
        offenders.extend(f"{commit}:{item}" for item in _tracked_path_offenders(paths))

        for blob_id, path in blob_paths:
            if blob_id in blob_sources:
                continue
            blob_sources[blob_id] = (commit, path)

    try:
        blob_contents = _read_git_blobs(list(blob_sources))
    except (OSError, ValueError, subprocess.CalledProcessError):
        pytest.fail("could not read historical repository content", pytrace=False)
    for blob_id, (commit, path) in blob_sources.items():
        if Path(path).suffix.lower() in PUBLIC_BINARY_SUFFIXES:
            offenders.extend(
                _binary_content_offenders(blob_contents[blob_id], label=f"{commit}:{path}")
            )
            continue
        try:
            content = blob_contents[blob_id].decode("utf-8")
        except UnicodeDecodeError:
            offenders.append(f"{commit}:{path}: historical file is not readable UTF-8 text")
            continue
        if _has_prohibited_marker(content):
            offenders.append(f"{commit}:{path}: prohibited marker in historical content")
        if any(dash in content for dash in BANNED_DASHES):
            offenders.append(f"{commit}:{path}: prohibited dash in historical content")

    try:
        reachable_rows = subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "rev-list", "--objects", "--all"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        reachable_ids = {row.split(" ", 1)[0] for row in reachable_rows if row}
        reachable_ids.update(
            object_id.decode("ascii")
            for object_type, object_id, _ref_name in (
                raw_row.split(b"\0", 2) for raw_row in tag_rows
            )
            if object_type
        )
        all_rows = subprocess.run(
            [
                "git",
                "-C",
                str(REPOSITORY_ROOT),
                "cat-file",
                "--batch-all-objects",
                "--batch-check=%(objectname) %(objecttype)",
                "--unordered",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        extra_rows = [
            (object_id, kind)
            for row in all_rows
            if row
            for object_id, kind in [row.split()]
            if object_id not in reachable_ids and kind in {"blob", "commit", "tag", "tree"}
        ]
        extra_rows.sort(key=lambda item: (item[1] not in {"commit", "tag"}, item[1], item[0]))
        extra_contents = _read_git_objects(extra_rows)
    except (OSError, ValueError, subprocess.CalledProcessError, UnicodeDecodeError):
        pytest.fail("could not inspect unreferenced Git objects", pytrace=False)
    for object_id, (kind, content) in extra_contents.items():
        if kind == "commit":
            offenders.extend(_commit_content_offenders(content, object_id=object_id))
        elif kind == "tag":
            offenders.extend(_tag_content_offenders(content, ref_name=object_id))
    if not offenders:
        for object_id, (kind, content) in extra_contents.items():
            if kind in {"commit", "tag"}:
                continue
            offenders.extend(_binary_content_offenders(content, label=object_id))

    assert not offenders, "repository history check failed:\n" + "\n".join(offenders)


def test_public_file_scan_uses_paths_relative_to_repository(tmp_path, monkeypatch) -> None:
    repository = tmp_path / "dist" / "repository"
    source = repository / "src"
    generated = source / "build"
    generated.mkdir(parents=True)
    public_module = source / "public_module.py"
    public_module.write_text("value = 1\n", encoding="utf-8")
    (generated / "generated.py").write_text("value = 2\n", encoding="utf-8")
    public_dotfile = repository / ".gitignore"
    public_dotfile.write_text("*.pyc\n", encoding="utf-8")
    public_attributes = repository / ".gitattributes"
    public_attributes.write_text("* text=auto\n", encoding="utf-8")
    extensionless = source / "CODEOWNERS"
    extensionless.write_text("* @maintainer\n", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "REPOSITORY_ROOT", repository)

    files = _public_text_files()

    assert public_module in files
    assert public_dotfile in files
    assert public_attributes in files
    assert extensionless in files
    assert generated / "generated.py" not in files


def test_non_utf8_public_file_is_reported(tmp_path, monkeypatch) -> None:
    repository = tmp_path / "repository"
    public_file = repository / "src" / "broken.py"
    public_file.parent.mkdir(parents=True)
    public_file.write_bytes(b"\xff\xfe")
    monkeypatch.setattr(sys.modules[__name__], "REPOSITORY_ROOT", repository)
    relative_path = Path("src") / "broken.py"

    assert _language_offenders([public_file]) == [f"{relative_path}: could not read as UTF-8 text"]


def test_prohibited_markers_and_dashes_in_paths_are_reported(tmp_path, monkeypatch) -> None:
    repository = tmp_path / "repository"
    marker = "blocked-token"
    marker_digest = hashlib.sha256(marker.encode("utf-8")).hexdigest()
    monkeypatch.setattr(
        sys.modules[__name__],
        "PROHIBITED_MARKER_DIGESTS",
        frozenset({(len(marker), marker_digest)}),
    )
    public_file = repository / "docs" / marker / "bad\u2014name.md"
    public_file.parent.mkdir(parents=True)
    public_file.write_text("plain text\n", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "REPOSITORY_ROOT", repository)
    relative_path = public_file.relative_to(repository)

    offenders = _language_offenders([public_file])

    assert f"{relative_path}: prohibited marker in path" in offenders
    assert f"{relative_path}: prohibited dash in path" in offenders


def test_public_symlink_is_reported(tmp_path, monkeypatch) -> None:
    repository = tmp_path / "repository"
    public_file = repository / "docs" / "linked.md"
    target = tmp_path / "outside.md"
    public_file.parent.mkdir(parents=True)
    target.write_text("plain text\n", encoding="utf-8")
    try:
        public_file.symlink_to(target)
    except OSError:
        pytest.skip("symbolic links are not available")
    monkeypatch.setattr(sys.modules[__name__], "REPOSITORY_ROOT", repository)

    assert _language_offenders([public_file]) == [
        "docs\\linked.md: public file must not be a symlink"
        if sys.platform == "win32"
        else "docs/linked.md: public file must not be a symlink"
    ]


def test_tracked_private_path_checks_are_case_insensitive(monkeypatch) -> None:
    marker = "blocked-token"
    marker_digest = hashlib.sha256(marker.encode("utf-8")).hexdigest()
    monkeypatch.setattr(
        sys.modules[__name__],
        "PROHIBITED_MARKER_DIGESTS",
        frozenset({(len(marker), marker_digest)}),
    )
    paths = [
        "DEV/notes.txt",
        "project_context.md",
        f"docs/{marker}.md",
    ]
    offenders = _tracked_path_offenders(paths)

    assert f"{paths[0]}: unapproved root directory is tracked" in offenders
    assert f"{paths[1]}: unapproved root file is tracked" in offenders
    assert f"{paths[2]}: prohibited marker in tracked path" in offenders


def test_binary_content_reports_markers_and_dashes(monkeypatch) -> None:
    marker = "blocked-token"
    marker_digest = hashlib.sha256(marker.encode("utf-8")).hexdigest()
    monkeypatch.setattr(
        sys.modules[__name__],
        "PROHIBITED_MARKER_DIGESTS",
        frozenset({(len(marker), marker_digest)}),
    )
    content = b"\xff" + marker.upper().encode("ascii") + "\u2014".encode("utf-8")

    assert _binary_content_offenders(content, label="docs/sample.bin") == [
        "docs/sample.bin: prohibited marker in binary content",
        "docs/sample.bin: prohibited dash in binary content",
    ]


def test_annotated_tag_content_reports_bad_metadata(monkeypatch) -> None:
    marker = "blocked-token"
    marker_digest = hashlib.sha256(marker.encode("utf-8")).hexdigest()
    monkeypatch.setattr(
        sys.modules[__name__],
        "PROHIBITED_MARKER_DIGESTS",
        frozenset({(len(marker), marker_digest)}),
    )
    content = (
        "object 0123456789012345678901234567890123456789\n"
        "type commit\n"
        "tag v1.0.0\n"
        "tagger Other Person <other@example.com> 1 +0000\n"
        "\n"
        f"{marker}\u2014message\n"
    ).encode("utf-8")

    assert _tag_content_offenders(content, ref_name="refs/tags/v1.0.0") == [
        "refs/tags/v1.0.0: unexpected annotated tagger",
        "refs/tags/v1.0.0: prohibited marker in annotated tag",
        "refs/tags/v1.0.0: prohibited dash in annotated tag",
    ]


def test_unreferenced_commit_content_reports_bad_metadata(monkeypatch) -> None:
    marker = "blocked-token"
    marker_digest = hashlib.sha256(marker.encode("utf-8")).hexdigest()
    monkeypatch.setattr(
        sys.modules[__name__],
        "PROHIBITED_MARKER_DIGESTS",
        frozenset({(len(marker), marker_digest)}),
    )
    content = (
        "tree 0123456789012345678901234567890123456789\n"
        "author Other Person <other@example.com> 1 +0000\n"
        "committer Other Person <other@example.com> 1 +0000\n"
        "\n"
        f"{marker}\u2014message\n"
    ).encode("utf-8")

    assert _commit_content_offenders(content, object_id="bad-object") == [
        "bad-object: unexpected commit author",
        "bad-object: unexpected commit committer",
        "bad-object: prohibited marker in commit",
        "bad-object: prohibited dash in commit",
    ]
