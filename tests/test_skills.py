"""Tests for skills.py. Every fixture lives in tmp_path."""

from __future__ import annotations

import base64
import hashlib
import mimetypes
import os
import re
from pathlib import Path
from urllib.parse import quote, urlsplit

import pytest
from mcp.shared.exceptions import MCPError
from mcp.types import ListResourcesResult, ReadResourceResult

from mcp_extensions_kit import skills
from mcp_extensions_kit.contracts import INVALID_PARAMS
from mcp_extensions_kit.skills import SkillCatalog

# --- helpers -----------------------------------------------------------------


def skill_md(
    name: str = "demo", description: str = "Does a thing.", extra: str = "", body: str = "# Demo\n"
) -> bytes:
    return f"---\nname: {name}\ndescription: {description}\n{extra}---\n{body}".encode()


def put(root: Path, rel: str, data: bytes | str = b"x") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    return path


def add_skill(root: Path, rel_dir: str, **kw) -> Path:
    name = rel_dir.rsplit("/", 1)[-1]
    return put(root, f"{rel_dir}/SKILL.md", skill_md(kw.pop("name", name), **kw))


def symlink_or_skip(target: Path | str, link: Path, *, directory: bool = False) -> None:
    try:
        link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, link, target_is_directory=directory)
    except (OSError, NotImplementedError, AttributeError):
        pytest.skip("this operating system cannot create symlinks")


def load(root: Path) -> SkillCatalog:
    return SkillCatalog.from_directory(root)


def code(excinfo: pytest.ExceptionInfo[MCPError]) -> int:
    return excinfo.value.code


def all_pages(method, field: str) -> list:
    """Walk every page of `list` or `list_resources` and return the concatenated items."""
    items, cursor = [], None
    for _ in range(1000):
        page = method(cursor)
        items += page[field]
        cursor = page.get("nextCursor")
        if cursor is None:
            return items
    raise AssertionError("pagination never ended")


def sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def rebuild(catalog: SkillCatalog, uri: str) -> bytes:
    contents = catalog.read(uri)["contents"]
    assert len(contents) == 1 and contents[0]["uri"] == uri
    entry = contents[0]
    assert ("text" in entry) != ("blob" in entry)
    if "text" in entry:
        return entry["text"].encode("utf-8")
    return base64.b64decode(entry["blob"], validate=True)


# --- constants fixed by the specification ------------------------------------


def test_spec_limits():
    assert skills.MAX_SKILL_FILES == 512
    assert skills.MAX_SKILL_BYTES == 16 * 1024 * 1024


# --- frontmatter: accepted ---------------------------------------------------


def test_minimal_skill(tmp_path):
    add_skill(tmp_path, "demo")
    cat = load(tmp_path)
    result = cat.list()
    assert result["resultType"] == "complete"
    assert result["ttlMs"] == 0 and result["cacheScope"] == "private"
    (entry,) = result["skills"]
    assert entry["uri"] == "skill://demo/SKILL.md"
    assert entry["frontmatter"] == {"name": "demo", "description": "Does a thing."}
    assert [r["uri"] for r in entry["resources"]] == ["skill://demo/SKILL.md"]
    assert "nextCursor" not in result


def test_all_optional_fields_and_unknown_fields_pass_through(tmp_path):
    extra = (
        "license: Apache-2.0\n"
        "compatibility: Needs git\n"
        "metadata:\n  author: me\n  version: '1.0'\n"
        "allowed-tools: Bash(git:*) Read\n"
        "future-field:\n  nested: [1, 2.5, null, true, text]\n"
    )
    add_skill(tmp_path, "demo", extra=extra)
    fm = load(tmp_path).list()["skills"][0]["frontmatter"]
    assert fm == {
        "name": "demo",
        "description": "Does a thing.",
        "license": "Apache-2.0",
        "compatibility": "Needs git",
        "metadata": {"author": "me", "version": "1.0"},
        "allowed-tools": "Bash(git:*) Read",
        "future-field": {"nested": [1, 2.5, None, True, "text"]},
    }
    assert list(fm)[:2] == ["name", "description"]  # the author's key order is kept


def test_timestamps_stay_strings(tmp_path):
    extra = "created: 2024-01-02\nat: 2024-01-02T03:04:05Z\nmetadata:\n  date: 2024-05-06\n"
    add_skill(tmp_path, "demo", extra=extra)
    fm = load(tmp_path).list()["skills"][0]["frontmatter"]
    assert fm["created"] == "2024-01-02"
    assert fm["at"] == "2024-01-02T03:04:05Z"
    assert fm["metadata"] == {"date": "2024-05-06"}


def test_yaml_loader_is_not_global(tmp_path):
    import yaml

    add_skill(tmp_path, "demo", extra="created: 2024-01-02\n")
    load(tmp_path)
    import datetime

    assert yaml.safe_load("a: 2024-01-02") == {"a": datetime.date(2024, 1, 2)}


def test_values_are_not_trimmed_or_rewritten(tmp_path):
    raw = b'---\nname: demo\ndescription: "  padded  "\nlicense: "x\\ty"\n---\n'
    put(tmp_path, "demo/SKILL.md", raw)
    fm = load(tmp_path).list()["skills"][0]["frontmatter"]
    assert fm["description"] == "  padded  "
    assert fm["license"] == "x\ty"


def test_crlf_frontmatter_is_accepted(tmp_path):
    raw = b"---\r\nname: demo\r\ndescription: Does a thing.\r\n---\r\nbody\r\n"
    put(tmp_path, "demo/SKILL.md", raw)
    cat = load(tmp_path)
    assert cat.list()["skills"][0]["frontmatter"]["description"] == "Does a thing."
    assert rebuild(cat, "skill://demo/SKILL.md") == raw


def test_frontmatter_may_end_the_file_without_newline(tmp_path):
    put(tmp_path, "demo/SKILL.md", b"---\nname: demo\ndescription: d\n---")
    assert load(tmp_path).list()["skills"][0]["frontmatter"]["name"] == "demo"


def test_unicode_name_matches_directory(tmp_path):
    add_skill(tmp_path, "café-2", description="x")
    assert load(tmp_path).list()["skills"][0]["frontmatter"]["name"] == "café-2"


def test_maximum_lengths_are_accepted(tmp_path):
    name = "a" * 64
    extra = "compatibility: " + "c" * 500 + "\n"
    add_skill(tmp_path, name, description="d" * 1024, extra=extra)
    assert load(tmp_path).list()["skills"][0]["frontmatter"]["name"] == name


# --- frontmatter: rejected ---------------------------------------------------


def bad(tmp_path: Path, raw: bytes, *, rel: str = "demo") -> str:
    put(tmp_path, f"{rel}/SKILL.md", raw)
    with pytest.raises(ValueError) as exc:
        load(tmp_path)
    return str(exc.value)


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"# no frontmatter\n",
        b"\n---\nname: demo\ndescription: d\n---\n",  # does not start at byte 0
        b" ---\nname: demo\ndescription: d\n---\n",
        b"---x\nname: demo\ndescription: d\n---\n",
        b"---\nname: demo\ndescription: d\n",  # never closed
        b"---\nname: demo\ndescription: d\n--- \n",  # closing line has trailing space
        b"---\n---\n",  # empty frontmatter
        b"---\n- a\n- b\n---\n",  # not a mapping
        b"---\njust text\n---\n",
        b"---\nname: demo\ndescription: [unclosed\n---\n",
        b"---\nname: demo\ndescription: d\n---\n---\nname: x\n---\n---\n" + b"\xff",  # invalid UTF-8 anywhere
        b"\xef\xbb\xbf---\nname: demo\ndescription: d\n---\n",  # BOM
        b"---\nname: demo\ndescription: d\n\x00\n---\n",
    ],
)
def test_bad_skill_md_is_rejected_with_its_path(tmp_path, raw):
    assert "demo/SKILL.md" in bad(tmp_path, raw)


def test_invalid_utf8_in_body_is_rejected(tmp_path):
    assert "demo/SKILL.md" in bad(tmp_path, b"---\nname: demo\ndescription: d\n---\n\xff\xfe")


@pytest.mark.parametrize(
    "front",
    [
        "name: demo\nname: demo\ndescription: d",  # duplicate key
        "name: demo\ndescription: d\nx: 1\nx: 2",
        "name: demo\ndescription: d\nmetadata:\n  a: b\n  a: c",
        "name: &n demo\ndescription: d",  # anchor
        "name: demo\ndescription: &a d\nlicense: *a",  # alias
        "base: &b {a: 1}\nname: demo\ndescription: d\nother:\n  <<: *b",  # merge key with anchor
        "name: demo\ndescription: d\nother:\n  <<: {a: 1}",  # merge key
        "name: demo\ndescription: d\n1: x",  # non-string key
        "name: demo\ndescription: d\ntrue: x",
        "name: demo\ndescription: d\nnull: x",
        "name: demo\ndescription: d\n? [a, b]\n: x",
        "name: demo\ndescription: d\nx: .nan",
        "name: demo\ndescription: d\nx: .inf",
        "name: demo\ndescription: d\nx: -.inf",
        "name: demo\ndescription: d\nx: !!binary aGk=",
        "name: demo\ndescription: d\nx: !!set {a, b}",
        "name: demo\ndescription: d\nx: !!omap [a: 1]",
        "name: demo\ndescription: d\nx: !!python/object:os.system {}",
        'name: demo\ndescription: d\nx: "\\ud800"',  # lone surrogate cannot be sent as UTF-8
        "name: demo\ndescription: d\nx:\n  y: .nan",
        "name: demo\ndescription: d\nx: [1, .inf]",
    ],
)
def test_unsafe_or_unrepresentable_frontmatter_is_rejected(tmp_path, front):
    assert "demo/SKILL.md" in bad(tmp_path, f"---\n{front}\n---\nbody\n".encode())


def test_deep_nesting_is_rejected_not_crashing(tmp_path):
    deep = "[" * 5000 + "]" * 5000
    assert "demo/SKILL.md" in bad(tmp_path, f"---\nname: demo\ndescription: d\nx: {deep}\n---\n".encode())


@pytest.mark.parametrize(
    "name",
    ["Demo", "-demo", "demo-", "de--mo", "de_mo", "de mo", "a" * 65, "", "démó", "DEMO", "de.mo", "1", "ß"],
)
def test_name_rules(tmp_path, name):
    # "1" and "ß" are valid names and are accepted; the rest must fail.
    valid = name in {"1", "ß"}
    put(tmp_path, f"{name or 'x'}/SKILL.md", f'---\nname: "{name}"\ndescription: d\n---\n')
    if valid:
        assert load(tmp_path).list()["skills"][0]["frontmatter"]["name"] == name
    else:
        with pytest.raises(ValueError):
            load(tmp_path)


@pytest.mark.parametrize("value", ["123", "true", "null", "[a]", "{a: b}", "1.5"])
def test_name_must_be_a_string(tmp_path, value):
    put(tmp_path, "demo/SKILL.md", f"---\nname: {value}\ndescription: d\n---\n")
    with pytest.raises(ValueError):
        load(tmp_path)


def test_name_must_match_directory(tmp_path):
    put(tmp_path, "other/SKILL.md", skill_md("demo"))
    with pytest.raises(ValueError, match="other/SKILL.md"):
        load(tmp_path)


def test_name_match_is_exact_not_normalised(tmp_path):
    import unicodedata

    nfd = unicodedata.normalize("NFD", "café")
    nfc = unicodedata.normalize("NFC", "café")
    assert nfd != nfc
    put(tmp_path, f"{nfd}/SKILL.md", skill_md(nfc))
    with pytest.raises(ValueError):
        load(tmp_path)


@pytest.mark.parametrize(
    "front",
    [
        "name: demo",  # description missing
        "description: d",  # name missing
        "name: demo\ndescription: ''",
        "name: demo\ndescription: '   '",
        "name: demo\ndescription: " + "d" * 1025,
        "name: demo\ndescription: 5",
        "name: demo\ndescription: [a]",
        "name: demo\ndescription: d\nlicense: 5",
        "name: demo\ndescription: d\nlicense: ''",
        "name: demo\ndescription: d\ncompatibility: ''",
        "name: demo\ndescription: d\ncompatibility: " + "c" * 501,
        "name: demo\ndescription: d\ncompatibility: [a]",
        "name: demo\ndescription: d\nmetadata: text",
        "name: demo\ndescription: d\nmetadata: [a]",
        "name: demo\ndescription: d\nmetadata:\n  a: 1",
        "name: demo\ndescription: d\nmetadata:\n  a: [x]",
        "name: demo\ndescription: d\nmetadata:\n  1: x",
        "name: demo\ndescription: d\nallowed-tools: [a, b]",
        "name: demo\ndescription: d\nallowed-tools: 5",
    ],
)
def test_field_rules(tmp_path, front):
    assert "demo/SKILL.md" in bad(tmp_path, f"---\n{front}\n---\n".encode())


# --- file system -------------------------------------------------------------


def test_missing_root_and_non_directory_root(tmp_path):
    with pytest.raises(ValueError):
        load(tmp_path / "nope")
    file = put(tmp_path, "file.txt")
    with pytest.raises(ValueError):
        load(file)


def test_root_may_be_str_or_path(tmp_path):
    add_skill(tmp_path, "demo")
    assert load(tmp_path).list() == SkillCatalog.from_directory(str(tmp_path)).list()


def test_empty_existing_root_gives_empty_catalog(tmp_path):
    cat = load(tmp_path)
    assert cat.list() == {"resultType": "complete", "skills": [], "ttlMs": 0, "cacheScope": "private"}
    assert cat.list_resources()["resources"] == []
    result = ListResourcesResult.model_validate(cat.list_resources())
    assert result.resources == []


def test_skill_md_in_root_is_an_error(tmp_path):
    put(tmp_path, "SKILL.md", skill_md("demo"))
    with pytest.raises(ValueError, match="SKILL.md"):
        load(tmp_path)


def test_symlinked_root_is_rejected(tmp_path):
    real = tmp_path / "real"
    add_skill(real, "demo")
    link = tmp_path / "link"
    symlink_or_skip(real, link, directory=True)
    with pytest.raises(ValueError, match="symbolic links are not allowed"):
        load(link)


def test_symlinked_file_is_rejected_even_inside_the_root(tmp_path):
    add_skill(tmp_path, "demo")
    put(tmp_path, "demo/real.txt", "real")
    symlink_or_skip("real.txt", tmp_path / "demo" / "link.txt")
    with pytest.raises(ValueError, match="demo/link.txt"):
        load(tmp_path)


def test_symlinked_directory_is_rejected_even_inside_the_root(tmp_path):
    add_skill(tmp_path, "demo")
    put(tmp_path, "demo/real/a.txt")
    symlink_or_skip("real", tmp_path / "demo" / "linkdir", directory=True)
    with pytest.raises(ValueError, match="demo/linkdir"):
        load(tmp_path)


def test_symlink_outside_any_skill_is_rejected(tmp_path):
    add_skill(tmp_path, "demo")
    put(tmp_path, "notes/a.txt")
    symlink_or_skip("a.txt", tmp_path / "notes" / "b.txt")
    with pytest.raises(ValueError, match="notes/b.txt"):
        load(tmp_path)


def test_symlinked_skill_md_and_broken_symlink_are_rejected(tmp_path):
    put(tmp_path, "real/SKILL.md", skill_md("real"))
    symlink_or_skip("../real/SKILL.md", tmp_path / "demo" / "SKILL.md")
    with pytest.raises(ValueError, match="demo/SKILL.md"):
        load(tmp_path)
    (tmp_path / "demo" / "SKILL.md").unlink()
    add_skill(tmp_path, "demo")
    symlink_or_skip("missing", tmp_path / "demo" / "broken")
    with pytest.raises(ValueError, match="demo/broken"):
        load(tmp_path)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="this operating system has no named pipes")
def test_non_regular_file_is_rejected_without_blocking(tmp_path):
    add_skill(tmp_path, "demo")
    os.mkfifo(tmp_path / "demo" / "pipe")
    with pytest.raises(ValueError, match="demo/pipe"):
        load(tmp_path)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="this operating system has no named pipes")
def test_non_regular_file_outside_skills_is_rejected(tmp_path):
    os.mkfifo(tmp_path / "pipe")
    with pytest.raises(ValueError, match="pipe"):
        load(tmp_path)


def test_skill_md_that_is_a_directory_is_rejected(tmp_path):
    (tmp_path / "demo" / "SKILL.md").mkdir(parents=True)
    with pytest.raises(ValueError, match="demo/SKILL.md"):
        load(tmp_path)


def test_file_name_must_be_exactly_skill_md(tmp_path):
    put(tmp_path, "lower/skill.md", skill_md("lower"))
    put(tmp_path, "mixed/Skill.md", skill_md("mixed"))
    cat = load(tmp_path)
    assert cat.list()["skills"] == []
    assert cat.list_resources()["resources"] == []
    with pytest.raises(MCPError):
        cat.read("skill://lower/skill.md")


def test_lowercase_skill_md_next_to_the_real_one_is_a_plain_file(tmp_path):
    add_skill(tmp_path, "demo")
    put(tmp_path, "demo/notes/skill.md", "plain")
    cat = load(tmp_path)
    assert [s["uri"] for s in cat.list()["skills"]] == ["skill://demo/SKILL.md"]
    assert rebuild(cat, "skill://demo/notes/skill.md") == b"plain"


def test_files_outside_skills_are_not_served(tmp_path):
    add_skill(tmp_path, "demo")
    put(tmp_path, "README.md", "root readme")
    put(tmp_path, "docs/guide.md", "guide")
    put(tmp_path, "group/loose/file.txt", "loose")
    cat = load(tmp_path)
    assert [r["uri"] for r in cat.list_resources()["resources"]] == ["skill://demo/SKILL.md"]
    for uri in ("skill://README.md", "skill://docs/guide.md", "skill://group/loose/file.txt"):
        with pytest.raises(MCPError) as exc:
            cat.read(uri)
        assert code(exc) == INVALID_PARAMS


def test_unreadable_files_outside_skills_are_never_opened(tmp_path, monkeypatch):
    add_skill(tmp_path, "demo")
    put(tmp_path, "docs/guide.md", "guide")
    opened = []
    real = os.open

    def spy(path, flags, *a, **kw):
        opened.append(path)
        return real(path, flags, *a, **kw)

    monkeypatch.setattr(os, "open", spy)
    load(tmp_path)
    assert "guide.md" not in opened


def test_ds_store_is_skipped_but_other_hidden_files_are_served(tmp_path):
    add_skill(tmp_path, "demo")
    put(tmp_path, "demo/.DS_Store", b"\x00junk")
    put(tmp_path, "demo/sub/.DS_Store", b"\x00junk")
    put(tmp_path, "demo/.hidden", "h")
    cat = load(tmp_path)
    uris = [r["uri"] for r in cat.list()["skills"][0]["resources"]]
    assert "skill://demo/.hidden" in uris
    assert not any(u.endswith(".DS_Store") for u in uris)
    with pytest.raises(MCPError):
        cat.read("skill://demo/.DS_Store")


def test_ds_store_symlink_is_still_rejected(tmp_path):
    add_skill(tmp_path, "demo")
    symlink_or_skip("SKILL.md", tmp_path / "demo" / ".DS_Store")
    with pytest.raises(ValueError):
        load(tmp_path)


def test_nested_skills_and_manifests(tmp_path):
    add_skill(tmp_path, "outer")
    put(tmp_path, "outer/refs/a.md", "a")
    add_skill(tmp_path, "outer/inner")
    put(tmp_path, "outer/inner/data.txt", "d")
    add_skill(tmp_path, "team/billing/refunds")
    cat = load(tmp_path)
    by_uri = {s["uri"]: s for s in cat.list()["skills"]}
    assert sorted(by_uri) == [
        "skill://outer/SKILL.md",
        "skill://outer/inner/SKILL.md",
        "skill://team/billing/refunds/SKILL.md",
    ]
    outer = [r["uri"] for r in by_uri["skill://outer/SKILL.md"]["resources"]]
    inner = [r["uri"] for r in by_uri["skill://outer/inner/SKILL.md"]["resources"]]
    assert outer[0] == "skill://outer/SKILL.md"
    assert sorted(outer) == sorted(
        [
            "skill://outer/SKILL.md",
            "skill://outer/refs/a.md",
            "skill://outer/inner/SKILL.md",
            "skill://outer/inner/data.txt",
        ]
    )
    assert inner == ["skill://outer/inner/SKILL.md", "skill://outer/inner/data.txt"]
    # The same file has the same digest in both manifests, and every file is listed once.
    digests = {r["uri"]: r["digest"] for r in by_uri["skill://outer/SKILL.md"]["resources"]}
    for r in by_uri["skill://outer/inner/SKILL.md"]["resources"]:
        assert digests[r["uri"]] == r["digest"]
    listed = [r["uri"] for r in cat.list_resources()["resources"]]
    assert len(listed) == len(set(listed)) == 5
    assert by_uri["skill://team/billing/refunds/SKILL.md"]["frontmatter"]["name"] == "refunds"


def test_nested_skill_name_must_match_its_own_directory(tmp_path):
    add_skill(tmp_path, "outer")
    put(tmp_path, "outer/inner/SKILL.md", skill_md("not-inner"))
    with pytest.raises(ValueError, match="outer/inner/SKILL.md"):
        load(tmp_path)


def test_manifest_order_is_deterministic_and_skill_md_first(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for root, order in ((a, ["z.txt", "b/x.txt", "a.txt"]), (b, ["a.txt", "z.txt", "b/x.txt"])):
        add_skill(root, "demo")
        for rel in order:
            put(root, f"demo/{rel}", rel)
    la, lb = load(a).list(), load(b).list()
    assert la == lb
    uris = [r["uri"] for r in la["skills"][0]["resources"]]
    assert uris[0] == "skill://demo/SKILL.md"
    assert uris[1:] == sorted(uris[1:])


def test_digest_and_size_format(tmp_path):
    add_skill(tmp_path, "demo")
    put(tmp_path, "demo/a.bin", b"\x00\x01\x02")
    for r in load(tmp_path).list()["skills"][0]["resources"]:
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", r["digest"])
        assert isinstance(r["size"], int) and not isinstance(r["size"], bool)
        assert set(r) == {"uri", "digest", "size"}


def test_catalog_is_a_snapshot_taken_at_load(tmp_path):
    path = put(tmp_path, "demo/SKILL.md", skill_md("demo"))
    put(tmp_path, "demo/a.txt", "before")
    cat = load(tmp_path)
    before = cat.list()
    (tmp_path / "demo" / "a.txt").write_text("after")
    path.write_bytes(skill_md("demo", description="changed"))
    assert cat.list() == before
    assert rebuild(cat, "skill://demo/a.txt") == b"before"


# --- limits ------------------------------------------------------------------


def test_file_count_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "MAX_SKILL_FILES", 3)
    add_skill(tmp_path, "ok")
    put(tmp_path, "ok/a", "1")
    put(tmp_path, "ok/b", "2")
    load(tmp_path)  # exactly at the limit
    put(tmp_path, "ok/c", "3")
    with pytest.raises(ValueError, match="ok"):
        load(tmp_path)


def test_file_count_limit_counts_nested_skill_files_for_the_outer_skill(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "MAX_SKILL_FILES", 3)
    add_skill(tmp_path, "outer")
    add_skill(tmp_path, "outer/inner")
    put(tmp_path, "outer/inner/a", "1")
    load(tmp_path)
    put(tmp_path, "outer/inner/b", "2")
    with pytest.raises(ValueError, match="outer"):
        load(tmp_path)


def test_real_file_count_limit(tmp_path):
    add_skill(tmp_path, "demo")
    for i in range(skills.MAX_SKILL_FILES - 1):
        put(tmp_path, f"demo/f{i:04}", "x")
    assert len(load(tmp_path).list()["skills"][0]["resources"]) == skills.MAX_SKILL_FILES
    put(tmp_path, "demo/one-more", "x")
    with pytest.raises(ValueError, match="demo"):
        load(tmp_path)


def test_total_size_limit_counts_every_file(tmp_path, monkeypatch):
    add_skill(tmp_path, "demo")
    skill_size = len(skill_md("demo"))
    monkeypatch.setattr(skills, "MAX_SKILL_BYTES", skill_size + 10)
    put(tmp_path, "demo/a", b"x" * 10)
    load(tmp_path)  # exactly at the limit
    put(tmp_path, "demo/b", b"y")
    with pytest.raises(ValueError, match="demo"):
        load(tmp_path)


def test_huge_file_is_rejected_before_it_is_read(tmp_path, monkeypatch):
    add_skill(tmp_path, "demo")
    with open(tmp_path / "demo" / "huge.bin", "wb") as f:
        f.truncate(skills.MAX_SKILL_BYTES + 1)  # sparse: costs no disk space

    real_read = skills._read_limited

    def guarded(fd, limit):
        if os.fstat(fd).st_size > limit:
            raise AssertionError("the huge file was read")
        return real_read(fd, limit)

    monkeypatch.setattr(skills, "_read_limited", guarded)
    with pytest.raises(ValueError, match="demo"):
        load(tmp_path)


def test_size_limit_is_enforced_again_on_the_bytes_read(tmp_path):
    path = put(tmp_path, "grown.bin", b"x" * 11)
    fd = os.open(path, os.O_RDONLY)
    try:
        with pytest.raises(ValueError):
            skills._read_limited(fd, 10)
    finally:
        os.close(fd)
    fd = os.open(path, os.O_RDONLY)
    try:
        assert skills._read_limited(fd, 11) == b"x" * 11
    finally:
        os.close(fd)


def test_growth_after_the_stat_is_caught(tmp_path, monkeypatch):
    add_skill(tmp_path, "demo")
    skill_size = len(skill_md("demo"))
    put(tmp_path, "demo/a.txt", b"12345")
    monkeypatch.setattr(skills, "MAX_SKILL_BYTES", skill_size + 5)
    real_open, grown = os.open, []

    def growing(path, flags, *a, **kw):
        if path == "a.txt" and not grown:
            grown.append(1)
            with open(tmp_path / "demo" / "a.txt", "ab") as f:
                f.write(b"678")
        return real_open(path, flags, *a, **kw)

    monkeypatch.setattr(os, "open", growing)
    with pytest.raises(ValueError, match="demo"):
        load(tmp_path)


# --- race safety -------------------------------------------------------------


def test_each_file_is_read_exactly_once(tmp_path, monkeypatch):
    add_skill(tmp_path, "demo")
    put(tmp_path, "demo/a.txt", "a")
    put(tmp_path, "demo/sub/b.txt", "b")
    add_skill(tmp_path, "demo/inner")
    opened: list[str] = []
    real = os.open

    def spy(path, flags, *a, **kw):
        if kw.get("dir_fd") is not None and not flags & getattr(os, "O_DIRECTORY", 0):
            opened.append(str(path))
        return real(path, flags, *a, **kw)

    monkeypatch.setattr(os, "open", spy)
    load(tmp_path)
    assert sorted(opened) == sorted(["SKILL.md", "a.txt", "b.txt", "SKILL.md"])


def test_file_swapped_for_symlink_after_the_check_fails(tmp_path, monkeypatch):
    add_skill(tmp_path, "demo")
    put(tmp_path, "demo/a.txt", "a")
    secret = put(tmp_path, "secret.txt", "secret")
    real = os.open

    def swap(path, flags, *a, **kw):
        if path == "a.txt":
            target = tmp_path / "demo" / "a.txt"
            target.unlink()
            symlink_or_skip(secret, target)
        return real(path, flags, *a, **kw)

    monkeypatch.setattr(os, "open", swap)
    with pytest.raises(ValueError, match="demo/a.txt"):
        load(tmp_path)


def test_file_replaced_by_another_file_after_the_check_fails(tmp_path, monkeypatch):
    add_skill(tmp_path, "demo")
    put(tmp_path, "demo/a.txt", "a")
    real = os.open

    def swap(path, flags, *a, **kw):
        if path == "a.txt":
            other = put(tmp_path, "demo/other.tmp", "evil")
            os.replace(other, tmp_path / "demo" / "a.txt")
        return real(path, flags, *a, **kw)

    monkeypatch.setattr(os, "open", swap)
    with pytest.raises(ValueError, match="demo/a.txt"):
        load(tmp_path)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="this operating system has no named pipes")
def test_file_swapped_for_a_pipe_fails_without_blocking(tmp_path, monkeypatch):
    add_skill(tmp_path, "demo")
    put(tmp_path, "demo/a.txt", "a")
    real = os.open

    def swap(path, flags, *a, **kw):
        if path == "a.txt":
            (tmp_path / "demo" / "a.txt").unlink()
            os.mkfifo(tmp_path / "demo" / "a.txt")
        return real(path, flags, *a, **kw)

    monkeypatch.setattr(os, "open", swap)
    with pytest.raises(ValueError, match="demo/a.txt"):
        load(tmp_path)


def test_directory_swapped_for_symlink_after_the_check_fails(tmp_path, monkeypatch):
    root = tmp_path / "root"
    add_skill(root, "demo")
    put(root, "demo/sub/a.txt", "a")
    put(tmp_path, "outside/a.txt", "outside")
    real = os.open

    def swap(path, flags, *a, **kw):
        if path == "sub" and flags & getattr(os, "O_DIRECTORY", 0):
            for child in (root / "demo" / "sub").iterdir():
                child.unlink()
            (root / "demo" / "sub").rmdir()
            symlink_or_skip(tmp_path / "outside", root / "demo" / "sub", directory=True)
        return real(path, flags, *a, **kw)

    monkeypatch.setattr(os, "open", swap)
    with pytest.raises(ValueError, match="demo/sub"):
        load(root)


# --- URIs --------------------------------------------------------------------


def test_uri_segments_are_percent_encoded(tmp_path):
    add_skill(tmp_path, "my team/ünï-x#1/demo")
    put(tmp_path, "my team/ünï-x#1/demo/we ird#na?me%41.md", "w")
    put(tmp_path, "my team/ünï-x#1/demo/dir with space/日本語.txt", "j")
    cat = load(tmp_path)
    base = "skill://" + "/".join(quote(p, safe="") for p in ("my team", "ünï-x#1", "demo"))
    uris = [r["uri"] for r in cat.list()["skills"][0]["resources"]]
    assert sorted(uris) == sorted(
        [
            f"{base}/SKILL.md",
            f"{base}/" + quote("we ird#na?me%41.md", safe=""),
            f"{base}/dir%20with%20space/" + quote("日本語.txt", safe=""),
        ]
    )
    assert cat.list()["skills"][0]["uri"] == f"{base}/SKILL.md"
    for uri in uris:
        parts = urlsplit(uri)
        assert parts.fragment == "" and parts.query == ""
        assert parts.scheme == "skill"
        assert rebuild(cat, uri)
    # The decoded name does not collide with the encoded one.
    put(tmp_path, "my team/ünï-x#1/demo/we ird#na?me%2541.md", "other")
    assert len(load(tmp_path).list()["skills"][0]["resources"]) == 4


@pytest.mark.parametrize(
    "uri",
    [
        "",
        "skill://demo",
        "skill://demo/",
        "skill://demo/SKILL.md/",
        "skill://demo//SKILL.md",
        "skill:///demo/SKILL.md",
        "skill://demo/./SKILL.md",
        "skill://demo/a/../SKILL.md",
        "skill://demo/../demo/SKILL.md",
        "skill://demo/%2e%2e/demo/SKILL.md",
        "skill://demo/%2E/SKILL.md",
        "skill://demo/a%2f..%2fSKILL.md",
        "skill://demo/a%2F..%2FSKILL.md",
        "skill://demo/%53KILL.md",
        "skill://DEMO/SKILL.md",
        "skill://demo/skill.md",
        "SKILL://demo/SKILL.md",
        "skill://demo/SKILL.md?x=1",
        "skill://demo/SKILL.md#frag",
        "skill://demo/a.txt ",
        " skill://demo/a.txt",
        "skill://demo/a.txt\x00",
        "file:///etc/passwd",
        "/etc/passwd",
        "../../etc/passwd",
        "skill://demo/we ird.md",  # the unencoded form of a served name
    ],
)
def test_lookup_is_exact_match_only(tmp_path, uri):
    add_skill(tmp_path, "demo")
    put(tmp_path, "demo/a.txt", "a")
    put(tmp_path, "demo/we ird.md", "w")
    cat = load(tmp_path)
    with pytest.raises(MCPError) as exc:
        cat.read(uri)
    assert code(exc) == INVALID_PARAMS
    with pytest.raises(MCPError) as exc:
        cat.get(uri)
    assert code(exc) == INVALID_PARAMS


@pytest.mark.parametrize("value", [None, 5, b"skill://demo/SKILL.md", ["skill://demo/SKILL.md"]])
def test_non_string_uri_is_invalid_params(tmp_path, value):
    add_skill(tmp_path, "demo")
    cat = load(tmp_path)
    for method in (cat.read, cat.get):
        with pytest.raises(MCPError) as exc:
            method(value)
        assert code(exc) == INVALID_PARAMS


def test_lookup_never_touches_the_file_system(tmp_path, monkeypatch):
    add_skill(tmp_path, "demo")
    put(tmp_path, "secret.txt", "secret")
    cat = load(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("file system access")

    for name in ("open", "stat", "lstat", "listdir", "scandir"):
        monkeypatch.setattr(os, name, forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(Path, "read_bytes", forbidden)
    for uri in ("skill://demo/../secret.txt", "skill://demo/%2e%2e/secret.txt", "skill://secret.txt"):
        with pytest.raises(MCPError):
            cat.read(uri)
    assert cat.read("skill://demo/SKILL.md")["contents"][0]["uri"] == "skill://demo/SKILL.md"


def test_get_accepts_only_the_skill_md_uri(tmp_path):
    add_skill(tmp_path, "demo")
    put(tmp_path, "demo/a.txt", "a")
    cat = load(tmp_path)
    got = cat.get("skill://demo/SKILL.md")
    assert got["resultType"] == "complete" and got["ttlMs"] == 0 and got["cacheScope"] == "private"
    assert got["skill"] == cat.list()["skills"][0]
    assert "nextCursor" not in got
    for uri in ("skill://demo/a.txt", "skill://demo", "skill://nope/SKILL.md"):
        with pytest.raises(MCPError) as exc:
            cat.get(uri)
        assert code(exc) == INVALID_PARAMS


def test_uri_collision_is_rejected(tmp_path, monkeypatch):
    add_skill(tmp_path, "demo")
    put(tmp_path, "demo/x1", "1")
    put(tmp_path, "demo/x2", "2")
    real = skills._encode_segment
    monkeypatch.setattr(skills, "_encode_segment", lambda seg: "same" if seg in ("x1", "x2") else real(seg))
    with pytest.raises(ValueError, match="collide"):
        load(tmp_path)


# --- pagination --------------------------------------------------------------


def make_many(root: Path, count: int, files_each: int = 1) -> None:
    for i in range(count):
        add_skill(root, f"skill-{i:02}")
        for j in range(files_each - 1):
            put(root, f"skill-{i:02}/f{j}.txt", f"{i}-{j}")


def test_list_paginates(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "PAGE_SIZE", 2)
    make_many(tmp_path, 5)
    cat = load(tmp_path)
    first = cat.list()
    assert [s["frontmatter"]["name"] for s in first["skills"]] == ["skill-00", "skill-01"]
    assert isinstance(first["nextCursor"], str) and first["nextCursor"]
    second = cat.list(first["nextCursor"])
    third = cat.list(second["nextCursor"])
    assert [s["frontmatter"]["name"] for s in second["skills"]] == ["skill-02", "skill-03"]
    assert [s["frontmatter"]["name"] for s in third["skills"]] == ["skill-04"]
    assert "nextCursor" not in third
    for page in (first, second, third):
        assert page["resultType"] == "complete" and page["ttlMs"] == 0 and page["cacheScope"] == "private"
    names = [s["frontmatter"]["name"] for s in all_pages(cat.list, "skills")]
    assert names == [f"skill-{i:02}" for i in range(5)]


def test_exact_multiple_of_page_size_has_no_empty_last_page(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "PAGE_SIZE", 2)
    make_many(tmp_path, 4)
    cat = load(tmp_path)
    second = cat.list(cat.list()["nextCursor"])
    assert len(second["skills"]) == 2 and "nextCursor" not in second


def test_a_skill_is_never_split_across_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "PAGE_SIZE", 1)
    make_many(tmp_path, 3, files_each=4)
    cat = load(tmp_path)
    for skill in all_pages(cat.list, "skills"):
        assert len(skill["resources"]) == 4


def test_list_resources_paginates_and_lists_each_file_once(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "PAGE_SIZE", 3)
    add_skill(tmp_path, "outer")
    put(tmp_path, "outer/a.txt")
    add_skill(tmp_path, "outer/inner")
    put(tmp_path, "outer/inner/b.txt")
    make_many(tmp_path, 3, files_each=2)
    cat = load(tmp_path)
    first = cat.list_resources()
    assert len(first["resources"]) == 3 and "nextCursor" in first
    uris = [r["uri"] for r in all_pages(cat.list_resources, "resources")]
    assert len(uris) == len(set(uris)) == 10
    assert uris == sorted(uris)
    from_manifests = {r["uri"] for s in all_pages(cat.list, "skills") for r in s["resources"]}
    assert set(uris) == from_manifests


def test_page_size_changes_do_not_break_a_cursor(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "PAGE_SIZE", 2)
    make_many(tmp_path, 5)
    cat = load(tmp_path)
    cursor = cat.list()["nextCursor"]
    monkeypatch.setattr(skills, "PAGE_SIZE", 10)
    names = [s["frontmatter"]["name"] for s in cat.list(cursor)["skills"]]
    assert names == ["skill-02", "skill-03", "skill-04"]


def test_same_content_gives_interchangeable_cursors(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "PAGE_SIZE", 2)
    make_many(tmp_path, 5)
    cursor = load(tmp_path).list()["nextCursor"]
    assert load(tmp_path).list(cursor)["skills"]  # e.g. after a server restart


@pytest.mark.parametrize("cursor", ["", " ", "garbage", "!!!", "AAAA", "e30", "x" * 10_000, "\x00", "ünï"])
def test_bad_cursors_are_invalid_params(tmp_path, cursor):
    make_many(tmp_path, 3)
    cat = load(tmp_path)
    for method in (cat.list, cat.list_resources):
        with pytest.raises(MCPError) as exc:
            method(cursor)
        assert code(exc) == INVALID_PARAMS


@pytest.mark.parametrize("cursor", [0, 1, b"abc", ["a"], {"a": 1}, False])
def test_non_string_cursors_are_invalid_params(tmp_path, cursor):
    make_many(tmp_path, 3)
    cat = load(tmp_path)
    for method in (cat.list, cat.list_resources):
        with pytest.raises(MCPError) as exc:
            method(cursor)
        assert code(exc) == INVALID_PARAMS


def test_cursor_from_another_method_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "PAGE_SIZE", 1)
    make_many(tmp_path, 3)
    cat = load(tmp_path)
    list_cursor = cat.list()["nextCursor"]
    resources_cursor = cat.list_resources()["nextCursor"]
    for method, cursor in ((cat.list_resources, list_cursor), (cat.list, resources_cursor)):
        with pytest.raises(MCPError) as exc:
            method(cursor)
        assert code(exc) == INVALID_PARAMS


def test_cursor_from_another_catalog_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "PAGE_SIZE", 1)
    one, two = tmp_path / "one", tmp_path / "two"
    make_many(one, 3)
    make_many(two, 3)
    put(two, "skill-00/extra.txt", "changed")
    cursor_one = load(one).list()["nextCursor"]
    cat_two = load(two)
    with pytest.raises(MCPError) as exc:
        cat_two.list(cursor_one)
    assert code(exc) == INVALID_PARAMS
    cursor_resources = load(one).list_resources()["nextCursor"]
    with pytest.raises(MCPError) as exc:
        cat_two.list_resources(cursor_resources)
    assert code(exc) == INVALID_PARAMS


def test_cursor_for_an_empty_catalog_or_past_the_end_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "PAGE_SIZE", 1)
    make_many(tmp_path / "full", 2)
    full = load(tmp_path / "full")
    cursor = full.list()["nextCursor"]
    (tmp_path / "empty").mkdir()
    with pytest.raises(MCPError) as exc:
        load(tmp_path / "empty").list(cursor)
    assert code(exc) == INVALID_PARAMS


def test_tampered_cursor_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "PAGE_SIZE", 1)
    make_many(tmp_path, 3)
    cat = load(tmp_path)
    cursor = cat.list()["nextCursor"]
    for bad_cursor in (cursor[:-2], cursor + "A", cursor + "=", cursor[::-1], cursor.swapcase()):
        with pytest.raises(MCPError) as exc:
            cat.list(bad_cursor)
        assert code(exc) == INVALID_PARAMS


# --- list_resources and mime types -------------------------------------------


def test_list_resources_shape_and_sdk_validation(tmp_path):
    add_skill(tmp_path, "demo", description="Demo desc")
    put(tmp_path, "demo/references/guide.md", "g")
    put(tmp_path, "demo/data.bin", b"\x00\xff")
    cat = load(tmp_path)
    raw = cat.list_resources()
    result = ListResourcesResult.model_validate(raw)
    assert result.next_cursor is None
    by_uri = {r["uri"]: r for r in raw["resources"]}
    assert raw["resultType"] == "complete" and raw["ttlMs"] == 0 and raw["cacheScope"] == "private"
    skill = by_uri["skill://demo/SKILL.md"]
    assert skill == {
        "uri": "skill://demo/SKILL.md",
        "name": "demo",
        "description": "Demo desc",
        "mimeType": "text/markdown",
        "size": len(skill_md("demo", description="Demo desc")),
    }
    assert by_uri["skill://demo/references/guide.md"] == {
        "uri": "skill://demo/references/guide.md",
        "name": "guide.md",
        "mimeType": "text/markdown",
        "size": 1,
    }
    assert by_uri["skill://demo/data.bin"]["mimeType"] == "application/octet-stream"
    assert by_uri["skill://demo/data.bin"]["size"] == 2


def test_nested_skill_md_uses_its_own_frontmatter(tmp_path):
    add_skill(tmp_path, "outer", description="outer desc")
    add_skill(tmp_path, "outer/inner", description="inner desc")
    by_uri = {r["uri"]: r for r in load(tmp_path).list_resources()["resources"]}
    assert by_uri["skill://outer/inner/SKILL.md"]["name"] == "inner"
    assert by_uri["skill://outer/inner/SKILL.md"]["description"] == "inner desc"
    assert by_uri["skill://outer/SKILL.md"]["description"] == "outer desc"


@pytest.mark.parametrize(
    ("name", "data", "mime"),
    [
        ("a.md", b"x", "text/markdown"),
        ("A.MD", b"x", "text/markdown"),
        ("a.txt", b"x", "text/plain"),
        ("a.json", b"{}", "application/json"),
        ("a.yaml", b"a: 1", "application/yaml"),
        ("a.yml", b"a: 1", "application/yaml"),
        ("a.py", b"print(1)", "text/x-python"),
        ("a.js", b"1", "text/javascript"),
        ("a.ts", b"1", "text/typescript"),
        ("a.sh", b"1", "text/x-shellscript"),
        ("a.html", b"1", "text/html"),
        ("a.css", b"1", "text/css"),
        ("a.csv", b"1", "text/csv"),
        ("a.xml", b"1", "application/xml"),
        ("a.toml", b"1", "application/toml"),
        ("a.png", b"\x89PNG", "image/png"),
        ("a.jpg", b"\xff\xd8", "image/jpeg"),
        ("a.jpeg", b"\xff\xd8", "image/jpeg"),
        ("a.gif", b"GIF", "image/gif"),
        ("a.webp", b"RIFF", "image/webp"),
        ("a.svg", b"<svg/>", "image/svg+xml"),
        ("a.pdf", b"%PDF", "application/pdf"),
        ("a.zip", b"PK", "application/zip"),
        ("Makefile", b"all:\n", "text/plain"),
        ("a.unknownext", b"hello", "text/plain"),
        ("a.unknownext", b"\x00\x01", "application/octet-stream"),
        ("noext", b"\xff\xfe\xfd", "application/octet-stream"),
        ("empty.unknownext", b"", "text/plain"),
    ],
)
def test_mime_types_come_from_a_fixed_table(tmp_path, monkeypatch, name, data, mime):
    def forbidden(*args, **kwargs):
        raise AssertionError("the operating system's mime table was used")

    for attr in ("guess_type", "guess_extension", "guess_all_extensions", "init"):
        monkeypatch.setattr(mimetypes, attr, forbidden)
    add_skill(tmp_path, "demo")
    put(tmp_path, f"demo/{name}", data)
    by_uri = {r["uri"]: r for r in load(tmp_path).list_resources()["resources"]}
    assert by_uri[f"skill://demo/{name}"]["mimeType"] == mime
    content = load(tmp_path).read(f"skill://demo/{name}")["contents"][0]
    assert content["mimeType"] == mime


def test_only_the_suffix_decides_not_the_whole_name(tmp_path):
    add_skill(tmp_path, "demo")
    put(tmp_path, "demo/archive.tar.gz", b"\x1f\x8b")
    put(tmp_path, "demo/.md", "dot")
    by_uri = {r["uri"]: r for r in load(tmp_path).list_resources()["resources"]}
    assert by_uri["skill://demo/archive.tar.gz"]["mimeType"] == "application/octet-stream"
    assert by_uri["skill://demo/.md"]["mimeType"] == "text/plain"


# --- read --------------------------------------------------------------------


SAMPLES = {
    "text.txt": b"hello\nworld\n",
    "crlf.txt": b"line1\r\nline2\r\n\r\n",
    "lone-cr.txt": b"a\rb\r",
    "binary.bin": bytes(range(256)),
    "nul.txt": b"before\x00after",
    "empty.txt": b"",
    "bom.txt": b"\xef\xbb\xbfwith bom",
    "unicode.md": "héllo wörld 日本語 \U0001f600\n".encode(),
    "bad-utf8.txt": b"ok \xff\xfe bad",
    "line-sep.txt": "a b\x85c\n".encode(),
}


def build_samples(root: Path) -> None:
    put(root, "demo/SKILL.md", b"---\r\nname: demo\r\ndescription: crlf skill\r\n---\r\n# Title\r\n")
    for name, data in SAMPLES.items():
        put(root, f"demo/files/{name}", data)


def test_read_shape_and_text_or_blob_choice(tmp_path):
    build_samples(tmp_path)
    cat = load(tmp_path)
    for name, data in SAMPLES.items():
        raw = cat.read(f"skill://demo/files/{name}")
        assert raw["resultType"] == "complete" and raw["ttlMs"] == 0 and raw["cacheScope"] == "private"
        (entry,) = raw["contents"]
        assert entry["uri"] == f"skill://demo/files/{name}"
        is_text = b"\x00" not in data
        if is_text:
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:
                is_text = False
        assert ("text" in entry) == is_text, name
        assert ("blob" in entry) == (not is_text), name
        ReadResourceResult.model_validate(raw)


def test_read_reproduces_exact_bytes(tmp_path):
    build_samples(tmp_path)
    cat = load(tmp_path)
    for name, data in SAMPLES.items():
        assert rebuild(cat, f"skill://demo/files/{name}") == data, name
    assert rebuild(cat, "skill://demo/SKILL.md") == (tmp_path / "demo" / "SKILL.md").read_bytes()


def test_empty_file_reads_as_empty_text(tmp_path):
    build_samples(tmp_path)
    (entry,) = load(tmp_path).read("skill://demo/files/empty.txt")["contents"]
    assert entry["text"] == ""
    assert "blob" not in entry


def test_bom_in_supporting_file_is_kept(tmp_path):
    build_samples(tmp_path)
    (entry,) = load(tmp_path).read("skill://demo/files/bom.txt")["contents"]
    assert entry["text"].startswith("﻿")


def test_blob_is_standard_base64(tmp_path):
    build_samples(tmp_path)
    (entry,) = load(tmp_path).read("skill://demo/files/binary.bin")["contents"]
    assert entry["blob"] == base64.b64encode(SAMPLES["binary.bin"]).decode("ascii")


# --- copies ------------------------------------------------------------------


def test_returned_dicts_are_copies(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "PAGE_SIZE", 1)
    add_skill(tmp_path, "demo", extra="metadata:\n  a: b\nlist: [1, 2]\n")
    put(tmp_path, "demo/a.txt", "a")
    add_skill(tmp_path, "other")
    cat = load(tmp_path)
    snapshots = {
        "list": cat.list(),
        "get": cat.get("skill://demo/SKILL.md"),
        "list_resources": cat.list_resources(),
        "read": cat.read("skill://demo/a.txt"),
    }

    def vandalise(value):
        if isinstance(value, dict):
            for key in list(value):
                vandalise(value[key])
            value["evil"] = 1
            for key in list(value):
                if key != "evil":
                    del value[key]
        elif isinstance(value, list):
            for item in value:
                vandalise(item)
            value.clear()

    for result in (
        cat.list(),
        cat.get("skill://demo/SKILL.md"),
        cat.list_resources(),
        cat.read("skill://demo/a.txt"),
    ):
        vandalise(result)
    assert cat.list() == snapshots["list"]
    assert cat.get("skill://demo/SKILL.md") == snapshots["get"]
    assert cat.list_resources() == snapshots["list_resources"]
    assert cat.read("skill://demo/a.txt") == snapshots["read"]
    # Nothing is shared between two results either.
    assert cat.list()["skills"][0]["frontmatter"] is not cat.list()["skills"][0]["frontmatter"]
    assert cat.get("skill://demo/SKILL.md")["skill"]["resources"] is not cat.list()["skills"][0]["resources"]


# --- end to end --------------------------------------------------------------


def test_end_to_end_manifest_matches_every_served_byte(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "PAGE_SIZE", 2)
    build_samples(tmp_path)
    put(tmp_path, "demo/nested-skill/ignored.txt", "belongs to demo")
    add_skill(tmp_path, "demo/nested-skill")
    put(tmp_path, "team/other/SKILL.md", skill_md("other"))
    put(tmp_path, "team/other/assets/logo.png", b"\x89PNG\r\n\x1a\n\x00\x00")
    put(tmp_path, "team/zeta/SKILL.md", skill_md("zeta", description="Zeta"))
    put(tmp_path, "unrelated.txt", "not served")
    cat = load(tmp_path)

    entries = all_pages(cat.list, "skills")
    assert [e["uri"] for e in entries] == sorted(e["uri"] for e in entries)
    assert len(entries) == 4

    checked = 0
    for entry in entries:
        assert entry["resources"][0]["uri"] == entry["uri"]
        for res in entry["resources"]:
            data = rebuild(cat, res["uri"])
            assert len(data) == res["size"]
            assert sha(data) == res["digest"]
            relative = res["uri"].removeprefix("skill://")
            from urllib.parse import unquote

            assert data == (tmp_path / unquote(relative)).read_bytes()
            checked += 1
    assert checked >= len(SAMPLES) + 4
    served = {r["uri"] for e in entries for r in e["resources"]}
    assert {r["uri"] for r in all_pages(cat.list_resources, "resources")} == served
    for r in all_pages(cat.list_resources, "resources"):
        assert r["size"] == next(x["size"] for e in entries for x in e["resources"] if x["uri"] == r["uri"])
    assert "skill://unrelated.txt" not in served
