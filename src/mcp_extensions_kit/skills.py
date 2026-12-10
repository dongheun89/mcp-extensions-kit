"""Serve Agent Skills from a directory: `skills/list`, `skills/get`, `resources/list`, `resources/read`.

The whole directory is read into memory once. Manifests, listings and file contents all come from
the same bytes, so they cannot disagree. URIs are only ever looked up in a dict, never turned into
file system paths.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import os
import re
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml
from yaml.events import AliasEvent

from mcp_extensions_kit.contracts import JSON, invalid_params
from mcp_extensions_kit.contracts import digest as canonical_digest

PAGE_SIZE = 50
# Per-skill limits fixed by the Skills extension. Nested skills' files count for the enclosing skill.
MAX_SKILL_FILES = 512
MAX_SKILL_BYTES = 16 * 1024 * 1024
# Each directory level holds an open file descriptor while it is walked.
_MAX_DEPTH = 64

_SKILL_FILE = "SKILL.md"
_IGNORED_FILE = ".DS_Store"
_BOM = b"\xef\xbb\xbf"
_RESULT = {"resultType": "complete", "ttlMs": 0, "cacheScope": "private"}

# Reading relative to open directory descriptors is what makes a swap for a symlink detectable.
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)  # a pipe swapped in for a file must not block open()
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_SUPPORTED = bool(
    _O_DIRECTORY
    and _O_NOFOLLOW
    and os.open in os.supports_dir_fd
    and os.stat in os.supports_dir_fd
    and os.listdir in os.supports_fd
)

# A fixed table, so the answer never depends on the operating system's mime.types.
_MIME_TYPES = {
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
    ".json": "application/json",
    ".yaml": "application/yaml",
    ".yml": "application/yaml",
    ".toml": "application/toml",
    ".xml": "application/xml",
    ".csv": "text/csv",
    ".html": "text/html",
    ".htm": "text/html",
    ".css": "text/css",
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".ts": "text/typescript",
    ".py": "text/x-python",
    ".sh": "text/x-shellscript",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".pdf": "application/pdf",
    ".zip": "application/zip",
}


# --- frontmatter ---------------------------------------------------------------


class _FrontmatterLoader(yaml.SafeLoader):
    """SafeLoader that refuses what a skill's frontmatter has no use for.

    Anchors, aliases and merge keys are the tools of expansion attacks; duplicate and non-string
    keys make the JSON form ambiguous. This is a subclass, so PyYAML's own loaders are untouched.
    """

    def compose_node(self, parent, index):
        event = self.peek_event()
        if isinstance(event, AliasEvent) or getattr(event, "anchor", None) is not None:
            raise yaml.YAMLError("anchors and aliases are not allowed")
        return super().compose_node(parent, index)

    def flatten_mapping(self, node):
        if any(key_node.tag == "tag:yaml.org,2002:merge" for key_node, _ in node.value):
            raise yaml.YAMLError("merge keys are not allowed")

    def construct_mapping(self, node, deep=False):
        if not isinstance(node, yaml.MappingNode):
            raise yaml.YAMLError("expected a mapping")
        self.flatten_mapping(node)
        result: dict[str, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=True)
            if not isinstance(key, str):
                raise yaml.YAMLError("keys must be strings")
            if key in result:
                raise yaml.YAMLError("duplicate key")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


# Dates stay the text the author wrote; the default would turn them into date objects.
_FrontmatterLoader.add_constructor("tag:yaml.org,2002:timestamp", yaml.SafeLoader.construct_yaml_str)


def _check_json(value: Any) -> None:
    if value is None or isinstance(value, bool | int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("NaN and Infinity cannot be represented in JSON")
    elif isinstance(value, str):
        value.encode("utf-8")  # a lone surrogate cannot be sent
    elif isinstance(value, list):
        for item in value:
            _check_json(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_json(key)
            _check_json(item)
    else:
        raise ValueError(f"{type(value).__name__} cannot be represented in JSON")


def _valid_name(name: str) -> bool:
    if not 1 <= len(name) <= 64 or name.startswith("-") or name.endswith("-") or "--" in name:
        return False
    return all(ch == "-" or (ch.isalnum() and ch.lower() == ch) for ch in name)


def _validate_fields(front: dict[str, Any], dir_name: str) -> None:
    name = front.get("name")
    if not isinstance(name, str) or not _valid_name(name):
        raise ValueError("'name' must be 1-64 lowercase letters, digits and single hyphens")
    if name != dir_name:
        raise ValueError("'name' must match the directory name")
    description = front.get("description")
    if not isinstance(description, str) or not description.strip() or len(description) > 1024:
        raise ValueError("'description' must be 1-1024 characters")
    license_ = front.get("license")
    if "license" in front and (not isinstance(license_, str) or not license_.strip()):
        raise ValueError("'license' must be a non-empty string")
    compatibility = front.get("compatibility")
    if "compatibility" in front and (
        not isinstance(compatibility, str) or not 1 <= len(compatibility) <= 500
    ):
        raise ValueError("'compatibility' must be 1-500 characters")
    metadata = front.get("metadata")
    if "metadata" in front and (
        not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values())
    ):
        raise ValueError("'metadata' must map strings to strings")
    if "allowed-tools" in front and not isinstance(front["allowed-tools"], str):
        raise ValueError("'allowed-tools' must be a space-separated string")


def _parse_skill_md(data: bytes, dir_name: str) -> JSON:
    """Validate SKILL.md bytes and return the frontmatter. Raises ValueError without the path."""
    if data.startswith(_BOM):
        raise ValueError("must not start with a byte order mark")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("must be valid UTF-8") from None
    lines = text.split("\n")
    if lines[0] not in ("---", "---\r"):
        raise ValueError("must start with a '---' frontmatter line")
    end = next((i for i in range(1, len(lines)) if lines[i] in ("---", "---\r")), None)
    if end is None:
        raise ValueError("frontmatter is not closed by a '---' line")
    try:
        front = yaml.load("\n".join(lines[1:end]), Loader=_FrontmatterLoader)  # noqa: S506 (safe subclass)
        if not isinstance(front, dict):
            raise ValueError("frontmatter must be a mapping")
        _check_json(front)
        json.dumps(front, allow_nan=False)
    except ValueError as exc:
        raise ValueError(f"invalid frontmatter ({exc})") from None
    except Exception as exc:  # yaml errors and RecursionError; their text can quote the file
        raise ValueError(f"invalid YAML frontmatter ({type(exc).__name__})") from None
    try:
        _validate_fields(front, dir_name)
    except ValueError as exc:
        raise ValueError(f"invalid frontmatter ({exc})") from None
    return front


# --- reading the directory -------------------------------------------------------


def _read_limited(fd: int, limit: int) -> bytes:
    """Read the whole file, failing as soon as it turns out to be longer than `limit`."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = os.read(fd, min(1 << 20, limit - total + 1))
        if not chunk:
            return b"".join(chunks)
        total += len(chunk)
        if total > limit:
            raise ValueError("file is larger than the limit")
        chunks.append(chunk)


def _encode_segment(segment: str) -> str:
    # Everything but unreserved characters is escaped, so no name can change the URI's structure.
    return quote(segment, safe="")


def _show(parts: tuple[str, ...]) -> str:
    return repr("/".join(parts))  # repr keeps control characters in a name from forging log lines


def _guess_mime_type(name: str, is_text: bool) -> str:
    suffix = os.path.splitext(name)[1].lower()
    return _MIME_TYPES.get(suffix) or ("text/plain" if is_text else "application/octet-stream")


@dataclass(slots=True)
class _Budget:
    """Running totals for one skill while its files are read."""

    parts: tuple[str, ...]
    count: int = 0
    total: int = 0
    uris: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _File:
    uri: str
    name: str
    data: bytes
    digest: str
    mime_type: str
    is_text: bool
    front: JSON | None  # the frontmatter, for a SKILL.md only


class _Scanner:
    def __init__(self) -> None:
        self.files: dict[str, _File] = {}
        self.skills: dict[tuple[str, ...], tuple[JSON, _Budget]] = {}

    def walk(self, dir_fd: int, parts: tuple[str, ...], active: tuple[_Budget, ...]) -> None:
        if len(parts) > _MAX_DEPTH:
            raise ValueError(f"{_show(parts)}: directories are nested too deeply")
        try:
            names = sorted(os.listdir(dir_fd))
        except OSError as exc:
            where = _show(parts) if parts else "root"
            raise ValueError(f"{where}: {exc.strerror or 'cannot be listed'}") from None
        if _SKILL_FILE in names:
            if not parts:
                raise ValueError(f"{_show((_SKILL_FILE,))}: a skill needs its own directory, not the root")
            active = (*active, _Budget(parts))
        for name in names:
            rel = (*parts, name)
            try:
                self._entry(dir_fd, name, rel, active)
            except OSError as exc:
                raise ValueError(f"{_show(rel)}: {exc.strerror or 'cannot be read'}") from None

    def _entry(self, dir_fd: int, name: str, rel: tuple[str, ...], active: tuple[_Budget, ...]) -> None:
        info = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        mode = info.st_mode
        if stat.S_ISLNK(mode):
            raise ValueError(f"{_show(rel)}: symbolic links are not allowed")
        if stat.S_ISDIR(mode):
            if name == _SKILL_FILE:
                raise ValueError(f"{_show(rel)}: must be a regular file")
            child = os.open(name, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC, dir_fd=dir_fd)
            try:
                opened = os.fstat(child)
                if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
                    raise ValueError(f"{_show(rel)}: changed while it was being read")
                self.walk(child, rel, active)
            finally:
                os.close(child)
            return
        if not stat.S_ISREG(mode):
            raise ValueError(f"{_show(rel)}: not a regular file")
        if name == _IGNORED_FILE or not active:
            return  # files that belong to no skill are never opened
        try:
            name.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(f"{_show(rel)}: the name is not valid UTF-8") from None
        self._file(dir_fd, name, rel, info, active)

    def _file(self, dir_fd: int, name: str, rel: tuple[str, ...], info: os.stat_result, active) -> None:
        for budget in active:  # reject before reading, from the size the directory reports
            budget.count += 1
            budget.total += info.st_size
            self._check_budget(budget)
        # O_NOFOLLOW makes a symlink swapped in after the check fail; the identity check below
        # catches a different file swapped in at the same name.
        fd = os.open(name, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK | _O_CLOEXEC, dir_fd=dir_fd)
        try:
            opened = os.fstat(fd)
            same_file = (opened.st_dev, opened.st_ino) == (info.st_dev, info.st_ino)
            if not stat.S_ISREG(opened.st_mode) or not same_file:
                raise ValueError(f"{_show(rel)}: changed while it was being read")
            try:
                data = _read_limited(fd, MAX_SKILL_BYTES)
            except ValueError as exc:
                raise ValueError(f"{_show(rel)}: {exc}") from None
        finally:
            os.close(fd)
        for budget in active:  # the file may have grown since it was measured
            budget.total += len(data) - info.st_size
            self._check_budget(budget)

        uri = "skill://" + "/".join(_encode_segment(part) for part in rel)
        if uri in self.files:
            raise ValueError(f"{_show(rel)}: its URI collides with another file's")
        front = None
        if name == _SKILL_FILE:
            try:
                front = _parse_skill_md(data, rel[-2])
            except ValueError as exc:
                raise ValueError(f"{_show(rel)}: {exc}") from None
        is_text = b"\x00" not in data and _is_utf8(data)
        mime_type = "text/markdown" if front is not None else _guess_mime_type(name, is_text)
        file_digest = "sha256:" + hashlib.sha256(data).hexdigest()
        self.files[uri] = _File(uri, name, data, file_digest, mime_type, is_text, front)
        for budget in active:
            budget.uris.append(uri)
        if front is not None:
            self.skills[rel[:-1]] = (front, active[-1])

    @staticmethod
    def _check_budget(budget: _Budget) -> None:
        if budget.count > MAX_SKILL_FILES:
            raise ValueError(f"{_show(budget.parts)}: the skill has more than {MAX_SKILL_FILES} files")
        if budget.total > MAX_SKILL_BYTES:
            raise ValueError(f"{_show(budget.parts)}: the skill is larger than {MAX_SKILL_BYTES} bytes")


def _is_utf8(data: bytes) -> bool:
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


# --- the catalog -----------------------------------------------------------------


class SkillCatalog:
    """An immutable, in-memory snapshot of a directory of skills."""

    def __init__(self, files: dict[str, _File], skills: dict[tuple[str, ...], tuple[JSON, _Budget]]):
        self._files = files
        self._entries: dict[str, JSON] = {}
        for front, budget in skills.values():
            skill_uri = "skill://" + "/".join(_encode_segment(p) for p in (*budget.parts, _SKILL_FILE))
            uris = [skill_uri, *sorted(u for u in budget.uris if u != skill_uri)]
            self._entries[skill_uri] = {
                "uri": skill_uri,
                "frontmatter": front,
                "resources": [
                    {"uri": u, "digest": files[u].digest, "size": len(files[u].data)} for u in uris
                ],
            }
        self._skills = [self._entries[uri] for uri in sorted(self._entries)]
        self._resources: list[JSON] = []
        for uri in sorted(files):
            file = files[uri]
            item: JSON = {"uri": uri, "name": file.name, "mimeType": file.mime_type, "size": len(file.data)}
            if file.front is not None:
                item["name"] = file.front["name"]
                item["description"] = file.front["description"]
            self._resources.append(item)
        # Cursors are tied to the content, so they survive a restart of an unchanged catalog.
        self._snapshot = canonical_digest([[uri, files[uri].digest] for uri in sorted(files)])

    @classmethod
    def from_directory(cls, root: str | Path) -> SkillCatalog:
        if not _SUPPORTED:
            raise RuntimeError("this operating system cannot read a directory without following symlinks")
        target = os.fspath(root)
        # O_NOFOLLOW reports a symlinked root as ENOTDIR (macOS, and Linux with O_DIRECTORY) or
        # ELOOP, neither of which names the cause, so check the root itself first.
        try:
            if stat.S_ISLNK(os.lstat(target).st_mode):
                raise ValueError(f"skills root {target!r}: symbolic links are not allowed")
        except OSError:
            pass  # a missing or unreadable root is reported by the open below
        try:
            root_fd = os.open(target, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC)
        except OSError as exc:
            reason = exc.strerror or "cannot be opened"
            raise ValueError(f"skills root {target!r}: {reason}") from None
        scanner = _Scanner()
        try:
            scanner.walk(root_fd, (), ())
        finally:
            os.close(root_fd)
        return cls(scanner.files, scanner.skills)

    # --- skills -----------------------------------------------------------------

    def list(self, cursor: str | None = None) -> JSON:
        page, next_cursor = self._page("skills/list", self._skills, cursor)
        return self._result(skills=copy.deepcopy(page), next_cursor=next_cursor)

    def get(self, uri: str) -> JSON:
        entry = self._entries.get(uri) if isinstance(uri, str) else None
        if entry is None:
            raise invalid_params("No skill is served at that URI")
        return {"resultType": "complete", "skill": copy.deepcopy(entry), "ttlMs": 0, "cacheScope": "private"}

    # --- resources --------------------------------------------------------------

    def list_resources(self, cursor: str | None = None) -> JSON:
        page, next_cursor = self._page("resources/list", self._resources, cursor)
        return self._result(resources=copy.deepcopy(page), next_cursor=next_cursor)

    def read(self, uri: str) -> JSON:
        file = self._files.get(uri) if isinstance(uri, str) else None
        if file is None:
            raise invalid_params("No resource is served at that URI")
        content: JSON = {"uri": file.uri, "mimeType": file.mime_type}
        if file.is_text:
            content["text"] = file.data.decode("utf-8")
        else:
            content["blob"] = base64.b64encode(file.data).decode("ascii")
        return {"resultType": "complete", "contents": [content], "ttlMs": 0, "cacheScope": "private"}

    # --- pagination -------------------------------------------------------------

    @staticmethod
    def _result(next_cursor: str | None, **fields: Any) -> JSON:
        result: JSON = {"resultType": "complete", **fields, "ttlMs": 0, "cacheScope": "private"}
        if next_cursor is not None:
            result["nextCursor"] = next_cursor
        return result

    def _page(self, method: str, items: list[JSON], cursor: str | None) -> tuple[list[JSON], str | None]:
        start = 0 if cursor is None else self._open_cursor(method, cursor, len(items))
        end = start + PAGE_SIZE
        if end >= len(items):
            return items[start:], None
        text = f"v1:{method}:{self._snapshot}:{end}"
        return items[start:end], base64.urlsafe_b64encode(text.encode("ascii")).rstrip(b"=").decode("ascii")

    def _open_cursor(self, method: str, cursor: Any, total: int) -> int:
        bad = invalid_params("Invalid cursor")
        if not isinstance(cursor, str) or not 0 < len(cursor) <= 256:
            raise bad  # an empty string is a cursor too, and never a valid one
        try:
            raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
            text = raw.decode("ascii")
        except ValueError:
            raise bad from None
        if base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii") != cursor:
            raise bad  # the decoder ignores stray characters; only the canonical form is ours
        match = re.fullmatch(r"v1:([a-z/]+):([0-9a-f]{64}):([1-9][0-9]{0,9})", text)
        if match is None or match[1] != method or match[2] != self._snapshot or int(match[3]) >= total:
            raise bad
        return int(match[3])
