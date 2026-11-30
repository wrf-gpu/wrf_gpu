"""Portable autotune inputs for AOT lookup and executable admission."""
from __future__ import annotations

import hashlib
import ctypes
import os
from pathlib import Path
import re
import stat
import struct

PORTABLE_ENV = "GPUWRF_AOT_RELOCATE"
PROVENANCE = "native-compile-return-v2"
DIRECTORY = "xla_gpu_per_fusion_autotune_cache_dir"
DECISION_FILE = re.compile(r"[A-Za-z0-9_-]{43}\.textproto")
_LOAD = "xla_gpu_load_autotune_results_from"
_DUMP = "xla_gpu_dump_autotune_results_to"
_PATH_FLAGS = {DIRECTORY, _LOAD, _DUMP}
# Preserve the spelling, order, and boundaries of every other XLA option.
_TOKEN = re.compile(r'''(?:[^\s"'\\]+|"[^"\\]*"|'[^'\\]*')+''')


def portable() -> bool:
    return os.environ.get(PORTABLE_ENV) == "1"


class CompilerInputWatch:
    """Linux inotify witness across the native call, including change-and-restore."""
    # modify, attrib, close_write, moved_from/to, create, delete, delete_self, move_self
    _mask = 0x2 | 0x4 | 0x8 | 0x40 | 0x80 | 0x100 | 0x200 | 0x400 | 0x800

    def __init__(self, debug):
        libc = ctypes.CDLL(None, use_errno=True)
        self.fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if self.fd < 0:
            raise OSError(ctypes.get_errno(), "cannot observe native compiler inputs")
        self.pool_watch = None
        self.directory = debug.xla_gpu_per_fusion_autotune_cache_dir
        try:
            def watch(path):
                wd = libc.inotify_add_watch(self.fd, os.fsencode(path), self._mask)
                if wd < 0:
                    raise OSError(ctypes.get_errno(), "cannot watch compiler input", path)
                return wd
            if self.directory:
                self.pool_watch = watch(self.directory)
                self.pool_inode, self.input_stamps = self._inspect_pool()
            if debug.xla_gpu_load_autotune_results_from:
                watch(debug.xla_gpu_load_autotune_results_from)
            raw = os.environ.get("XLA_FLAGS", "").strip()
            if raw and not raw.startswith("-"):
                watch(raw)
        except BaseException:
            self.close()
            raise

    def close(self):
        os.close(self.fd)

    def _inspect_pool(self):
        # Directory notifications cover writes through this directory only.
        # An outside hard link can disappear again, but changes inode ctime.
        fd = os.open(self.directory, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            pool = os.fstat(fd)
            stamps = {}
            with os.scandir(fd) as entries:
                for entry in entries:
                    if not DECISION_FILE.fullmatch(entry.name):
                        continue
                    info = entry.stat(follow_symlinks=False)
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        raise OSError("portable compile requires an unlinked regular decision", entry.name)
                    stamps[entry.name] = (info.st_dev, info.st_ino, info.st_ctime_ns)
            return (pool.st_dev, pool.st_ino), stamps
        finally:
            os.close(fd)

    def append_only(self, initial):
        sealed = set(initial)
        if self.pool_watch is not None:
            pool, stamps = self._inspect_pool()
            if (pool != self.pool_inode or set(self.input_stamps) != sealed
                    or not self.input_stamps.items() <= stamps.items()):
                return False
        while True:
            try:
                events = os.read(self.fd, 65536)
            except BlockingIOError:
                return True
            pos = 0
            while pos < len(events):
                wd, mask, _, size = struct.unpack_from("iIII", events, pos)
                name = os.fsdecode(events[pos + 16:pos + 16 + size].rstrip(b"\0"))
                pos += 16 + size
                # Lost events, directory replacement, or any mutation to an explicit input.
                if wd != self.pool_watch or mask & (0x4000 | 0x8000 | 0x400 | 0x800):
                    return False
                if not DECISION_FILE.fullmatch(name):
                    continue
                if name in sealed or mask & (0x40 | 0x200):
                    return False
                if mask & (0x80 | 0x8):  # atomic rename or first completed write
                    sealed.add(name)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _decisions(directory: Path) -> dict[str, str]:
    try:
        entries = list(directory.iterdir())
    except FileNotFoundError:
        return {}  # a fresh UPDATE cache
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in entries if DECISION_FILE.fullmatch(p.name)}


def xla_identity(raw: str, *, implicit_dir: Path | None = None, implicit_read: bool = False,
                 snapshot: bool = True, debug=None):
    """Keep UPDATE cache growth out of the locator. Capture its inputs at export.

    A JAX-managed per-fusion directory, when enabled, overrides XLA_FLAGS.
    Other compiler options (including cache mode) keep their exact spelling.
    """
    flags = raw
    if raw.strip() and not raw.lstrip().startswith("-"):
        flags = Path(raw.strip()).read_text()
    has_paths = implicit_dir is not None or any(name in flags for name in _PATH_FLAGS)
    if not has_paths and debug is None:
        return flags
    directory = implicit_dir
    load_file = ""
    read_only = False
    parts = []
    end = 0
    for match in _TOKEN.finditer(flags):
        gap = flags[end:match.start()]
        if gap and not gap.isspace():
            raise ValueError("unsupported quoting or escape in XLA_FLAGS")
        token = match.group()
        name, sep, value = token.partition("=")
        parts.append(gap)
        if name.startswith("--") and name[2:] in _PATH_FLAGS:
            if not sep:
                raise ValueError(f"expected {name}=PATH")
            if value.startswith(('"', "'")) and value.endswith(value[0]):
                value = value[1:-1]
            if any(ch in value for ch in ('"', "'", "\\")):
                raise ValueError(f"unsupported quoting in {name}")
            if name[2:] == DIRECTORY and implicit_dir is None:
                directory = Path(value) if value else None
            part = {"flag": name, "enabled": bool(value)}
            if name[2:] == _LOAD and value:
                load_file = value
                part["sha256"] = file_sha256(Path(value))
            parts.append(part)
        else:
            if name == "--xla_gpu_experimental_autotune_cache_mode":
                read_only = value.strip('"\'').lower() == "read"
            parts.append(token)
        end = match.end()
    tail = flags[end:]
    if tail and not tail.isspace():
        raise ValueError("unsupported XLA_FLAGS syntax")
    parts.append(tail)
    if implicit_dir is not None:
        read_only = implicit_read
    if debug is not None:
        if (str(directory or "") != debug.xla_gpu_per_fusion_autotune_cache_dir
                or load_file != debug.xla_gpu_load_autotune_results_from
                or read_only != (debug.xla_gpu_experimental_autotune_cache_mode.name == "READ")):
            raise ValueError("effective native autotune options differ from the requested inputs")
    if not has_paths:
        return flags
    identity = {"flags": parts, "per_fusion": directory is not None}
    if read_only:
        identity["read_only"] = True
    if (snapshot or read_only) and directory is not None:
        identity["decisions"] = _decisions(directory)
    return identity


def runtime_identity(platform: str | None, *, snapshot: bool, debug=None):
    directory = None
    read_only = False
    if platform in ("gpu", "cuda", "cpu"):
        import jax

        cache = jax.config.jax_compilation_cache_dir
        enabled = jax.config.jax_persistent_cache_enable_xla_caches or ""
        if (cache is not None and jax.config.jax_enable_compilation_cache
                and (enabled == "all" or DIRECTORY in enabled)):
            from jax._src import distributed
            directory = Path(cache) / DIRECTORY
            read_only = distributed.global_state.process_id != 0
    return xla_identity(os.environ.get("XLA_FLAGS", ""), implicit_dir=directory,
                        implicit_read=read_only, snapshot=snapshot, debug=debug)


def compatible(saved, live) -> bool:
    """Every decision present when the blob was exported must still agree.

    Later programs in the same run can add decisions to the shared directory.
    Replacing or losing a producer decision invalidates the executable.
    """
    if not isinstance(saved, dict) or not isinstance(live, dict):
        return saved == live
    if {k: v for k, v in saved.items() if k != "decisions"} != {
        k: v for k, v in live.items() if k != "decisions"
    }:
        return False
    if not saved.get("per_fusion") or saved.get("read_only"):
        return saved == live
    old, new = saved.get("decisions"), live.get("decisions")
    return isinstance(old, dict) and isinstance(new, dict) and old.items() <= new.items()
