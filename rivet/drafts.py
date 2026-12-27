"""Explicit, local recovery of staged UTF-8 edits. A draft contains source code."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import tempfile

from .workspace import Workspace, _COPY_FILES, _COPY_LIMIT, _stat


def _hash(text):
    return None if text is None else sha256(text.encode('utf-8')).hexdigest()


def _path(work, name):
    path = Path(name).expanduser().absolute()
    # Keep checkpoints outside the input tree, including via a directory alias.
    path = path.parent.resolve(strict=True) / path.name
    if path.is_relative_to(work.root.resolve(strict=True)) or path.name in ('', '.', '..'):
        raise ValueError('Choose a draft location outside the project')
    return path


def _read(path):
    info = _stat(path)
    if not info or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > _COPY_LIMIT:
        raise ValueError('Expected a regular draft')
    with path.open('rb') as f:
        if not os.path.samestat(info, os.fstat(f.fileno())):
            raise ValueError('Draft changed while opening')
        data = f.read(_COPY_LIMIT + 1)
    if len(data) != info.st_size:
        raise ValueError('Draft changed while reading')
    return data


def _payload(rows):
    return json.dumps(rows, ensure_ascii=False, separators=(',', ':'), sort_keys=True).encode('utf8')


class DraftError(RuntimeError):
    """A checkpoint failed. The model must never try to repair the recorder."""


def _unique(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError('Duplicate draft field')
    return fields


class Recorder:
    """Only replace our own last snapshot. The first publication never clobbers an existing file."""

    def __init__(self, work, path):
        self.work = work
        self.path = _path(work, path)
        self.previous = None
        self._publish()

    def save(self):
        try:
            self._publish()
        except (ValueError, OSError) as exc:
            # Agent tool failures (including ValueError/OSError) are sent to the
            # model for correction. Persistence failure requires a local stop.
            raise DraftError('Could not save the draft') from exc

    def _publish(self):
        versions = self.work.staged_versions()
        if len(versions) > _COPY_FILES:
            raise ValueError('Too many edits')
        rows = [{'path': p, 'before_sha256': _hash(self.work.read_original(p)), 'after': self.work.read(p)}
                for p in sorted(versions)]
        payload = _payload(dict(format='rivet-draft-v1', edits=rows, sha256=sha256(_payload(rows)).hexdigest()))
        if len(payload) > _COPY_LIMIT:
            raise ValueError('Draft is too large')
        if self.previous is not None and sha256(_read(self.path)).digest() != self.previous:
            raise ValueError('Draft file was modified outside this run')
        digest = sha256(payload).digest()
        if self.previous == digest:
            return
        stream = tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False)
        temp = Path(stream.name)
        try:
            with stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            if self.previous is None:
                os.link(temp, self.path)
            else:
                os.replace(temp, self.path)
            self.previous = digest
        finally:
            temp.unlink(missing_ok=True)

    def wrap(self, emit):
        def observe(event):
            if event['kind'] == 'edit':
                self.save()
            emit(event)
        return observe


def restore(root, path):
    """Stage a complete draft on matching base files. Never run code or apply edits here."""
    work = Workspace(root)
    try:
        obj = json.loads(_read(_path(work, path)), object_pairs_hook=_unique)
    except RecursionError:
        raise ValueError('Invalid draft') from None
    if (not isinstance(obj, dict) or set(obj) != {'format', 'edits', 'sha256'} or obj['format'] != 'rivet-draft-v1'
            or not isinstance(obj['edits'], list) or len(obj['edits']) > _COPY_FILES
            or sha256(_payload(obj['edits'])).hexdigest() != obj['sha256']):
        raise ValueError('Invalid draft or checksum')
    seen = set()
    for entry in obj['edits']:
        if not isinstance(entry, dict) or set(entry) != {'path', 'after', 'before_sha256'}:
            raise ValueError('Invalid draft entry')
        name = entry['path']
        digest = entry['before_sha256']
        if digest is not None and (not isinstance(digest, str) or len(digest) != 64):
            raise ValueError('Invalid base digest')
        file = work._path(name)
        if file in seen or file.relative_to(work.root).as_posix() != name:
            raise ValueError('Duplicate or noncanonical draft path')
        seen.add(file)
        if _hash(work.read_original(name)) != entry['before_sha256']:
            raise ValueError('Base file changed')
        if not work.write(name, entry['after'], new_only=entry['before_sha256'] is None):
            raise ValueError('Unchanged draft entry')
    return work
