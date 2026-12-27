"""Run the production solver in an isolated client process, without a provider key."""

from collections import Counter
import json
from pathlib import Path
import sys
import time

from rivet.agent import solve
from rivet.drafts import DraftError, Recorder
from rivet.provider import Client, Failure
from rivet.workspace import Workspace


def main(base: str, deadline: float, calls: int, *, save_draft=None):
    workspace = Workspace(Path.cwd())
    events = Counter()

    def record(event):
        events[event['kind']] += 1

    reply = dict(code=1, final=False, timeout=False, verified=False, verification='',
                 detail='client_error', events=events)
    try:
        prompt = sys.stdin.buffer.read().decode('utf-8')
        emit = record
        if save_draft is not None:
            try:
                recorder = Recorder(workspace, save_draft)
            except (OSError, ValueError, RuntimeError) as exc:
                raise DraftError('Could not create the draft') from exc
            emit = recorder.wrap(emit)
        result = solve(workspace, prompt, client=Client(base=base), execute=True, emit=emit,
                       limit=calls, seconds=deadline - time.perf_counter())
        if save_draft is None:
            workspace.apply()
        else:
            recorder.save()
        reply.update(code=0, final=bool(result['answer'].strip()), detail='',
                     verified=result['verified'], verification=result['verification'])
    except Failure as exc:
        reply.update(timeout=exc.reason == 'deadline', detail=exc.kind)
    except DraftError:
        reply.update(detail='draft_error')
    except (ValueError, OSError, RuntimeError, TypeError, KeyError):
        pass  # No exception text, paths or model output in research evidence.
    print(json.dumps(reply))
