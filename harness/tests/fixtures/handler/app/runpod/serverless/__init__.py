"""Stub serverless.start: call the handler on each job in $S2ZB_STUB_JOBS, write the outputs
to $S2ZB_STUB_OUT as JSON, then return (the real SDK never returns).

Test switch S2ZB_STUB_SERVE (unset in normal runs), for the handler's last-resort outputs, which
production never reaches on purpose:
- "unstarted": every job reaches the handler as if start-up had not finished (its process slot
  emptied for the calls, then restored), so each is answered not_ready;
- "broken": the serving process loses its identity block before the first job, so even the
  handler_bug report fails and each job gets the bare handler_bug shape.
"""

import json
import os


def start(config):
    if set(config) != {"handler"}:
        raise RuntimeError("unexpected serverless.start config keys: %r" % sorted(config))
    with open(os.environ["S2ZB_STUB_JOBS"], encoding="utf-8") as fh:
        jobs = json.load(fh)
    handler = config["handler"]
    serve = os.environ.get("S2ZB_STUB_SERVE", "")
    if serve == "unstarted":
        namespace = handler.__globals__  # the namespace the decoder exec'd the handler in
        saved = namespace["_PROCESS"]
        namespace["_PROCESS"] = None
        try:
            outputs = [handler(job) for job in jobs]
        finally:
            namespace["_PROCESS"] = saved
    elif serve == "broken":
        handler.__globals__["_PROCESS"].proc = None
        outputs = [handler(job) for job in jobs]
    elif serve:
        raise RuntimeError("unknown S2ZB_STUB_SERVE value %r" % serve)
    else:
        outputs = [handler(job) for job in jobs]
    with open(os.environ["S2ZB_STUB_OUT"], "w", encoding="utf-8") as fh:
        json.dump(outputs, fh)  # raises on bytes, so returned image bytes would fail the run
