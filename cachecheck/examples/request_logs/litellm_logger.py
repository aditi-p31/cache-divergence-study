"""LiteLLM callback that writes the log llm-cachecheck-convert reads.

Copy this file into your application, then:

    import litellm
    from litellm_logger import RequestLog
    litellm.callbacks = [RequestLog("calls.jsonl")]

The log holds every prompt and answer. Keep it private.
"""

import hashlib
import json
import os
import threading

from litellm.integrations.custom_logger import CustomLogger

# The parts of LiteLLM's standard logging payload that the converter reads.
FIELDS = ("id", "call_type", "status", "stream", "cache_hit", "custom_llm_provider",
          "session_id", "trace_id", "startTime", "endTime")
REDACTED = "redacted-by-litellm"


class RequestLog(CustomLogger):
    def __init__(self, path):
        super().__init__()
        self.lock, self.calls = threading.Lock(), {}
        # Open it now. LiteLLM hides an error that happens while it logs a call.
        fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
        self.out = open(fd, "a", encoding="utf-8")
        # A full disk or a kill can cut the last line. Begin a new one, so that only that call is lost.
        if os.fstat(fd).st_size:
            os.lseek(fd, -1, os.SEEK_END)
            if os.read(fd, 1) != b"\n":
                self.out.write("\n")
                self.out.flush()

    def call(self, kwargs):
        empty = {"sent_body": None, "answer": None, "attempts": 0}
        return self.calls.setdefault(kwargs["litellm_call_id"], empty)

    def log_pre_api_call(self, model, messages, kwargs):
        # Only this hook has the sent body for every provider we tried.
        body = (kwargs.get("additional_args") or {}).get("complete_input_dict")
        if isinstance(body, dict):
            body = {k: v for k, v in body.items() if k != "extra_headers"}
        call = self.call(kwargs)
        # Copy it now. LiteLLM can change the object later.
        call["sent_body"] = json.loads(json.dumps(body))
        # LiteLLM's own retries (num_retries) come here again with the same id.
        call["attempts"] += 1

    def log_post_api_call(self, kwargs, response_obj, start_time, end_time):
        # The answer as JSON text, before LiteLLM turns it into its own object.
        # For hosted_vllm a second event has that object. Keep the text.
        answer = kwargs.get("original_response")
        if isinstance(answer, str):
            self.call(kwargs)["answer"] = answer

    def write(self, kwargs):
        payload = kwargs.get("standard_logging_object") or {}
        params = kwargs.get("litellm_params") or {}
        metadata = params.get("metadata") or {}
        call = self.call(kwargs)
        del self.calls[kwargs["litellm_call_id"]]
        if payload.get("status") != "success":
            call["answer"] = None  # It can be an error text.
        if REDACTED in json.dumps([payload.get(k) for k in ("messages", "response")], default=str):
            # Message logging is off in LiteLLM, so keep the content out of this log too.
            call["sent_body"] = call["answer"] = REDACTED
        server = payload.get("api_base")
        row = {**call,
               # Only a hash, to see if all calls of a session went to one server.
               "server": hashlib.sha256(server.encode("utf-8")).hexdigest() if server else None,
               "max_retries": params.get("max_retries"),
               "attempted_retries": metadata.get("attempted_retries"),
               "attempted_fallbacks": metadata.get("attempted_fallbacks"),
               "standard_logging_object": {k: payload.get(k) for k in FIELDS}}
        line = json.dumps(row) + "\n"
        with self.lock:
            self.out.write(line)
            self.out.flush()

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.write(kwargs)

    def log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self.write(kwargs)

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.write(kwargs)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self.write(kwargs)
