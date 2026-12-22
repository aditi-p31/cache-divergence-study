# Stand-in server and stored calls for the recorder

Made on 2026-12-21 with `make_captures.py`. All content is made up. No model and
no account were used. See [RECORD.md](../../RECORD.md).

| File | What it holds |
|---|---|
| `stand_in.py` | A small server on 127.0.0.1 with fixed replies. It keeps the exact bytes it received and sent |
| `make_captures.py` | Sends conversations from real clients through the recorder and compares all bytes |
| `captures.jsonl` | The 30 calls as they passed between the clients and the recorder: the whole request and the whole reply, with their headers |

Each client had four conversations: three plain turns and one tool call, each
with and without streaming.

Clients, all on Python 3.12.13: openai 3.74.1, litellm 1.114.2, and `urllib` from
the standard library. The key in the stored requests is the text `not-a-key`.
