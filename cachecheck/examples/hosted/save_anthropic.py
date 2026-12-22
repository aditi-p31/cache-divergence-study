"""Save the same Anthropic Messages request with cache misses and hits.

  python save_anthropic.py MODEL PROMPT.txt FOLDER

Sends 5 paid calls. The prompt must be longer than the minimum for prompt
caching of your model. The probe gets the name of the prompt file. The key is read from ANTHROPIC_API_KEY.

Then run, without a key:

  llm-cachecheck-hosted --provider anthropic --from-responses FOLDER

An official SDK works as well: save the request fields and the response as JSON
under the same file names. Not yet run against the real service.
"""

import json
import os
import sys
import time
import urllib.request

model, prompt_file, folder = sys.argv[1:]
url = "https://api.anthropic.com/v1/messages"
headers = {"Content-Type": "application/json", "anthropic-version": "2026-10-21"}
with open(prompt_file, encoding="utf-8") as fh:
    prompt = fh.read()
place = os.path.join(folder, os.path.splitext(os.path.basename(prompt_file))[0])
os.makedirs(place)

for name in ("miss-1", "write-1", "hit-1", "miss-2", "hit-2"):
    body = {"model": model, "max_tokens": 256,
            "messages": [{"role": "user", "content": prompt}]}
    if not name.startswith("miss"):
        body["cache_control"] = {"type": "ephemeral"}
    request = urllib.request.Request(url, json.dumps(body).encode("ascii"), headers)
    request.add_unredirected_header("x-api-key", os.environ["ANTHROPIC_API_KEY"])
    with urllib.request.urlopen(request, timeout=300) as reply:
        answer = json.loads(reply.read().decode("utf-8"))
    for kind, value in (("request", body), ("response", answer)):
        path = os.path.join(place, "%s.%s.json" % (name, kind))
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(value, fh, indent=1)
    print(name, answer["usage"])
    time.sleep(1)
