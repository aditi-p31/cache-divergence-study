r"""Save the same Fireworks Chat Completions request with cache misses and hits.

  python save_fireworks.py MODEL PROMPT.txt FOLDER

Sends 4 paid calls. The prompt must be longer than the minimum for prompt
caching of your model. The probe gets the name of the prompt file. The key is read from FIREWORKS_API_KEY.
For another OpenAI-compatible service, change the address and the name of the field
that separates caches. Without such a field the check gives observations and no
verdict.

Then run, without a key:

  llm-cachecheck-hosted --provider compatible \
    --isolation-field prompt_cache_isolation_key --from-responses FOLDER

An official SDK works as well: save the request fields and the response as JSON
under the same file names. Not yet run against the real service.
"""

import json
import os
import sys
import time
import urllib.request

model, prompt_file, folder = sys.argv[1:]
url = "https://api.fireworks.ai/inference/v1/chat/completions"
headers = {"Content-Type": "application/json"}
with open(prompt_file, encoding="utf-8") as fh:
    prompt = fh.read()
place = os.path.join(folder, os.path.splitext(os.path.basename(prompt_file))[0])
os.makedirs(place)
keys = {n: "cachecheck-" + os.urandom(12).hex() for n in "12"}

for name in ("miss-1", "hit-1", "miss-2", "hit-2"):
    # An isolation key that no earlier call used starts with an empty cache.
    body = {"model": model, "max_tokens": 256, "temperature": 0,
            "prompt_cache_isolation_key": keys[name[-1]],
            "messages": [{"role": "user", "content": prompt}]}
    request = urllib.request.Request(url, json.dumps(body).encode("ascii"), headers)
    request.add_unredirected_header("Authorization", "Bearer " + os.environ["FIREWORKS_API_KEY"])
    with urllib.request.urlopen(request, timeout=300) as reply:
        answer = json.loads(reply.read().decode("utf-8"))
    for kind, value in (("request", body), ("response", answer)):
        path = os.path.join(place, "%s.%s.json" % (name, kind))
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(value, fh, indent=1)
    print(name, answer["usage"])
    time.sleep(1)
