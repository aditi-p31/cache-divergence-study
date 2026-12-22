"""Save the same Gemini Interactions request with cache misses and hits.

  python save_gemini.py MODEL PROMPT.txt FOLDER

Sends 3 paid calls. The prompt must be longer than the minimum for prompt
caching of your model. The probe gets the name of the prompt file. The key is read from GEMINI_API_KEY.
There is no documented way to get a second miss, so the check gives observations
and no verdict.

Then run, without a key:

  llm-cachecheck-hosted --provider gemini --from-responses FOLDER

An official SDK works as well: save the request fields and the response as JSON
under the same file names. Not yet run against the real service.
"""

import json
import os
import sys
import time
import urllib.request

model, prompt_file, folder = sys.argv[1:]
url = "https://generativelanguage.googleapis.com/v1beta/interactions"
headers = {"Content-Type": "application/json"}
with open(prompt_file, encoding="utf-8") as fh:
    prompt = fh.read()
place = os.path.join(folder, os.path.splitext(os.path.basename(prompt_file))[0])
os.makedirs(place)

for name in ("miss-1", "hit-1", "hit-2"):
    body = {"model": model, "input": prompt, "store": False,
            "generation_config": {"max_output_tokens": 256}}
    request = urllib.request.Request(url, json.dumps(body).encode("ascii"), headers)
    request.add_unredirected_header("x-goog-api-key", os.environ["GEMINI_API_KEY"])
    with urllib.request.urlopen(request, timeout=300) as reply:
        answer = json.loads(reply.read().decode("utf-8"))
    for kind, value in (("request", body), ("response", answer)):
        path = os.path.join(place, "%s.%s.json" % (name, kind))
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(value, fh, indent=1)
    print(name, answer["usage"])
    time.sleep(5)
