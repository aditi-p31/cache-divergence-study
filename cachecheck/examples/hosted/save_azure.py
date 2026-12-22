"""Save the same Azure OpenAI Chat Completions request with cache misses and hits.

  python save_azure.py MODEL PROMPT.txt FOLDER

Sends 5 paid calls. The prompt must be longer than the minimum for prompt
caching of your model. The probe gets the name of the prompt file. The key is read from AZURE_OPENAI_API_KEY.
AZURE_OPENAI_ENDPOINT holds https://YOUR-RESOURCE-NAME.openai.azure.com and MODEL is
the name of the deployment. For GPT-5.6 and later on Standard deployments.

Then run, without a key:

  llm-cachecheck-hosted --provider azure --from-responses FOLDER

An official SDK works as well: save the request fields and the response as JSON
under the same file names. Not yet run against the real service.
"""

import json
import os
import sys
import time
import urllib.request

model, prompt_file, folder = sys.argv[1:]
url = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/") + "/openai/v1/chat/completions"
if not url.startswith("https://"):
    sys.exit("the endpoint must start with https://")
headers = {"Content-Type": "application/json"}
with open(prompt_file, encoding="utf-8") as fh:
    prompt = fh.read()
place = os.path.join(folder, os.path.splitext(os.path.basename(prompt_file))[0])
os.makedirs(place)

for name in ("miss-1", "write-1", "hit-1", "miss-2", "hit-2"):
    # Mode explicit without a marked breakpoint means no caching.
    mode = "explicit" if name.startswith("miss") else "implicit"
    body = {"model": model, "max_completion_tokens": 256,
            "messages": [{"role": "user", "content": prompt}],
            "prompt_cache_options": {"mode": mode}}
    request = urllib.request.Request(url, json.dumps(body).encode("ascii"), headers)
    request.add_unredirected_header("api-key", os.environ["AZURE_OPENAI_API_KEY"])
    with urllib.request.urlopen(request, timeout=300) as reply:
        answer = json.loads(reply.read().decode("utf-8"))
    for kind, value in (("request", body), ("response", answer)):
        path = os.path.join(place, "%s.%s.json" % (name, kind))
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(value, fh, indent=1)
    print(name, answer["usage"])
    time.sleep(1)
