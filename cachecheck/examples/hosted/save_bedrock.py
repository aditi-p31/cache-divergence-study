"""Save the same Amazon Bedrock Converse request with cache misses and hits.

  python save_bedrock.py MODEL PROMPT.txt FOLDER

Sends 5 paid calls. The prompt must be longer than the minimum for prompt
caching of your model. The probe gets the name of the prompt file. The key is read from AWS_BEARER_TOKEN_BEDROCK.
AWS_REGION holds the region. MODEL is the ID of an Anthropic Claude model. For
other models the check gives no verdict. The saved request also holds the model
as modelId, the name that the AWS SDK uses.

Then run, without a key:

  llm-cachecheck-hosted --provider bedrock --from-responses FOLDER

An official SDK works as well: save the request fields and the response as JSON
under the same file names. Not yet run against the real service.
"""

import json
import os
import sys
import time
import urllib.parse
import urllib.request

model, prompt_file, folder = sys.argv[1:]
url = "https://bedrock-runtime.%s.amazonaws.com/model/%s/converse" % (
    os.environ["AWS_REGION"], urllib.parse.quote(model, safe=""))
headers = {"Content-Type": "application/json"}
with open(prompt_file, encoding="utf-8") as fh:
    prompt = fh.read()
place = os.path.join(folder, os.path.splitext(os.path.basename(prompt_file))[0])
os.makedirs(place)

for name in ("miss-1", "write-1", "hit-1", "miss-2", "hit-2"):
    content = [{"text": prompt}]
    if not name.startswith("miss"):
        content.append({"cachePoint": {"type": "default"}})
    body = {"messages": [{"role": "user", "content": content}],
            "inferenceConfig": {"maxTokens": 256}}
    request = urllib.request.Request(url, json.dumps(body).encode("ascii"), headers)
    request.add_unredirected_header("Authorization", "Bearer " +
                                    os.environ["AWS_BEARER_TOKEN_BEDROCK"])
    with urllib.request.urlopen(request, timeout=300) as reply:
        answer = json.loads(reply.read().decode("utf-8"))
    for kind, value in (("request", dict(body, modelId=model)), ("response", answer)):
        path = os.path.join(place, "%s.%s.json" % (name, kind))
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(value, fh, indent=1)
    print(name, answer["usage"])
    time.sleep(1)
