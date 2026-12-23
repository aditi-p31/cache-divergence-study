# Save calls for an offline check

Each script sends the same request to one provider, some with a cache hit and some with a miss.
It keeps the JSON of every request and response, so that `llm-cachecheck-hosted
--from-responses` can check them. See [reference/HOSTED.md](../../reference/HOSTED.md).

The scripts were run on 2026-12-22 against stand-in servers that were built from the providers'
documentation. They have not been run against a real provider.

| Script | Provider | Paid calls |
|---|---|---|
| `save_anthropic.py` | Anthropic Messages | 5 |
| `save_openai_chat.py` | OpenAI Chat Completions, GPT-5.6 and later | 5 |
| `save_openai_responses.py` | OpenAI Responses, GPT-5.6 and later | 5 |
| `save_azure.py` | Azure OpenAI Chat Completions | 5 |
| `save_bedrock.py` | Amazon Bedrock Converse, Anthropic Claude models | 5 |
| `save_deepseek.py` | DeepSeek Chat Completions | 4 |
| `save_gemini.py` | Google Gemini Interactions, observations only | 3 |
| `save_fireworks.py` | Fireworks Chat Completions, as an example of a compatible service | 4 |

```sh
export ANTHROPIC_API_KEY=...
python3 save_anthropic.py MODEL first-question.txt calls
python3 save_anthropic.py MODEL second-question.txt calls
llm-cachecheck-hosted --provider anthropic --from-responses calls
```

Each text file becomes one probe. The scripts need no package. They have no plan, no retry and no
limit, so an error ends them. They write no run file, so the check cannot know how many probes you
planned. The saved responses are complete and hold the ids that the
provider sent.
They make two misses and two hits. The default K of the command is the same. For K of 3, add
`miss-3` and `hit-3` to the list of names. In `save_deepseek.py` and `save_fireworks.py` also change
`"12"` to `"123"`. The check takes K from the file names.
If the check says that a difference has no second test, run the script again with the same text file
and another folder. Then move the folder of the probe into the first one, under the name `confirm`. See
"Check saved calls" in [reference/HOSTED.md](../../reference/HOSTED.md).
They limit an answer to 256 tokens. For a model that thinks first, raise that number.

An official SDK works as well. Save the fields you passed and the response as JSON under the same
file names. For Bedrock also keep `modelId` in the request file.

Offline the command follows the same provider rule as in a live run. For Gemini, for a compatible
service without an isolation field and for Bedrock with a model that is not Claude, it gives
observations and exit 2. A saved request must hold its prompt.

`chance.py` is not a save script. It measures how often the command reports a difference that is only
chance, with one test and with the second test, against a stand-in inside its own process. See "Chance" in [reference/HOSTED.md](../../reference/HOSTED.md).

To make the first real run of the command itself, see [FIRST_REAL_RUN.md](FIRST_REAL_RUN.md).
