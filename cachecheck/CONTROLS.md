# Is it the cache, or is this question just unstable?

Some answers changed in an earlier test. This check tells you if the cache is behind it. Each question that changed gets a partner that did not. Both are asked again and again, with the cache and without it, in alternating order.

## Try it

From the `cachecheck` folder, without a model:

```sh
llm-cachecheck-controls demo
```

The example has one pair of questions:

| Question | With the cache | Without the cache |
|---|---|---|
| Changed before | always one ranking | always a different ranking |
| Its partner | the same ranking | the same ranking |

Each question agrees with itself, and only the first one depends on the cache. The report counts this as `matched_repeatable_splits.affected_only: 1`.

## Use your own questions

1. Write a plan with your pairs. Start from the [example plan](examples/controls/plan.json).
2. Print the order of the requests:

   ```sh
   llm-cachecheck-controls schedule plan.json
   ```

3. Send the requests in that order and write one line per reply, like in the [example results](examples/controls/observations.jsonl).
4. Check them:

   ```sh
   llm-cachecheck-controls check plan.json observations.jsonl
   ```

| Exit code | Meaning |
|---|---|
| 0 | Nothing changed. |
| 1 | Something changed. Compare the two groups in the report. |
| 2 | A reply is missing, or the cache was not in the state it should be. |

Your server must report cached tokens. [Check that first](DOCTOR.md).

**More:** [how to collect the replies, all fields and limits](reference/CONTROLS.md)
