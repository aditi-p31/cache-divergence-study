# Let your coding agent check the cache

Ask your agent "Does prompt caching change the answers of my server?" and it picks the right CacheCheck command, runs it and explains the result. The skill works in Claude Code, Codex, Cursor, Gemini CLI, GitHub Copilot, OpenCode and other agents that read the open [Agent Skills](https://agentskills.io) format.

## Install it

**Claude Code:**

```sh
claude plugin marketplace add aditi-p31/cache-divergence-study
claude plugin install cachecheck@aditi-p31-cachecheck
```

**Most other agents.** You need Node.js:

```sh
npx skills add aditi-p31/cache-divergence-study --skill check-prompt-cache-answers -g
```

**By hand.** Copy the folder [`skills/check-prompt-cache-answers`](../skills/check-prompt-cache-answers) to:

| Agent | Folder |
|---|---|
| Codex, Cursor, Gemini CLI, GitHub Copilot, OpenCode, Zed | `~/.agents/skills/` |
| Claude Code | `~/.claude/skills/` |

## Then ask

- "My eval gives another score each time at temperature 0. Is it the prompt cache?"
- "Can I leave prefix caching on in our vLLM server?"
- "Check my Ollama model for this, but only quickly."
- "Is the new llama.cpp build safe to ship?"

## What it may do

It asks you before it installs CacheCheck, sends a paid call or changes how your server is started. It has no code of its own: it is [one text file](../skills/check-prompt-cache-answers/SKILL.md) that you can read first.

The Claude Code lines were run with version 2.1.223. The other lines come from the documentation of [`skills`](https://github.com/vercel-labs/skills) and of the agents, read on 2026-12-22.
