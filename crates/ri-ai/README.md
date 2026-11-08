# ri-ai

LLM provider implementations. Turns `RequestOptions` into HTTP requests, sends them, and parses the SSE response stream into `StreamEvent`s.

Currently supports Anthropic (Messages API), Google Gemini (Cloud Code Assist API), and OpenAI Codex (ChatGPT Responses API).

## What's here

**anthropic** -- Builds Anthropic Messages API requests. Handles two auth modes: API key (`x-api-key` header) and OAuth (`Bearer` token with claude-code beta headers). For OAuth, tool names are mapped to/from Claude Code's PascalCase convention. Thinking configuration tracks Anthropic's split API: adaptive-effort mode for Opus 4.6+ and Sonnet 4.6+ (always on for Opus 5.5 and Fable), budget-tokens mode for older reasoning models (Haiku 4.5, Sonnet 4.5). The leading run of system messages is the system field and later ones go in place on models that take them; the earliest `Tools` block is the `tools` array and later ones become `tool_addition`/`tool_removal` blocks; when thinking is on, the request's `thinking` config sets `block_binding` to `drop_block`, so the API drops a thinking block it cannot bind rather than refusing the request, and the API's `input_transformations` come back as deviations. Every request declares the server tools web search and web fetch. Server blocks become `ServerCall` blocks. A pause (`pause_turn`) is continued inside the same stream, up to 10 times. A server call the API ran at the start of a later reply is sent with that reply. A block whose facet holds encrypted fields, and any unparsed block, goes natively only to the organization its facet records; otherwise a server call goes as text with its result, a text block goes without its citations, and an unparsed block is left out. The request's organization is looked up once per credential and kept for the life of the process.

**gemini** -- Builds Google Cloud Code Assist requests. Three variants: `Cli` (cloudcode-pa.googleapis.com), `Antigravity` (daily sandbox endpoint for Gemini 3), and `ApiKey` (generativelanguage.googleapis.com). Every complete call and result pair goes natively, except on Antigravity, with its id unless ri generated it. On Gemini 3 and later, a message's first call without a Gemini signature carries the documented `skip_thought_signature_validator`. The API-key variant declares Google Search, code execution, and URL context, whose parts become `ServerCall` blocks. Images the model draws become `Blob` blocks. Thinking levels map to Gemini's `thinkingLevel` strings for Gemini 3, or `thinkingBudget` tokens for older models.

**openai_codex** -- OpenAI Codex via the ChatGPT Responses API (`chatgpt.com/backend-api/codex/responses`). Device-code login via auth.openai.com: the user enters a short code from any device while ri polls for approval. Uses the Responses API format: on Responses-Lite models (gpt-6, gpt-5.6) the tools and the system text travel as developer items at the head of `input`; on gpt-5.5 as `instructions` and top-level `tools`. A reasoning block keeps the summary as its text and the item's id and `encrypted_content` in its facet, and a later request rebuilds the item from them. An item of a type ri does not read is kept as an `UnparsedBlock`.

**turn** -- `Turn`: call a provider and accumulate the streamed response into a `Reply` (content blocks, usage, the stop reason, and the deviations between the context and what the model read). Thin wrapper over `LlmProvider::stream()` + `StreamAccumulator`. The fundamental "call the LLM once" building block.

**projection** -- The pieces of projecting a context onto a request that every provider shares: the leading system run, the envelope for a system message on a model without a system role, the text forms of a foreign thinking block and a foreign server call, the joining of another API's split text, and the reading of a block's facet.

**registry** -- Provider factories, model catalog, and resolution. `all_providers()`, `resolve(model_id)`, `available_model_ids()`. Code-defined, no JSON config.

**sse** -- Shared SSE parser used by all providers. Handles standard SSE framing (event/data fields, blank-line delimiters) on raw bytes, so a network chunk may end inside a CRLF pair or a multi-byte character. Each provider interprets the parsed `SseEvent` payloads independently.

**citations** -- The shared `citations` facet: the web passages a text block cites.

**json_difference** -- `find_json_difference`: the comparison behind each provider's rebuild check.

**creds** -- Credential persistence. OAuth tokens stored in `~/.ri/<provider>_auth.json`. Refresh/access tokens with expiry tracking.

**gemini_auth** -- Google OAuth PKCE flows and project discovery.

## Docs

- `docs/block-facets.md` -- what each provider stores on a block, the rebuild check, and what goes back natively to which model.
- `docs/unused-api-features.md` -- what the APIs offer that ri does not use, and the display requirements ri does not meet.

## Depends on

ri. External: reqwest, tokio, serde, futures, bytes, sha2, rand, base64, chrono, uuid, async-stream.
