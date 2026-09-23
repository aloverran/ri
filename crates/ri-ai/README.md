# ri-ai

LLM provider implementations. Turns `RequestOptions` into HTTP requests, sends them, and parses the SSE response stream into `StreamEvent`s.

Currently supports Anthropic (Messages API), Google Gemini (Cloud Code Assist API), and OpenAI Codex (ChatGPT Responses API).

## What's here

**anthropic** -- Builds Anthropic Messages API requests. Handles two auth modes: API key (`x-api-key` header) and OAuth (`Bearer` token with claude-code beta headers). For OAuth, tool names are mapped to/from Claude Code's PascalCase convention. Thinking configuration tracks Anthropic's split API: adaptive-effort mode for Opus 4.6+ and Sonnet 4.6+ (always on for Opus 5.5 and Fable), budget-tokens mode for older reasoning models (Haiku 4.5, Sonnet 4, Sonnet 4.5). The leading run of system messages is the system field and later ones go in place on models that take them; the earliest `Tools` block is the `tools` array and later ones become `tool_addition`/`tool_removal` blocks; every thinking block is replayed with `block_binding: drop_block`, and the API's `input_transformations` come back as deviations.

**gemini** -- Builds Google Cloud Code Assist requests. Three variants: `Cli` (cloudcode-pa.googleapis.com), `Antigravity` (daily sandbox endpoint for Gemini 3), and `ApiKey` (generativelanguage.googleapis.com). Handles Gemini's `thoughtSignature` requirement -- tool calls from other providers without valid signatures are converted to descriptive text. Thinking levels map to Gemini's `thinkingLevel` strings for Gemini 3, or `thinkingBudget` tokens for older models.

**openai_codex** -- OpenAI Codex via the ChatGPT Responses API (`chatgpt.com/backend-api/codex/responses`). Device-code login via auth.openai.com: the user enters a short code from any device while ri polls for approval. Uses the Responses API format: on Responses-Lite models (gpt-6, gpt-5.6) the tools and the system text travel as developer items at the head of `input`; on gpt-5.5 as `instructions` and top-level `tools`. Encrypted reasoning items replay verbatim.

**turn** -- `Turn`: call a provider and accumulate the streamed response into a `Reply` (content blocks, usage, and the deviations between the context and what the model read). Thin wrapper over `LlmProvider::stream()` + `StreamAccumulator`. The fundamental "call the LLM once" building block.

**projection** -- The pieces of projecting a context onto a request that every provider shares: the leading system run, the envelope for a system message on a model without a system role, the text form of a foreign thinking block.

**registry** -- Provider factories, model catalog, and resolution. `all_providers()`, `resolve(model_id)`, `available_model_ids()`. Code-defined, no JSON config.

**sse** -- Shared SSE parser used by all providers. Handles standard SSE framing (event/data fields, blank-line delimiters), partial chunks, CRLF normalization. Each provider interprets the parsed `SseEvent` payloads independently.

**creds** -- Credential persistence. OAuth tokens stored in `~/.ri/auth.json` with per-provider sections. Refresh/access tokens with expiry tracking.

**gemini_auth** -- Google OAuth PKCE flows and project discovery.

## Depends on

ri. External: reqwest, tokio, serde, futures, bytes, sha2, rand, base64, chrono, uuid, async-stream.
