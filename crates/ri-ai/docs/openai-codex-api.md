# OpenAI Codex API Reference

Internal reference for ri's OpenAI Codex provider (`openai-codex`).

This documents the reverse-engineered API surface used by `ri-ai/src/openai_codex.rs`,
plus probing results for prompt caching and model discovery behavior.

Last updated: 2026-02-25.

## Endpoint

Primary streaming endpoint:

```
POST https://chatgpt.com/backend-api/codex/responses
```

Notes from probing:
- `stream` must be `true` in the request body.
- `store` must be `false` in the request body.
- Non-conforming requests are rejected with HTTP 400.

Observed 400 responses:
- `{"detail":"Stream must be set to true"}`
- `{"detail":"Store must be set to false"}`

## Authentication

ri uses OpenAI's device-code flow against the ChatGPT auth service, the same
flow as `codex login --device-auth`. No browser needs to reach the machine
running ri.

Auth constants in `openai_codex.rs`:
- Client ID: `app_EMoamEEZ73f0CkXaXp7hrann`
- User code request: `POST https://auth.openai.com/api/accounts/deviceauth/usercode` with `{"client_id"}`
  -> `{"device_auth_id", "user_code", "interval"}` (`interval` arrives as a string, seconds)
- Verification page shown to the user: `https://auth.openai.com/codex/device`
- Poll: `POST https://auth.openai.com/api/accounts/deviceauth/token` with `{"device_auth_id", "user_code"}`
  -> 403 `deviceauth_authorization_pending` until approved (404 also treated as pending);
  200 `{"authorization_code", "code_challenge", "code_verifier"}` once approved
- Token URL: `https://auth.openai.com/oauth/token`, form-encoded `grant_type=authorization_code`
  with the server-issued `code_verifier` and `redirect_uri=https://auth.openai.com/deviceauth/callback`
- Poll timeout: 15 minutes (client-side; the server does not report an expiry)

Probed 2026-09-12: the usercode endpoint answers from a GCP datacenter IP without a
Cloudflare challenge; only the interactive `/oauth/authorize` HTML page is challenged.

### Token Storage

Credentials are stored at:

```
~/.ri/openai_codex_auth.json
```

Format:

```json
{
  "access_token": "<jwt>",
  "refresh_token": "<token>",
  "expires": 1771999999000,
  "project_id": null,
  "email": null
}
```

`expires` is epoch-ms with a 5-minute early-refresh buffer applied.

### Account ID Header (JWT claim)

The API requires a `chatgpt-account-id` header. ri derives this from the access
JWT claims object at key `"https://api.openai.com/auth"`, then reads
`"chatgpt_account_id"` from that object.

Implemented extraction:

```json
payload["https://api.openai.com/auth"]["chatgpt_account_id"]
```

## Model Discovery

Model listing endpoint:

```
GET https://chatgpt.com/backend-api/codex/models?client_version=<x.y.z>
```

Important behaviors:
- `client_version` query param is required.
- Without it, server returns 400 with a missing query-field error.

Probed behavior (2026-09-12), ChatGPT `plus` account:
- The server hides every model whose `minimal_client_version` exceeds the query value.
  `client_version=0.120.0` returns only a hidden review model; `0.160.0` and anything
  higher (tested through `9.9.9`) return the full set. Query with a high version.
- Listed (`visibility: list`), in server priority order, all `context_window: 272000`,
  `input_modalities: [text, image]`:
  - `gpt-6-astra` "GPT-6-Astra", min client 0.153.0, efforts low..max (+`ultra` in the catalog)
  - `gpt-5.6-sol` "GPT-5.6-Sol", min client 0.144.0, efforts low..max (+`ultra`)
  - `gpt-5.6-terra` "GPT-5.6-Terra", min client 0.144.0, efforts low..max (+`ultra`)
  - `gpt-5.6-luna` "GPT-5.6-Luna", min client 0.144.0, efforts low..max
  - `gpt-5.5` "GPT-5.5", min client 0.124.0, efforts low..xhigh
- Hidden: `gpt-reserve`, `codex-auto-review`.
- The GPT-5.6 and GPT-6 rows report `max_context_window: 872000` alongside
  `context_window: 272000`; ri uses 272000.
- Old ids (`gpt-5.2`, `gpt-5.2-codex`, `gpt-5.3-codex`, `gpt-5.4`) are refused on
  `/codex/responses` with `The '<id>' model is not supported when using Codex with a ChatGPT account.`
- `ultra` is not an API effort. `/codex/responses` answers
  `Invalid value: 'ultra'. Supported values are: 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', and 'max'.`
  In the Codex CLI source `ReasoningEffort::Ultra` drives a multi-agent mode, not the request.
- `max` is refused by `gpt-5.5` (`Supported values are: 'none', 'low', 'medium', 'high', and 'xhigh'`)
  and accepted by the other four.
- Catalog flags `tool_mode: code_mode_only` and `use_responses_lite: true` on the newer
  rows govern the Codex CLI's own tool router and an opt-in internal header; plain
  function tools work on every listed model without either.

## Models Exposed by ri

`openai_codex.rs` registers the five listed models above with the server's display
names. Each carries a `maximum_reasoning_effort` (`max`, or `xhigh` for `gpt-5.5`).

## Streaming Request

### Required Headers

```
Authorization: Bearer <access_token>
chatgpt-account-id: <account_id_from_jwt>
(no OpenAI-Beta header on the HTTP path)
Content-Type: application/json
Accept: text/event-stream
```

### Important Optional Header

```
session-id: <prompt_cache_key>
thread-id: <prompt_cache_key>
```

`session-id` (with `thread-id`, both the `prompt_cache_key`) is critical for consistent prompt caching behavior (details below).

### Typical Request Body

```json
{
  "model": "gpt-5.3-codex",
  "store": false,
  "stream": true,
  "instructions": "<system prompt>",
  "input": [
    { "role": "user", "content": [ { "type": "input_text", "text": "Hello" } ] }
  ],
  "text": { "verbosity": "medium" },
  "include": ["reasoning.encrypted_content"],
  "tool_choice": "auto",
  "parallel_tool_calls": true,
  "tools": [
    {
      "type": "function",
      "name": "read",
      "description": "Read a file",
      "parameters": { "type": "object", "properties": { "path": { "type": "string" } }, "required": ["path"] },
      "strict": null
    }
  ],
  "reasoning": {
    "effort": "medium",
    "summary": "auto"
  },
  "prompt_cache_key": "<stable_key>"
}
```

### Request Field Notes

- System prompt is sent via top-level `instructions`, not as a `role:"system"` input item.
- `include: ["reasoning.encrypted_content"]` enables encrypted reasoning payload replay.
- `reasoning` can be omitted; ri sends it when thinking is enabled.
- `text.verbosity` is accepted by this endpoint (`low|medium|high`).
- `prompt_cache_key` is accepted but not sufficient alone for reliable caching on
  newer codex models (see cache section).
- `max_tokens` from ri `RequestOptions` is currently not forwarded in this provider.

## Thinking Level Mapping (ri -> Codex)

When `thinking != Off`, ri sends:

```json
"reasoning": { "effort": "<mapped>", "summary": "auto" }
```

Mapping:
- `ThinkingLevel::Low` -> `effort: "low"`
- `ThinkingLevel::Medium` -> `effort: "medium"`
- `ThinkingLevel::High` -> `effort: "high"`
- `ThinkingLevel::XHigh` -> the model's `maximum_reasoning_effort` (`max`, or `xhigh` on `gpt-5.5`)
- `ThinkingLevel::Off` -> omit `reasoning`

## ri Message Conversion

ri converts conversation history into Responses API `input` items.

### User role

- Text -> `{"type":"input_text","text":...}`
- Blob -> `{"type":"input_image","image_url":"data:<mime>;base64,..."}`

### Assistant role

Each assistant block is rebuilt into its item from its canonical fields and its `openai-responses` facet (see `block-facets.md`):

- Thinking -> `type:"reasoning"` with the facet's `id` and `encrypted_content`, and the block's text split back into its `summary` parts by `summary_part_byte_lengths`. A block without `encrypted_content` goes as labeled text.
- Text -> `type:"message"` with `output_text` content, the facet's `id`, and `status: "completed"`.
- ToolUse -> `type:"function_call"` with the block id as `call_id`.
- An unparsed block -> the item as OpenAI sent it.
- Another API's server call -> labeled text.

### Tool results

A ToolResult becomes `type:"function_call_output"` using `call_id`.

## Tool Call ID Semantics

Codex uses two ids for a function call: `call_id`, which pairs the call with its output, and the item `id` (`fc_...`). ri uses `call_id` as the block's id and keeps the item `id` in the facet. Requests send calls without the item `id`, the form the live API has accepted.

## Streaming Response Format (SSE)

Codex Responses SSE places the event discriminator in JSON `data.type`.
The SSE `event:` line is not used for dispatch.

### Event Types handled by ri

Error path:
- `error`
- `response.failed`

Lifecycle:
- `response.created` (the served model)
- `response.output_item.added` (starts the live events)
- `response.output_item.done` (the finished item, from which ri builds the block)

Reasoning:
- `response.reasoning_summary_text.delta`
- `response.reasoning_summary_part.added`

Text:
- `response.output_text.delta`
- `response.refusal.delta`

Function arguments:
- `response.function_call_arguments.delta`

Terminal:
- `response.done`
- `response.completed`
- `response.incomplete` (stop reason `max_output_tokens` or `content_filter`)

A set of known events that carry nothing ri reads is skipped silently. Any other event type is logged as a warning and skipped.

### Typical Item Sequence

For a simple text reply:
1. `response.output_item.added` (`item.type = "message"`)
2. one or more `response.output_text.delta`
3. `response.output_item.done` (message)
4. `response.completed`/`response.done` with usage

For a tool call:
1. `response.output_item.added` (`item.type = "function_call"`)
2. one or more `response.function_call_arguments.delta`
3. optional `response.function_call_arguments.done`
4. `response.output_item.done` (function_call)
5. `response.completed`/`response.done`

For reasoning summaries:
1. `response.output_item.added` (`item.type = "reasoning"`)
2. one or more `response.reasoning_summary_text.delta`
3. optional `response.reasoning_summary_part.done` separators
4. `response.output_item.done` (reasoning item, includes encrypted content)

## Usage Mapping

ri reads usage from terminal response events:

```json
"usage": {
  "input_tokens": 7489,
  "input_tokens_details": { "cached_tokens": 0 },
  "output_tokens": 883,
  "output_tokens_details": { "reasoning_tokens": 661 },
  "total_tokens": 8372
}
```

Mapped to ri `Usage`:
- `input_tokens` <- `usage.input_tokens`
- `output_tokens` <- `usage.output_tokens`
- `cache_read_tokens` <- `usage.input_tokens_details.cached_tokens`
- `cache_write_tokens` <- `0` (field not exposed by this API)
- `extras` <- full `usage` object

## Retry and Error Behavior in ri

`openai_codex.rs` retries retryable failures with exponential backoff:
- Retry statuses: `429, 500, 502, 503, 504`
- Retry attempts: up to 3 retries (4 total attempts)
- Delays: `1000ms`, `2000ms`, `4000ms`

Rate-limit detection:
- HTTP 429, or
- error code/type containing `usage_limit` or `rate_limit`

## Prompt Caching Reverse Engineering (2026-02-25)

The probes below were run against the envelope ri sent in February 2026: a lone `session_id` header and no `thread-id`. The provider now sends `session-id` and `thread-id`, both equal to `prompt_cache_key`; the header names in the tables record what was tested then, not what is sent now.

### Problem Statement

Observed in ri:
- `gpt-5.3-codex` repeatedly reported `cached_tokens: 0`
- even when sending identical long prompts across turns.

### Hypothesis

Caching needed additional conversation identity beyond prompt text,
likely via header(s) used by official Codex clients.

### Cross-check with open-source Codex CLI

Open-source Codex code paths show both of these are sent per conversation:
- body `prompt_cache_key = conversation_id`
- headers `session-id` and `thread-id` = `prompt_cache_key`

That indicated ri was missing at least one required signal.

### Probe Method

- Direct calls to `https://chatgpt.com/backend-api/codex/responses`
- Same model + same long prompt, repeated twice per case
- Cases:
  - no cache identifiers
  - `prompt_cache_key` only
  - `session_id` only
  - both
- Measured `usage.input_tokens_details.cached_tokens`

### Probe Results

Representative runs (fresh random prompt per model/case):

`gpt-5.3-codex`
- none: `[0, 0]`
- `prompt_cache_key` only: `[0, 0]`
- `session_id` only: `[0, >0]`
- both: `[0, >0]`

`gpt-5.2-codex`
- none: `[0, 0]`
- `prompt_cache_key` only: `[0, 0]`
- `session_id` only: `[0, >0]`
- both: `[0, >0]`

`gpt-5.2`
- none: `[0, 0]`
- `prompt_cache_key` only: mostly `[0, 0]` (occasional hit observed)
- `session_id` only: `[0, >0]`
- both: `[0, >0]` (or immediate hit if same session already warmed)

### Conclusion

For Codex Responses API, stable `session_id` is the primary lever for reliable
prompt cache hits. `prompt_cache_key` alone is not reliably effective.

Using both is recommended to match official client behavior.

### Additional Observations

- First request on a fresh session is typically uncached.
- Second identical request on same session usually reports large cached token counts.
- Cached token counts are coarse and often aligned in large chunks.
- Cache behavior can look non-deterministic without explicit session identity.

## ri Implementation Notes

Current ri Codex implementation should do all of the following per turn:
- Derive a stable conversation key (ri now uses earliest non-system message ID).
- Send that key as body `prompt_cache_key`.
- Send that same key as header `session_id`.

This mirrors official Codex client behavior and fixes the persistent
`cached_tokens = 0` symptom for `gpt-5.3-codex` in repeated-turn workloads.

## Debugging Checklist

If cache reads stay at zero:
1. Confirm request includes `session_id` header and it is stable across turns.
2. Confirm request includes `prompt_cache_key` (recommended, even if not sufficient alone).
3. Confirm prompt prefix is truly identical across repeated requests.
4. Confirm `stream=true` and `store=false` (server constraints).
5. Inspect terminal usage event (`response.completed`/`response.done`) and read
   `input_tokens_details.cached_tokens` from raw JSON.
6. Probe with a long prompt (short prompts may not show meaningful cache deltas).

If model discovery seems inconsistent:
1. Query `/backend-api/codex/models?client_version=<version>`.
2. Check model `minimal_client_version` behavior (notably for `gpt-5.3-codex`).
3. Validate direct `/codex/responses` execution separately from model-list visibility.

## Known Unknowns

Not yet fully characterized:
- Exact server-side cache key algorithm.
- Cache retention TTL and invalidation policy.
- Precise interplay between account-level cache and explicit session-keyed cache.
- Billing semantics for cached tokens on chatgpt.com Codex backend.
