# API features ri does not use

What the Anthropic, Gemini, and OpenAI APIs offer that ri neither shows nor uses, as of October 2026. Each entry says what ri does with the data today. Remove an entry when ri starts to use the feature.

## Display requirements ri does not meet

Two of the server tools ri declares by default come with rules for how their output reaches a person. These are requirements, not options.

| Tool | Requirement | What ri does today |
|------|-------------|--------------------|
| Anthropic web search | When API output is shown directly to end users, its citations to the original sources must be shown. | Stores Claude's citations in the `citations` facet and sends them back. The transcript does not show them. |
| Gemini Grounding with Google Search | Grounded results may be shown only with their Search Suggestions, to the user who sent the prompt. The terms bar caching, analyzing, or otherwise learning from grounded results and suggestions, with limited storage exceptions such as the user's own chat history. | Does not read or show the suggestions. Stores the search parts with no end date, and sends them to other models as text when a context moves to another provider. |

Rendering Claude's citations needs only the transcript, because the facet already holds them. Meeting Google's terms needs the suggestions widget in the transcript and a decision on storage and reuse, or Google Search turned off.

## Anthropic Messages

| Feature | What ri does today |
|---------|--------------------|
| Code execution (`code_execution_20250825`, `code_execution_20260521`) and the dynamic search filtering that runs inside it | Not declared. Every call failed on the operator's account with `too_many_requests`, on every model and version measured. |
| The `container` field that code execution returns and expects back | Not read and not sent. Only code execution needs it. |
| Web search options: `user_location`, `allowed_domains`, `blocked_domains`, `max_uses` | Not sent. Search runs with the API's defaults. |
| Web fetch options: `max_content_tokens`, `max_uses`, `citations` | Not sent. Fetched pages arrive whole and stay in the context. |
| Redacted thinking | Kept and sent back. The transcript shows nothing for it. |
| Usage summed across server iterations (`message_delta` usage, `usage.iterations`) and the `server_tool_use` request counts | ri records the input and cache counts of the last request's prompt and sums the output. The API's own totals are not read. |
| Citations of document types (`char_location`, `page_location`, `content_block_location`, `search_result_location`) | Not modeled. ri sends no documents with citations enabled. If one arrives, the rebuild check records the loss. |

## Gemini generateContent

| Feature | What ri does today |
|---------|--------------------|
| `groundingMetadata`: the sources, and the supports that tie each text span to a source | Not read. The search parts themselves are kept and sent back. The suggestions widget is covered above. |
| `urlContextMetadata` | Not read. |
| `continuationToken` for a reply cut at the output limit | Not used. ri reports `PauseTurn` on `CONTINUATION` and `MaxTokens` on `MAX_TOKENS`, and the turn ends. Continuing on `MAX_TOKENS` would remove the output limit. |
| `finishMessage` on a stop that is not a refusal | Not read. |
| Server tools on Cloud Code Assist and Antigravity | Not declared. ri has no credentials to measure them. Only the API-key variant declares search, code execution, and URL context. |
| Search results in a form another model can read | The search results are only inside the part's encrypted signature. Another model gets only the search-suggestions widget as text. |

## OpenAI Responses (Codex backend)

| Feature | What ri does today |
|---------|--------------------|
| Hosted tools (web search, code interpreter, file search, MCP) | Not declared. An item of such a type is kept as an unparsed block and sent back verbatim, unverified, because the account rejects every model. |
| Refusal parts | Merged into the message text. |
| URL citation annotations | Not read. A message with annotations records a rebuild difference. |
| Raw reasoning `content` | Not read. The backend has sent `content: []` on every stored item. |
| `logprobs` | Not read. |
| `phase` (`commentary` or `final_answer`) | Stored in the facet. Not shown and not sent back. |
| `cache_write_tokens` | Always recorded as 0. From `input_tokens_details`, only `cached_tokens` is read, as `cache_read_tokens`. |
| The `openai-model`, `x-codex-turn-state`, and `x-reasoning-included` headers, and the `response.metadata` event | Not read. |

## Every API

| Feature | What ri does today |
|---------|--------------------|
| The served model differs from the requested one | Logged as a warning. `DeviationKind::ModelSubstituted` exists, but nothing emits it. |
| Live progress of a server call while a turn runs | ri-web shows each server call once its block finishes. The API's intermediate events are not shown. |
