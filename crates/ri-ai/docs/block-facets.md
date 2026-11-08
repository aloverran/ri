# Provider block facets

A content block holds ri's canonical content: the text, the thinking summary, the call and its input. Everything an API needs back on a later request, and that the canonical fields cannot hold, goes in a facet on the block's `meta`. Each wire format owns one facet key. A facet field is an intentional field named after the wire, such as `signature`. It is never a copy of the whole value the API sent. The one kind that holds the API's value whole is `unparsed_block`.

Every facet is read as a typed struct through `HasMeta::facet`. A facet that fails to parse is logged as a warning, naming the message and block, and then read as absent. The block then goes as it would to a model without that facet.

## Facets

### `anthropic-messages` (`AnthropicBlockFacet`)

| Field | Holds |
|-------|-------|
| `model` | The model that served the reply, as `message_start` names it. |
| `organization_id` | The organization that served the reply, as the response's `anthropic-organization-id` header names it. |
| `signature` | The `signature` of a `thinking` block. |
| `redacted_thinking_data` | The `data` of a `redacted_thinking` block. A thinking block that holds it goes back as `redacted_thinking`. |
| `id` | The `id` of a `server_tool_use` block. |
| `tool_use_id` | The `tool_use_id` of a server tool's result block. |
| `encrypted_fields_by_pointer` | Every string field named `encrypted_*` in the block, by its JSON Pointer into the content block: the encrypted page of a search result, a citation's `encrypted_index`. |
| `rebuild_difference` | See below. |

Every thinking, server, and unparsed block carries one. A text or tool-use block carries one only when it holds encrypted citation data or its rebuild differed.

### `gemini-generate-content` (`GeminiBlockFacet`)

| Field | Holds |
|-------|-------|
| `model` | The model that served the reply, as the response's `modelVersion` names it, or the requested model when no chunk names one. |
| `thought_signature` | The part's `thoughtSignature`. |
| `id` | The id of a server part, which pairs a call with its result. |
| `id_generated_by_ri` | The API sent the call without an id, so ri generated one (`{name}_{responseId}_{n}`). The rebuilt part leaves it out. Stored only when true. |
| `rebuild_difference` | See below. |

Every thinking, server, media, and unparsed block carries one. A text or call block carries one when its part was signed, when ri generated the call's id, or when its rebuild differed.

### `openai-responses` (`OpenAIBlockFacet`)

| Field | Holds |
|-------|-------|
| `model` | The model that served the reply, as `response.created` names it. |
| `id` | The item's `id`: `rs_` for reasoning, `msg_` for a message, `fc_` for a function call. |
| `status` | The item's `status`. |
| `encrypted_content` | A reasoning item's `encrypted_content`, which holds the reasoning itself. |
| `summary_part_byte_lengths` | The length in UTF-8 bytes of each part of a reasoning summary. The block's text joins the parts with a blank line, and a part may hold blank lines of its own. |
| `phase` | A message's `phase`: `commentary` or `final_answer`. Stored, not sent back. |
| `namespace` | A function call's `namespace`. Stored, not sent back. |
| `rebuild_difference` | See below. |

Every reasoning, message, function-call, and unparsed block carries one.

### `citations` (`citations::Citations`)

A shared facet: any provider whose API cites writes it. It lists the web passages a text block cites, each with `cited_text`, `url`, and `title`. Anthropic's `encrypted_index` for each citation lives in the Anthropic facet, so another API's citations never go to Anthropic.

## The rebuild check

Each provider has one function that builds the wire form of a block from its kind and facet: `build_wire_block` (Anthropic), `build_part` (Gemini), `build_item` (OpenAI). Projection and the rebuild check both call it, so no second conversion exists.

When a block finishes streaming, the provider normalizes what the API sent, parses it into a kind and a facet, rebuilds it, and compares the two with `json_difference::find_json_difference`. Normalization removes only values that mean the same thing, such as `citations: []` or a direct `caller`. A difference means ri does not model something the API sent. The provider then:

- logs a warning that names the block type and each difference, and
- stores the difference text in the facet's `rebuild_difference`.

Each later request that sends the block to its own API records a `BlockChangedByRebuild` deviation, because the model reads ri's form, not the original.

## What goes back natively

A provider sends a block in its API's own form only when the facet proves the target can read it. Otherwise it sends a labeled text form, or leaves the block out, and records a deviation.

**Anthropic.**
- Thinking goes natively in a message that goes as an assistant message, when its facet holds a non-empty signature or redacted data from a model the target reads (`reads_thinking_from`). Otherwise it goes as `[thinking: ...]` text, or is dropped when empty.
- A server call goes natively when its call and result are both in the message. The API refuses a call without its result, with one exception: a reply that calls a client tool beside a server tool stops for the client call, and the API runs the server call at the start of the next reply. Such a call goes as its own assistant message right before the reply that holds its result, or at the end of the request while no reply holds it, so the API runs it now (`ServerCallMovedToLaterReply`). A call left without a result after a later assistant message goes as text with a note that it may not have run.
- Encrypted fields go back only to the organization that produced them. The request's organization is the `anthropic-organization-id` header Anthropic last sent for its credential, or of a `GET /v1/models` for a credential no reply has named yet. A server call whose result records another organization, or none, goes as text with its result (`ServerCallDemotedToTextForOrganizationMismatch`), and a text block with such citations goes without them (`CitationsDroppedForOrganizationMismatch`). An unparsed block goes only to its own organization. When the lookup fails, every block with encrypted fields goes as text.
- Another API's server call goes as text (`ServerCallDemotedToText`). Another API's unparsed block is left out (`UnparsedBlockDropped`). A blob in an assistant message goes as a placeholder, because the API refuses an image there.

**Gemini.**
- A thinking block goes natively only to the model in its facet, and only when the facet holds a `thought_signature`. Gemini usually signs the call or text part after the thinking instead, so the model's own unsigned thinking is left out: that signature carries the turn's reasoning. When no part of the message carries a signature, the drop is recorded as `ThinkingDropped`. Another model's thinking goes as `[thinking: ...]` text.
- Every complete call and result pair goes natively, whichever model made the call, except on Antigravity. The pair carries its id unless the facet marks it `id_generated_by_ri`. On Gemini 3 and later, when the first call of a message has no Gemini signature, it carries `skip_thought_signature_validator`.
- Server parts go natively only on the API-key variant, only to the model that wrote them, and only all together: every server part of the message has its id, and every call has its result. Otherwise every server part of the message goes as text.
- Media the model wrote goes back as `inlineData` with its `displayName`.

**OpenAI.**
- A reasoning block goes natively in an assistant message whose facet holds `encrypted_content`, whatever the target model: the server decides whether another model reads it. The summary is split back into its parts by `summary_part_byte_lengths`.
- Messages go as `completed` and without `phase`; calls go without `id`, `status`, and `namespace` (`limit_to_confirmed_fields`). The live API has accepted only that form so far.
- An unparsed item goes back verbatim to OpenAI only.

Gemini and OpenAI join each run of adjacent assistant text blocks without their own facet into one text (`projection::join_foreign_text_runs`), because Anthropic splits one answer into many blocks around its citations. Anthropic sends its blocks as they are.
