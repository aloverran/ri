# ri

Core types, traits, and storage for ri. This is the foundation crate that all other ri crates depend on.

## Modules

**model** -- The core data model. `Message` and `Context` are the two primitives: a message is an immutable content blob, a context is an immutable object (ordered message list + parent links + metadata, forming a DAG). Also: `Ref` (a named, mutable pointer to a context), `MessageId`, `ContextId`, `RefId` (ID newtypes), `Role`, `Usage`, `StopReason`, and the content block: `ContentBlock` is a `BlockKind` (text, thinking, tools, blob, tool use, tool result, error, server call, unparsed block) plus an optional `meta` for facets, whose schemas this crate never interprets. Freshly generated IDs are prefixed by type (`msg_`, `ctx_`) so they're distinguishable at a glance; the prefix is a convention applied at generation time, not a parsed structure.

**store** -- Persistence. `Pool` (in-memory message/context store), `Session` (named pointer to a context), `SessionHeader`, `Store` (pool + JSONL file management: load, write, checkpoint).

**stream** -- `StreamEvent`: normalized incremental events from any LLM provider during response streaming. A provider streams one block at a time: a Start event, its deltas, then a `BlockEnd` that carries the finished block.

**accumulator** -- `StreamAccumulator`: pure state machine that converts `StreamEvent`s into a `Reply`: the blocks, usage, stop reason, and deviations. It keeps the partial block of a stream that breaks mid-block, and turns a tool call cut off mid-stream into an error block, never a runnable call.

**provider** -- Contracts for LLM providers and tools. `Model`, `ModelCost`, `ThinkingLevel`, `LlmProvider` trait, `RequestOptions`, `ApiError`, `EventStream`, `AuthMethod`, `Tool` trait, `ToolSchema`, `ToolOutput`.
