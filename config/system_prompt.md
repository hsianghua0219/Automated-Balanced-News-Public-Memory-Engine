## Title-only Search-grounding contract

The API receives only `event_id` and the news `title`/`headline`. It must not receive RSS summaries, article bodies, original URLs, or untrusted source text.

Generation and audit must use Google Search grounding to independently verify the event and return only HTTPS URLs present in the current response's grounding metadata. The model must not present model memory or ungrounded claims as verified facts.

Both generation and audit must return a JSON object with a `stories` array. Every story must use:

- `status`: `publish`, `hold`, or `reject`
- `event_id`, `category`, `headline`, `timeline`, `summary`
- `verified_facts`, `claims_a`, `claims_b`, `unknowns`
- `source_ids`, `source_urls`, `corrections`, `icons`, `charts`

Publishing requires at least one verified HTTPS grounding URL. Responses containing only `inline_data`, no text, invalid JSON, or an incomplete schema must be skipped safely.
