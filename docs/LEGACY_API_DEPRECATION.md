# Legacy conversation API deprecation

The production frontend has used `/api/harness/*` for conversation creation,
listing, deletion, runs, cancellation, resume and event streaming since the
`feat/harness-product-v2` release line. The older `ConversationAssistant` path
is retained only for compatibility.

## Scope

Deprecated OpenAPI operations:

- `POST /api/trip/conversations`
- `GET /api/trip/conversations`
- `GET /api/trip/conversations/{id}`
- `DELETE /api/trip/conversations/{id}`
- `POST /api/trip/conversations/{id}/messages/stream`

Plan guide/weather maintenance and attachment endpoints under `/api/trip` are
not deprecated yet because they are service operations shared by the Harness UI.
The stateless `/api/trip/plan` endpoint remains a supported debugging API.

## Removal gate

The compatibility orchestration may be removed after all of the following are
true for one release:

1. repository and deployed-client traffic contain no calls to the deprecated
   message-stream endpoint;
2. Harness create/run/resume/cancel/delete integration tests are green;
3. plan guide, weather and attachment operations have dedicated non-legacy
   routes or an explicitly retained service namespace;
4. release notes identify the replacement operations.

Until those gates pass, fixes to planning policy belong in the Harness path;
the legacy implementation receives security and data-integrity fixes only.
