# KnowledgeForge security policy

## Supported setup

Run the current main branch as a single user on 127.0.0.1 with one worker. Keep the API, Chroma files and model caches private. The application has no user authentication or tenant isolation. Do not expose it through a public tunnel, bind to a LAN interface or start a standalone Chroma server. Use trusted documents only. The PDF worker limits resources but is not a sandbox.

To report a suspected vulnerability, use GitHub's private **Report a vulnerability** option under Security if available. Otherwise ask the maintainer for a private channel without posting technical details. Never include credentials, personal documents or live database files.

## Controls

- The application selects Chroma's embedded Rust backend explicitly and disables Chroma telemetry. Collections use application-generated vectors. Clients cannot select embedding functions, model repositories or Chroma endpoints. The optional Titan mode still sends text to AWS.
- Before first use in a process, the app checks the extracted MiniLM ONNX and tokenizer files against SHA-256 digests from the verified Chroma archive. The reranker verifies its own pinned files separately. If verification fails, stop the app, quarantine the suspect cache, then download the original model again. Verify model changes independently before changing pins.
- The upload endpoint accepts one file named `file` and no other fields. It caps streamed multipart bytes at the configured file limit plus 64 KiB for framing. Two active uploads are allowed per worker. Plain filenames, UTF-8 text and PDF signatures are checked. Extension and signature checks cannot establish that a document is safe.
- Defaults are 25 MB and 4,000 chunks per file. Additional limits are 8 million extracted characters and 1,500 PDF pages. Encrypted PDFs are rejected. PDF extraction runs separately with an empty environment, a 30-second timeout and a 1 GiB virtual address limit on Linux only. The Mac has the timeout and output limits without that address limit. Parsing can still consume memory before text is measured.
- Indexed text is persisted locally in plaintext. In Mantle mode AWS receives the question, selected passages, filenames, instructions and brief prior exchanges for recognized follow-ups. The local evidence verifier checks sentences against cited passages. Model files are pinned by revision and SHA-256.
- Keep chat IDs private. They select temporary context and are separate from analytics trace IDs. History is held in server memory and excluded from SQLite analytics. Turning off chat memory clears the current session. A page refresh drops the browser reference but the old server entry can remain until expiration and cleanup. In-flight calls may still complete. See the [data flow](README.md#architecture).

## Tracked dependency advisories

The following findings remain open for the pinned releases. These exposure notes apply to the local deployment only. They do not establish that every code path is safe.

| Package | Advisory | Affected area and current exposure |
|---|---|---|
| ChromaDB 1.5.9 | [PYSEC-2026-311](https://github.com/advisories/GHSA-f4j7-r4q5-qw2c) | Server-side code injection. The app runs an embedded database with no Chroma HTTP listener. |
| ChromaDB 1.5.9 | [PYSEC-2026-3814](https://github.com/advisories/GHSA-36p7-vc44-83pf) | Model configuration injection. The app chooses fixed encoders and rejects client-supplied model settings. |
| ChromaDB 1.5.9 | [PYSEC-2026-3813](https://github.com/advisories/GHSA-2wm9-hf6c-p5cr) | Cross-tenant authorization. The local index is for one user only. |
| ChromaDB 1.5.9 | [PYSEC-2026-3815](https://github.com/advisories/GHSA-xph7-9rjv-w5fr) | Permission scoping. The project does not rely on SimpleRBACAuthorizationProvider. |
| orjson 3.13.0 | [PYSEC-2026-4403](https://github.com/advisories/GHSA-8w9h-qcf8-jg86) | JSON key caching. Application JSON parsing uses the standard library. |
| orjson 3.13.0 | [PYSEC-2026-4404](https://github.com/advisories/GHSA-gxwc-9pfr-x84p) | Compact serialization of sequences. The app uses standard JSON serialization. |
| orjson 3.13.0 | [PYSEC-2026-4405](https://github.com/advisories/GHSA-xx49-6mph-j9xm) | Released memory views. No direct orjson memory-view parsing in application code. |
| orjson 3.13.0 | [PYSEC-2026-4406](https://github.com/advisories/GHSA-x24x-6cph-g679) | Compact array serialization. Chroma brings in orjson transitively. The app does not call it directly. |

## Patch monitoring

The [Security workflow](.github/workflows/security.yml) scans pushes to main, pull requests and weekly on Monday at 06:37 UTC. See the dependency job summary and audit JSON for details. The [audit policy](.github/audit.py) fails on additional findings or a listed fix for any tracked advisory and names the fixed versions. Passing checks can include these eight unresolved findings. Dependabot also checks for updates weekly.

When a patch appears, review the upstream release, update the dependency constraints and lock, rerun the audit, application tests and both retrieval benchmarks, then remove resolved entries from the policy and this table. Reassess before changing the storage backend, hosting publicly or accepting untrusted documents.
