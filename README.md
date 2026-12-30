# Hybrid Inference Gateway (PoC 3)

A three-container LLM gateway that routes requests between a local Mac Mini M4 Pro (24 GB, Ollama) and Google Cloud Vertex AI (`global` endpoint), with OpenTelemetry v2 tracing to Grafana Tempo. A deterministic airlock inspects every request before routing and keeps Canadian tax and identity data (SINs, CRA Business Numbers, tax-form references) on local hardware. Spend is tracked in Postgres. The gateway holds no service-account keys.

The gateway runs on a 12 GiB Docker host (Komodo-managed).

**Out of scope:** FastAPI wrapper, FOCUS 1.5 cost engine, OpenCost, ML/DLP classifier, shared Redis session store.

---

## 1. Architecture

![Hybrid inference gateway: request paths](docs/architecture.svg)

**Containers:**
- **`litellm`**, pinned by digest: `ghcr.io/berriai/litellm@sha256:083269b7619034e75be8fbbd04aa05abadcdd509cc48b786338bd81bf5754ab4`. It runs as distroless `uid=65532(nonroot)`. LiteLLM `v1.114.0`, image built 2026-12-16.
- **`postgres:16-alpine`** (`hybrid-gateway-postgres`) stores `LiteLLM_SpendLogs`, virtual keys and budgets.
- **`grafana/otel-lgtm:0.43.0`** (`hybrid-gateway-otel-lgtm`, `mem_limit: 3g`) collects OpenTelemetry v2 traces, metrics and logs, serving Grafana Tempo locally.

### Networking

| Path | Endpoint | Purpose |
| :--- | :--- | :--- |
| Host binding | `127.0.0.1:4000:4000` | Keeps LiteLLM off LAN interfaces |
| Grafana UI | `127.0.0.1:3002:3000` | Local observability UI (Tempo, Loki, Mimir) |
| Docker network | `http://litellm:4000/v1` | Open WebUI, over the external `open-webui_default` network |
| Telemetry export | `http://otel-lgtm:4318` | OTLP/HTTP (`http/protobuf`) over `gateway-internal` |
| Reverse proxy (TLS) | `https://<GATEWAY_FQDN>` | Caddy internal TLS (`flush_interval -1` for streaming) with Pi-hole DNS (`<DNS_IP>`), for VS Code Continue and the `/ui` dashboard |
| Local inference | `http://<OLLAMA_HOST>:11434/v1` | Ollama on the Mac Mini, over the LAN |

### Local inference host

- `OLLAMA_MAX_LOADED_MODELS=1` and `OLLAMA_KEEP_ALIVE=7h`: one model is resident at a time, and an idle model stays loaded for 7 hours.
- `local-fast` runs Qwen4-35B-A3B at `IQ2_XS`, which fits in 24 GB on its own but not alongside Gemma.
- Switching between `local-doc-analyst` (Gemma) and `local-fast` (Qwen) evicts the resident model and forces a cold load.
- Context size for Gemma is set in its Modelfile (`PARAMETER num_ctx 32768`). Ollama's OpenAI-compatible `/v1` endpoint doesn't reliably honour `options.num_ctx` in the request body, so the dead `extra_body.options.num_ctx` block was removed from `litellm_config.yaml`. Confirmed via `ollama ps`: `gemma4:12b-mlx` loaded at `7.8 GB`, `100% GPU` (`mlx`), `32768` context, `7 hours from now`.

### Authentication: no service-account keys

The gateway uses **impersonated Application Default Credentials (ADC)** for `litellm-gateway@<GCP_PROJECT_ID>.iam.gserviceaccount.com`.

- **IAM roles:**
  - `roles/iam.serviceAccountTokenCreator` on the `litellm-gateway` service account, granted to the owning user.
  - `roles/aiplatform.user` on the project, granted to `litellm-gateway`.
- **Mount:** `litellm` runs as `uid=65532`, which can't traverse the container's `/root`. So the ADC file is mounted at `/app/adc/application_default_credentials.json:ro`, and the host file gets a targeted ACL (`sudo setfacl -m u:65532:r`).
- **Trade-off:** an impersonated ADC file contains the **user's OAuth refresh token** as its source credential. There's no service-account key on disk, but there is a long-lived user credential, and anything that can read the file can act as that user. See [Known limitations](#6-known-limitations) and [Enterprise translation](#7-enterprise-translation) for the production pattern.

---

## 2. Model routing and FinOps rules

| Alias | Backend | Timeout | Fallback | Price (as of 2026-12-18) |
| :--- | :--- | :--- | :--- | :--- |
| `local-doc-analyst` | `openai/gemma4:12b-mlx` (Mac Mini) | `120s` | **None (fails closed).** An outage returns an error with zero cloud egress (HTTP `500` observed in Test C) | `$0` API cost (hardware and hydro amortized in `cost_model.yaml`) |
| `local-fast` | `openai/qwen4-35b:latest` (Mac Mini) | `stream_ttft_timeout: 8s` / `timeout: 120s` | `cloud-flash` | `$0` API cost |
| `cloud-flash` | `vertex_ai/gemini-3.8-flash` (`global`) | `60s` | None | `$0.75` / `$3.75` per 1M in/out, **rising to `$1.50` / `$7.50` on Jan 1, 2027** |
| `cloud-frontier` | `vertex_ai/gemini-4-carbon` (`global`) | `120s` | None (**manual selection only**) | `$4.00` / `$20.00` per 1M in/out |

Rates are from the [Vertex AI pricing page](https://cloud.google.com/vertex-ai/generative-ai/pricing) as of 2026-12-18 and are also recorded in `cost_model.yaml`.

Non-streaming `local-fast` requests use `timeout: 120s`, which absorbs a cold Gemma→Qwen load (~`16.4s`). Streaming requests use `stream_ttft_timeout: 8s`, trading cloud fallback cost for faster time-to-first-token when a cold swap exceeds `8s`; raise `stream_ttft_timeout` above `20s` to keep those calls local.

### Spend and client controls

- **Admin UI:** `https://<GATEWAY_FQDN>/ui`, authenticated with `LITELLM_MASTER_KEY`. It shows spend logs, token breakdowns and virtual keys from Postgres.
- **Virtual keys:**
  - `openwebui-doc-analyst`: restricted to `local-doc-analyst`, with a `$0.01` hard cap. The model costs `$0`, so the cap is a tripwire: any spend on this key means a request reached a priced model.
  - `vscode-continue`: allowed `local-fast`, `cloud-flash` and `cloud-frontier`, with an `$8.50 / 30d` hard cap.
- **GCP guardrail:** a `$10.00/mo` billing budget alert at `50%`, `80%` and `95%`, with **Credits unchecked** so it tracks gross spend. A GCP budget only alerts; it doesn't stop spend. The LiteLLM key caps are the hard stop.

---

## 3. Sensitivity airlock (`sensitivity_guardrail.py`)

The airlock is a `CustomLogger` subclass (`SensitivityAirlock`) registered under `litellm_settings.callbacks: sensitivity_guardrail.proxy_handler_instance`. Its `async_pre_call_hook` runs **before** the router picks a deployment, so a sensitive prompt is rerouted before any fallback or cloud call can happen.

### Detection rules

1. **SIN format and Luhn checksum.** `SIN_CANDIDATE_PATTERN` matches the format and `_is_valid_sin_luhn` checks the checksum:
   ```python
   r"(?<!\d)(\d{3})([- ]?)(\d{3})\2(\d{3})(?!\d)"
   ```
   Separators must be consistent (`046-454-286`, `046 454 286` or `046454286`). The Luhn mod-10 check is on by default (`AIRLOCK_STRICT_SIN_LUHN=true`) and rejects about 90% of random 9-digit numbers. A leading `0` is accepted, so Service Canada's test SIN `046-454-286` matches.
2. **CRA Business Numbers** (`BN_PATTERN`, case-insensitive):
   ```python
   r"(?<!\d)\d{9}\s?(?:RC|RT|RP|RM|RZ|RD|RE|RR)\s?\d{4}\b"
   ```
   Matches a 9-digit BN with a program-account suffix, such as `123456789RC0001` or `123456789 RT 0001`. A suffix that isn't in this list fails **open**.
3. **Keyword matching**, split into two lists:
   - **`SENSITIVE_TERMS_CI` (case-insensitive):** `Canada Revenue Agency`, `Social Insurance Number`, `Notice of Assessment`, `business number`, `RRSP`, `FHSA`, `TFSA`, `T4A`, `T4RSP`, `T4RIF`, `T5008`, `T2125`, `T776`, `T2202`, `RC62`, `GST/HST` and `HST number`. Also contextual lowercase forms: `t1`/`t2`/`t4`/`t5` followed by `slip`, `return`, `form`, `general`, `summary`, `statement`, `income`, `tax` or `box`, plus `SIN_PREFIX_PATTERN` for `sin number`, `sin no`, `sin no.`, `sin #` and `sin:`.
   - **`SENSITIVE_ACRONYMS_CS` (case-sensitive):** `CRA`, `SIN`, `NOA`, `RESP`, `T1`, `T4`, `T5`. Case sensitivity keeps `math.sin(x)`, Python's `resp`, and the SQL alias `t1` off the list. Some uppercase code still matches; see [Known limitations](#6-known-limitations).
4. **Full payload and multimodal inspection** (`_inspect_payload`). The airlock scans `messages[].content`, `tool_calls`, `function_call`, `prompt`, `input` and `instructions`. Any non-text block (`image_url`, files, audio, `images` or `attachments`) routes to `local-doc-analyst` (`AIRLOCK_ROUTE_NON_TEXT_LOCAL=true`), which closes the multimodal bypass.
5. **Sticky sessions** (`_STICKY_SESSIONS`). Once a session triggers the airlock, its later turns are forced to `local-doc-analyst`.
   - Storage is an `OrderedDict` with a 1-hour TTL (`AIRLOCK_STICKY_TTL_SECONDS=3600`) and a 1,024-entry LRU cap (`AIRLOCK_STICKY_MAX_ENTRIES=1024`).
   - The key is `metadata.session_id`, `metadata.chat_id`, `metadata.conversation_id` or top-level `session_id`.
   - Falling back to `user` is off by default (`AIRLOCK_STICKY_FALLBACK_TO_USER=false`).
   - Chat clients resend the full history on every turn, and the airlock scans all of it. That full-history scan is the primary control. Stickiness covers clients that truncate history.
6. **Fail closed.** `SIMULATE_CLASSIFIER_FAILURE=true`, or any unexpected classifier exception, raises `HTTPException(503)` before routing, so nothing leaves for the cloud when the airlock is broken.

### Logging

The airlock's own log lines are PII-free. They carry only `reason`, `original_model`, `target_model` and `sticky`. LiteLLM and Open WebUI keep their own records:
- Verified in Postgres (`SELECT left(messages::text, 120), left(response::text, 120) FROM "LiteLLM_SpendLogs" ...`): returned `{}` / `{}` (empty JSON objects) — no prompt or response text is persisted when `store_prompts_in_spend_logs` is disabled.
- Open WebUI stores full chat history in its own database. That's outside this gateway's control.

### Observability (OpenTelemetry v2 & Grafana Tempo)

LiteLLM exports traces over OTLP/HTTP (`http/protobuf`) to `http://otel-lgtm:4318` on `gateway-internal` with:
- **`LITELLM_OTEL_V2=true`**, **`OTEL_SERVICE_NAME=litellm`**, and **`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=no_content`** in `docker-compose.yml`.
- **`turn_off_message_logging: true`** and **`request_correlation_in_logs: true`** in `litellm_config.yaml`.
- **Custom `sensitivity_airlock` span** in `SensitivityAirlock.async_pre_call_hook` (`record_exception=False`, `set_status_on_exception=False`, `Status: UNSET` on normal allow/reroute paths). The hook sets five low-cardinality attributes (`airlock.requested_model`, `airlock.routed_model`, `airlock.decision`, `airlock.rule_category`, `airlock.call_type`); LiteLLM's own OTel instrumentation appends `gen_ai.request.model`, `litellm.api_key.hash`, and `litellm.metadata.user_api_key_user_id`.
- **Filter polling noise in Tempo** with TraceQL:
  ```traceql
  { resource.service.name = "litellm" && name = "sensitivity_airlock" }
  ```

### Interaction with key allow-lists

LiteLLM checks a virtual key's model allow-list during authentication, *before* `async_pre_call_hook` runs. A `vscode-continue` request that the airlock reroutes is therefore served by `local-doc-analyst`, even though that alias isn't on the key's allow-list. This is deliberate: the airlock must always be able to force a request local. The trade-off is that the airlock can override key ACLs, so changes to the airlock need the same review as changes to the ACLs. Test A6 in `test-airlock.sh` verifies this path.

---

## 4. Operational lessons

- **`guardrails:` vs. `litellm_settings.callbacks`.** On this digest (`v1.114.0`), a `CustomGuardrail` registered under `guardrails:` didn't reroute. A synthetic CRA/SIN prompt reached `vertex_ai/gemini-4-carbon` and billed `$0.00284`. Moving the same logic to `CustomLogger.async_pre_call_hook` under `litellm_settings.callbacks` made rerouting deterministic. This was the guardrail config that didn't reroute:
  ```yaml
  guardrails:
    - guardrail_name: sensitivity-airlock
      litellm_params:
        guardrail: sensitivity_guardrail.SensitivityGuardrail
        mode: "pre_call"
        default_on: true
  ```
- **The response `.model` field doesn't show where a request ran.** This build echoes the caller's requested alias in `.model`, even after a reroute. Only fallback responses show the real backend. `test-airlock.sh` therefore checks the `x-litellm-model-api-base` and `x-litellm-response-cost` headers and the `[sensitivity-airlock]` log line.
- **Non-root containers and `/root`.** Mounting `0600` credentials into `/root/.config/gcloud/` failed as "file not found", because `uid=65532` can't traverse `/root`. Mounting at `/app/adc/` with `setfacl -m u:65532:r` fixed it without running as root or using `chmod 644`.
- **Impersonation needs a second IAM binding.** Even with project `Owner`, impersonated ADC fails with a `403` (`iam.serviceAccounts.getAccessToken` denied). It works only after `roles/iam.serviceAccountTokenCreator` is bound on the service account itself.
- **`docker compose restart` doesn't reload `env_file`.** Use `docker compose up -d --force-recreate litellm` after changing `.env`. Test B depends on this.
- **Daily spend tables are in UTC.** Evening runs in Eastern time landed on the next day in `LiteLLM_DailyUserSpend`, and the dashboard CSV missed them. Reconcile against `LiteLLM_SpendLogs` instead.
- **Hidden reasoning tokens:**

  | Model | Prompt (`"Reply with OK only."`) | Observed |
  | :--- | :--- | :--- |
  | `qwen4-35b` (`local-fast`) | `max_tokens: 16` | Empty `content`. The whole budget went to `reasoning_content` |
  | `gemini-3.8-flash` | one-word reply | 57–61 `reasoning_tokens` per call, about `$0.00023`/call. Output tokens, almost all of them reasoning, were **97.7%** of Flash spend |
  | `gemini-4-carbon` | single test call | 70 prompt + 128 completion tokens = `$0.00284`. Completion tokens, almost all of them reasoning, cost `$0.00256` (**90.1%** of the call) |

  Across both cloud models, **82%** of tokens (548 of 668) were output, and output is billed at 5× the input rate.

---

## 5. Repository layout

| File | Purpose |
| :--- | :--- |
| `docker-compose.yml` | `litellm`, `postgres`, and `otel-lgtm` (`mem_limit: 3g`) services, the ADC mount, OTel v2 env vars, and networks |
| `litellm_config.yaml` | Model aliases, fallbacks and callback registration |
| `sensitivity_guardrail.py` | The airlock (`SensitivityAirlock`) |
| `cost_model.yaml` | Declarative rate card: Vertex rates with date cutoffs, plus Mac Mini amortization and hydro |
| `.env.example` | Environment template |
| `test-airlock.sh` | End-to-end Tests A–C (`--only a,b,c`, `--non-interactive`, `--debug`) |
| `tests/test_sensitivity_guardrail.py` | Unit tests for the airlock |
| `docs/architecture.svg` | Request-path, airlock and failover diagram |

### Quickstart

1. **Ollama host:** create the `gemma4:12b-mlx` and `qwen4-35b` models from their Modelfiles, with `PARAMETER num_ctx 32768` for Gemma. Set `OLLAMA_HOST=0.0.0.0`, `OLLAMA_MAX_LOADED_MODELS=1` and `OLLAMA_KEEP_ALIVE=7h`.
2. **GCP:** create the `litellm-gateway` service account and bind the two IAM roles from [Authentication](#authentication-no-service-account-keys). Then run:
   ```bash
   gcloud auth application-default login \
     --impersonate-service-account=litellm-gateway@<GCP_PROJECT_ID>.iam.gserviceaccount.com
   sudo setfacl -m u:65532:r ~/.config/gcloud/application_default_credentials.json
   ```
3. **Config:** run `cp .env.example .env`, then fill in the values, including `ADC_HOST_PATH`, `OLLAMA_API_BASE` and `DATABASE_URL=postgresql://litellm:<password>@postgres:5432/litellm`. No edits to `docker-compose.yml` or `litellm_config.yaml` are required.
4. **Network:** `docker-compose.yml` joins the external `open-webui_default` network. Without Open WebUI, create it first with `docker network create open-webui_default`.
5. **Run:**
   ```bash
   docker compose up -d
   pip install pytest && pytest -v tests/test_sensitivity_guardrail.py
   ./test-airlock.sh
   ```

---

## 6. Known limitations

| Area | Limitation | Impact |
| :--- | :--- | :--- |
| **Regex-only detection** | There's no ML classifier or semantic understanding. | Unlisted PII (bank accounts, addresses, medical data, paraphrased context) isn't detected. These are **false negatives**: the data reaches the cloud. |
| **Coding false positives** | The case-sensitive `SIN` matches SQL `SIN()` and Excel `=SIN()`. `T1`/`T4`/`T5` match generic type parameters (`Func<T1, T2>`). | These requests from `vscode-continue` go to local Gemma instead of the requested model, and the switch evicts Qwen (next row). |
| **Single resident model** | With `OLLAMA_MAX_LOADED_MODELS=1`, every Gemma↔Qwen switch is a cold load. | Each airlock reroute evicts Qwen. If the next `local-fast` request's cold load takes over `30s`, it fails over to `cloud-flash`. **Airlock activity can increase cloud spend.** |
| **Conservative rerouting** | The rules put zero cloud egress ahead of nuance. | General questions that mention `RRSP` or `TFSA`, or that upload a harmless image, are routed locally by design. |
| **Sticky sessions** | They're in-process memory, chosen by the client, and global across API keys. | They reset when `litellm` restarts and aren't shared across replicas. A client can avoid stickiness by omitting or rotating `session_id`. A shared ID can force another key's session local; that only causes local routing, not data exposure. The full-history scan is the primary control. |
| **Endpoint coverage** | The hook covers chat, text completion, embeddings and similar calls. LiteLLM's provider pass-through routes (`/vertex_ai/*`) haven't been tested against the airlock. | They're a potential bypass. Until they're verified, block them at Caddy. |
| **ADC credential** | The impersonated ADC file holds a user refresh token. `uid=65532` is shared by every distroless `nonroot` image. `gcloud auth application-default login` replaces the file and strips the ACL. | The credential on disk is long-lived and user-scoped. Re-apply `setfacl` after every re-login. The token also inherits the user's Google session reauth requirements. |
| **Manual rate updates** | LiteLLM's `model_info` prices are static. | Update `cloud-flash` pricing on **Jan 1, 2027**, or Postgres budgets will count Flash spend at half its real cost. |
| **Admin UI on the LAN** | `/ui` is reachable on the LAN at `<GATEWAY_FQDN>` and is protected only by the master key. | Restrict `/ui` to an admin IP in Caddy, or put SSO in front of it. |

---

## 7. Enterprise translation

**Why the airlock exists:** `vertex_location: global` lets Google serve a request from any region. It gives **no Canadian data-residency guarantee**. Requirements around Canadian data include:
- PIPEDA accountability for transfers to processors.
- Quebec Law 25's assessment before personal information leaves the province.
- OSFI B-10 third-party risk expectations for federally regulated financial institutions (FRFIs).

The airlock lets an organization use cheap global endpoints for general work while keeping regulated data local.

| PoC component | Enterprise equivalent |
| :--- | :--- |
| Mac Mini + Ollama | vLLM or KServe on on-prem GPUs, or a regional endpoint (`northamerica-northeast1` / `-northeast2`) behind VPC Service Controls. Check model availability per region |
| Regex airlock | Regex as a fast first pass, then Google Sensitive Data Protection or Microsoft Presidio for entity detection |
| In-memory sticky sessions | Redis or Memorystore, keyed by tenant + session |
| Impersonated user ADC | Workload Identity (GKE), or Workload Identity Federation (OIDC/X.509) for on-prem hosts. No user credential on the host |
| Virtual keys + `LiteLLM_SpendLogs` | Per-team showback and chargeback, exported as FOCUS (PoC 4) |
| `test-airlock.sh` | A CI gate on every gateway config or airlock change |
| Komodo | Argo CD or Flux |
| Caddy internal TLS | Enterprise PKI with SSO in front of the admin UI |

---

## 8. Verification

> Run `./test-airlock.sh` on the gateway host to run Tests A–C (`--only a,b,c`, `--non-interactive`, `--debug`).

- [x] All four base routes are healthy and logging to `LiteLLM_SpendLogs`.
- [x] **Test A (sensitive reroute):**
  - The test SIN, CRA/SIN keywords, a sticky follow-up and a CRA BN all rerouted to `local-doc-analyst` at `$0.00`, confirmed by `x-litellm-model-api-base`.
  - `math.sin(0)` and SQL alias `t1` stayed on `cloud-flash`.
- [x] **Test B (classifier failure):** `SIMULATE_CLASSIFIER_FAILURE=true` returned HTTP `503` with zero Vertex calls. It recovered to `200` once reverted.
- [x] **Test C (local outage):** with Ollama stopped, `local-doc-analyst` failed closed (HTTP `500`, zero cloud egress). `local-fast` failed over to `gemini-3.8-flash`.
- [x] **Unit tests:** `pytest -v tests/test_sensitivity_guardrail.py` passed 39 of 39. They cover Luhn SINs, CRA BNs, coding false positives, multimodal/tool-call/non-chat payloads, TTL/LRU sticky sessions, fail-closed errors, PII-free logs, and the 5 OpenTelemetry `sensitivity_airlock` span tests.
- [x] **OpenTelemetry v2 & Grafana Tempo:** verified live trace `a54d0a5b...` via TraceQL (`{ resource.service.name = "litellm" && name = "sensitivity_airlock" }`) showing `sensitivity_airlock` completing in `240.03µs` (`Kind: internal`, `Status: unset`, `airlock.decision=reroute_local`, `airlock.rule_category=sin_luhn`, `airlock.routed_model=local-doc-analyst`).
- [x] **Spend reconciliation:** all 53 calls in `LiteLLM_SpendLogs` reconciled, for `$0.005608` of cloud spend in total.
- [x] **Test A6:** verified (`vscode-continue` virtual key rerouted to `local-doc-analyst` in `1,537 ms` at `$0.00`, `airlock=sin_luhn`; `./test-airlock.sh --only a` passed 6 of 6, 0 failed, 0 skipped).
- [x] **`ollama ps` CONTEXT check:** `gemma4:12b-mlx` loaded at `7.8 GB`, `100% GPU` (`mlx`), `32768` context, `7 hours from now`.
- [ ] **Test D (FinOps and quality), Part 2:**
  - A fixed prompt set across local and cloud, sent through the scoped virtual keys.
  - Fully loaded `$/1M` tokens, `p50`/`p95` latency, cold-swap time and failover count.

### Spend from build and Tests A–C

Source: `LiteLLM_SpendLogs`, all build and test calls to date.

| Model | Succeeded | Failed | Spend (USD) |
| :--- | ---: | ---: | ---: |
| `openai/gemma4:12b-mlx` | 10 | 7 | `$0.000000` |
| `openai/qwen4-35b:latest` | 9 | 0 | `$0.000000` |
| `vertex_ai/gemini-3.8-flash` | 12 | 9 | `$0.002768` |
| `vertex_ai/gemini-4-carbon` | 1 | 5 | `$0.002840` |
| **Total** | **32** | **21** | **`$0.005608`** |

- **Cost check:** recomputing the dashboard's token counts at the `cost_model.yaml` rates gives exactly the recorded spend. Flash: 50 in + 420 out = `$0.0016125`. Carbon: 70 in + 128 out = `$0.00284`.
- **Carbon:** its single successful call is the guardrail-bypass repro from [Operational lessons](#4-operational-lessons). Since the move to `litellm_settings.callbacks`, no sensitive prompt has reached a cloud model.
- **Failures (verified by UTC day):** `2026-12-18` UTC = exact `37` calls matching the dashboard CSV (including all `9` Flash and `3` Carbon failures from initial IAM/ADC setup — **`0` Flash failures since** — plus `6` uncategorized Gemma setup errors). `2026-12-19` UTC = exact `16` calls from Tests A–C (`1` Gemma `C1` fail, `8` Gemma Test A ok, `5` Flash ok, `2` Carbon `B1` fails) → `37 + 16 = 53` total. All `7` Gemma failures were Ollama `Connection error`s (HTTP `500`) that failed closed with no cloud fallback: `6` uncategorized setup errors plus `1` intentional Test C outage. LiteLLM records every failure at `$0`.
- **Two caveats:**
  - **Local share:** 59% of successful calls ran locally because the tests were built to route there. It isn't a measure of real traffic mix; Test D measures that.
  - **Gross spend:** LiteLLM's `$0` for a failed call only means LiteLLM recorded no usage. A call that times out after Vertex starts generating can still be billed. GCP billing (Credits unchecked) is the source of truth for gross spend.
- **The dashboard shows fewer calls:** for `2026-12-18` it shows 37 of these 53 calls. Confirmed via `SELECT "startTime"::date ... FROM "LiteLLM_SpendLogs"`: the missing 16 calls rolled onto `2026-12-19` UTC. Always reconcile against `LiteLLM_SpendLogs`.
- **No per-client attribution yet:** every call so far used the master key (`default_user_id`, no `key_alias`). Test D runs through the scoped virtual keys.
