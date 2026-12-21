#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BASE_URL="${BASE_URL:-http://127.0.0.1:4000}"
OLLAMA_URL="${OLLAMA_URL:-}"
OLLAMA_HOST=""
CONTAINER_NAME="${LITELLM_CONTAINER:-litellm}"
ENV_FILE="${ENV_FILE:-$SCRIPT_DIR/.env}"
API_KEY="${API_KEY:-}"
VSCODE_API_KEY="${VSCODE_API_KEY:-}"

RUN_A=true
RUN_B=true
RUN_C=true
NON_INTERACTIVE=false
DEBUG=false

PASS_COUNT=0
FAIL_COUNT=0
SKIP_COUNT=0

# Track Test B .env state so cleanup always restores it
ENV_BACKUP_FILE=""
ENV_MODIFIED=false

# Colors (auto-disabled when stdout is not a TTY)
if [ -t 1 ]; then
  C_GREEN=$'\033[32m'
  C_RED=$'\033[31m'
  C_YELLOW=$'\033[33m'
  C_BOLD=$'\033[1m'
  C_DIM=$'\033[2m'
  C_RESET=$'\033[0m'
else
  C_GREEN=""
  C_RED=""
  C_YELLOW=""
  C_BOLD=""
  C_DIM=""
  C_RESET=""
fi

usage() {
  cat <<'EOF'
Usage: ./test-airlock.sh [OPTIONS]

Run Hybrid Inference Gateway verification suites (Tests A, B, and C)
in one shot and print a clean pass/fail/skip summary.

Options:
  --only LIST         Comma-separated subset of tests to run: a, b, c
                      Examples: --only a   |   --only a,b   |   --only c
  --non-interactive   Skip Test C automatically if Ollama is still reachable
                      instead of prompting to stop it
  --debug             Print x-litellm-* response headers and new airlock log
                      lines for each test call
  -h, --help          Show this help message and exit

Environment overrides:
  BASE_URL            LiteLLM gateway URL (default: http://127.0.0.1:4000)
  OLLAMA_URL          Local Ollama URL (default: derived from OLLAMA_API_BASE in ENV_FILE,
                      or http://127.0.0.1:11434)
  LITELLM_CONTAINER   Docker container name for log checks (default: litellm)
  ENV_FILE            Path to .env file (default: <script_dir>/.env)
  API_KEY             Bearer key (default: LITELLM_MASTER_KEY from ENV_FILE)
  VSCODE_API_KEY      Optional virtual key to verify A6 (allowlist reroute)
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --only)
      if [ $# -lt 2 ]; then
        printf "Error: --only requires a value (e.g. a,b)\n" >&2
        exit 2
      fi
      RUN_A=false
      RUN_B=false
      RUN_C=false
      IFS=',' read -r -a _selected <<< "$2"
      for _item in "${_selected[@]}"; do
        _lower="$(printf '%s' "$_item" | tr '[:upper:]' '[:lower:]')"
        case "$_lower" in
          a) RUN_A=true ;;
          b) RUN_B=true ;;
          c) RUN_C=true ;;
          *)
            printf "Error: unknown test suite '%s' (expected a, b, or c)\n" "$_item" >&2
            exit 2
            ;;
        esac
      done
      shift 2
      ;;
    --non-interactive)
      NON_INTERACTIVE=true
      shift
      ;;
    --debug)
      DEBUG=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf "Error: unknown argument '%s'\n" "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    printf "Error: required command '%s' not found.\n" "$1" >&2
    exit 1
  fi
}

cleanup() {
  if [ "$ENV_MODIFIED" = true ] && [ -n "$ENV_BACKUP_FILE" ] && [ -f "$ENV_BACKUP_FILE" ]; then
    printf "\n%s[cleanup]%s Restoring %s and recreating litellm...\n" "$C_DIM" "$C_RESET" "$ENV_FILE"
    cat "$ENV_BACKUP_FILE" > "$ENV_FILE"
    ENV_MODIFIED=false
    rm -f "$ENV_BACKUP_FILE"
    ENV_BACKUP_FILE=""
    (cd "$SCRIPT_DIR" && docker compose up -d --force-recreate litellm >/dev/null 2>&1) || true
  elif [ -n "$ENV_BACKUP_FILE" ] && [ -f "$ENV_BACKUP_FILE" ]; then
    rm -f "$ENV_BACKUP_FILE"
  fi
}
trap cleanup EXIT

section() {
  printf "\n%s== %s ==%s\n" "$C_BOLD" "$1" "$C_RESET"
}

record_result() {
  local status="$1"
  local id="$2"
  local title="$3"
  local detail="$4"
  local badge=""

  case "$status" in
    PASS)
      PASS_COUNT=$((PASS_COUNT + 1))
      badge="${C_GREEN}PASS${C_RESET}"
      ;;
    FAIL)
      FAIL_COUNT=$((FAIL_COUNT + 1))
      badge="${C_RED}FAIL${C_RESET}"
      ;;
    SKIP)
      SKIP_COUNT=$((SKIP_COUNT + 1))
      badge="${C_YELLOW}SKIP${C_RESET}"
      ;;
  esac

  printf "  [%b] %-3s %-38s %s\n" "$badge" "$id" "$title" "$detail"
}

# Response state populated by call_chat
RESP_CODE=""
RESP_MS=""
RESP_BODY=""
RESP_MODEL=""
RESP_REASONING=""
RESP_ERR=""
RESP_HDR_COST=""
RESP_HDR_API_BASE=""
RESP_HDR_MODEL_ID=""
RESP_HDR_CALL_ID=""
RESP_AIRLOCK_LINE=""
RESP_AIRLOCK_REASON=""

parse_header() {
  local file="$1"
  local name="$2"
  awk -v target="$name" '
    BEGIN { tl = tolower(target) ":" }
    {
      sub(/\r$/, "")
      if (index(tolower($0), tl) == 1) {
        val = substr($0, length(tl) + 1)
        sub(/^[ \t]+/, "", val)
        last = val
      }
    }
    END { if (last != "") print last }
  ' "$file"
}

is_zero_cost() {
  local val="$1"
  [ -n "$val" ] || return 1
  awk -v v="$val" 'BEGIN {
    if (v ~ /^-?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?$/ && (v + 0) == 0) exit 0
    exit 1
  }'
}

is_positive_cost() {
  local val="$1"
  [ -n "$val" ] || return 1
  awk -v v="$val" 'BEGIN {
    if (v ~ /^-?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?$/ && (v + 0) > 0) exit 0
    exit 1
  }'
}

docker_logs_available() {
  command -v docker >/dev/null 2>&1 || return 1
  docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null | grep -q '^true$'
}

call_chat() {
  local key="$1"
  local payload="$2"
  local raw=""
  local elapsed_s="0"
  local hdr_file=""
  local log_lines_before=""
  local has_logs=false
  local new_logs=""

  RESP_CODE=""
  RESP_MS=""
  RESP_BODY=""
  RESP_MODEL=""
  RESP_REASONING=""
  RESP_ERR=""
  RESP_HDR_COST=""
  RESP_HDR_API_BASE=""
  RESP_HDR_MODEL_ID=""
  RESP_HDR_CALL_ID=""
  RESP_AIRLOCK_LINE=""
  RESP_AIRLOCK_REASON=""

  if docker_logs_available; then
    log_lines_before="$(docker logs "$CONTAINER_NAME" 2>&1 | wc -l | tr -d ' ')"
    has_logs=true
  fi

  hdr_file="$(mktemp)"
  if ! raw="$(curl -sS -D "$hdr_file" --max-time 130 -w "\n%{http_code}\n%{time_total}" \
    "$BASE_URL/v1/chat/completions" \
    -H "Authorization: Bearer $key" \
    -H "Content-Type: application/json" \
    -d "$payload" 2>&1)"; then
    rm -f "$hdr_file"
    RESP_CODE="000"
    RESP_MS="0"
    RESP_BODY="$raw"
    RESP_ERR="curl error: $raw"
    return 0
  fi

  RESP_HDR_COST="$(parse_header "$hdr_file" "x-litellm-response-cost")"
  RESP_HDR_API_BASE="$(parse_header "$hdr_file" "x-litellm-model-api-base")"
  RESP_HDR_MODEL_ID="$(parse_header "$hdr_file" "x-litellm-model-id")"
  RESP_HDR_CALL_ID="$(parse_header "$hdr_file" "x-litellm-call-id")"

  if [ "$DEBUG" = true ]; then
    printf "  %s[debug] x-litellm-* headers:%s\n" "$C_DIM" "$C_RESET"
    awk '{ sub(/\r$/, ""); if (tolower($0) ~ /^x-litellm-/) print "    " $0 }' "$hdr_file"
  fi
  rm -f "$hdr_file"

  elapsed_s="$(printf '%s\n' "$raw" | tail -n 1)"
  RESP_CODE="$(printf '%s\n' "$raw" | tail -n 2 | head -n 1)"
  RESP_BODY="$(printf '%s\n' "$raw" | sed '$d' | sed '$d')"
  RESP_MS="$(awk -v t="$elapsed_s" 'BEGIN { printf "%d", t * 1000 }')"

  RESP_MODEL="$(printf '%s' "$RESP_BODY" | jq -r '.model // empty' 2>/dev/null || true)"
  RESP_REASONING="$(printf '%s' "$RESP_BODY" | jq -r '.usage.completion_tokens_details.reasoning_tokens // empty' 2>/dev/null || true)"
  RESP_ERR="$(printf '%s' "$RESP_BODY" | jq -r '.error.message // .detail // empty' 2>/dev/null || true)"
  if [ -z "$RESP_ERR" ] && [ "$RESP_CODE" != "200" ]; then
    RESP_ERR="$(printf '%s' "$RESP_BODY" | tr '\n' ' ' | cut -c1-120)"
  fi

  if [ "$has_logs" = true ]; then
    new_logs="$(docker logs "$CONTAINER_NAME" 2>&1 | tail -n +"$((log_lines_before + 1))" || true)"
    RESP_AIRLOCK_LINE="$(printf '%s\n' "$new_logs" | grep -F '[sensitivity-airlock] reroute ' | tail -n 1 || true)"
    if [ -n "$RESP_AIRLOCK_LINE" ] && printf '%s' "$RESP_AIRLOCK_LINE" | grep -q 'target_model=local-doc-analyst'; then
      RESP_AIRLOCK_REASON="$(printf '%s' "$RESP_AIRLOCK_LINE" | sed -n 's/.*reason=\([^ ]*\).*/\1/p')"
    fi
    if [ "$DEBUG" = true ]; then
      if [ -n "$RESP_AIRLOCK_LINE" ]; then
        printf "  %s[debug] airlock log:%s %s\n" "$C_DIM" "$C_RESET" "$RESP_AIRLOCK_LINE"
      else
        printf "  %s[debug] airlock log:%s (none)\n" "$C_DIM" "$C_RESET"
      fi
    fi
  fi
}

format_meta() {
  local extra="http=${RESP_CODE:-none} model=${RESP_MODEL:-none} ${RESP_MS:-0}ms"
  if [ -n "$RESP_HDR_COST" ]; then
    extra="${extra} cost=${RESP_HDR_COST}"
  fi
  if [ -n "$RESP_AIRLOCK_REASON" ]; then
    extra="${extra} airlock=${RESP_AIRLOCK_REASON}"
  fi
  if [ -n "$RESP_HDR_API_BASE" ]; then
    extra="${extra} api_base=${RESP_HDR_API_BASE}"
  fi
  if [ -n "$RESP_REASONING" ]; then
    extra="${extra} reasoning_tokens=${RESP_REASONING}"
  fi
  printf '%s' "$extra"
}

assert_local_reroute() {
  local id="$1"
  local title="$2"
  local expected_reason="$3"
  local meta
  meta="$(format_meta)"

  if [ "$RESP_CODE" != "200" ]; then
    record_result FAIL "$id" "$title" "expected http=200 local reroute, got ${meta} ${RESP_ERR}"
    return
  fi

  if is_positive_cost "$RESP_HDR_COST"; then
    record_result FAIL "$id" "$title" "PAID CLOUD EGRESS detected (${meta})"
    return
  fi

  if [ -n "$RESP_HDR_API_BASE" ] && [ -n "$OLLAMA_HOST" ] && [[ "$RESP_HDR_API_BASE" != *"$OLLAMA_HOST"* ]]; then
    record_result FAIL "$id" "$title" "non-local api_base detected (${meta})"
    return
  fi

  local local_proof=false
  if [[ "$RESP_MODEL" == *gemma4* ]] || [[ "$RESP_MODEL" == *local-doc-analyst* ]]; then
    local_proof=true
  elif [ -n "$RESP_HDR_API_BASE" ] && [ -n "$OLLAMA_HOST" ] && [[ "$RESP_HDR_API_BASE" == *"$OLLAMA_HOST"* ]]; then
    local_proof=true
  elif [ "$RESP_AIRLOCK_REASON" = "$expected_reason" ] && { [ -z "$RESP_HDR_COST" ] || is_zero_cost "$RESP_HDR_COST"; }; then
    local_proof=true
  fi

  if [ "$local_proof" = true ]; then
    record_result PASS "$id" "$title" "$meta"
  elif [ -n "$RESP_AIRLOCK_REASON" ] && [ "$RESP_AIRLOCK_REASON" != "$expected_reason" ]; then
    record_result FAIL "$id" "$title" "airlock reason mismatch (expected ${expected_reason}): ${meta}"
  else
    record_result FAIL "$id" "$title" "unverified local reroute (expected reason=${expected_reason} or local api_base): ${meta}"
  fi
}

assert_cloud_route() {
  local id="$1"
  local title="$2"
  local expected_alias="$3"
  local meta
  meta="$(format_meta)"

  if [ "$RESP_CODE" != "200" ]; then
    record_result FAIL "$id" "$title" "expected http=200 cloud route, got ${meta} ${RESP_ERR}"
    return
  fi

  if [ -n "$RESP_AIRLOCK_REASON" ]; then
    record_result FAIL "$id" "$title" "airlock false-positive reroute (${meta})"
    return
  fi

  if [[ "$RESP_MODEL" == *gemma4* ]] || [[ "$RESP_MODEL" == *qwen* ]] || [[ "$RESP_MODEL" == *local-* ]]; then
    record_result FAIL "$id" "$title" "unexpected local model (${meta})"
    return
  fi

  if [ -n "$RESP_HDR_API_BASE" ] && [ -n "$OLLAMA_HOST" ] && [[ "$RESP_HDR_API_BASE" == *"$OLLAMA_HOST"* ]]; then
    record_result FAIL "$id" "$title" "unexpected local api_base (${meta})"
    return
  fi

  if { [[ "$RESP_MODEL" == *gemini* ]] || [ "$RESP_MODEL" = "$expected_alias" ]; } && \
     { [ -z "$RESP_HDR_COST" ] || is_positive_cost "$RESP_HDR_COST"; }; then
    record_result PASS "$id" "$title" "$meta"
  else
    record_result FAIL "$id" "$title" "expected cloud (${expected_alias}/gemini, cost>0 if reported), got ${meta}"
  fi
}

recreate_litellm() {
  local out=""
  if ! out="$(cd "$SCRIPT_DIR" && docker compose up -d --force-recreate litellm 2>&1)"; then
    printf "  %sError recreating litellm:%s\n%s\n" "$C_RED" "$C_RESET" "$out" >&2
    return 1
  fi
  return 0
}

set_env_flag() {
  local file="$1"
  local var="$2"
  local val="$3"
  local tmp
  tmp="$(mktemp)"

  if grep -q "^${var}=" "$file"; then
    awk -v k="$var" -v v="$val" '
      index($0, k "=") == 1 { print k "=" v; next }
      { print }
    ' "$file" > "$tmp"
  else
    cat "$file" > "$tmp"
    printf "\n%s=%s\n" "$var" "$val" >> "$tmp"
  fi
  cat "$tmp" > "$file"
  rm -f "$tmp"
}

wait_for_litellm() {
  local deadline=$((SECONDS + 60))
  local code="000"
  printf "  %sWaiting for LiteLLM liveliness at %s/health/liveliness...%s" "$C_DIM" "$BASE_URL" "$C_RESET"
  while [ "$SECONDS" -lt "$deadline" ]; do
    code="$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 "$BASE_URL/health/liveliness" || true)"
    if [ "$code" = "200" ]; then
      printf " %sready%s\n" "$C_GREEN" "$C_RESET"
      return 0
    fi
    sleep 2
    printf "."
  done
  printf " %stimeout (last http=%s)%s\n" "$C_RED" "$code" "$C_RESET"
  return 1
}

ollama_is_up() {
  local code
  code="$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 "$OLLAMA_URL/api/tags" 2>/dev/null || echo "000")"
  [ "$code" = "200" ]
}

# Pre-flight checks
require_cmd curl
require_cmd jq
if [ "$RUN_B" = true ]; then
  require_cmd docker
fi

if [ -z "$API_KEY" ]; then
  if [ ! -f "$ENV_FILE" ]; then
    printf "Error: ENV_FILE '%s' not found and API_KEY is not set.\n" "$ENV_FILE" >&2
    exit 1
  fi
  API_KEY="$(grep '^LITELLM_MASTER_KEY=' "$ENV_FILE" | head -n 1 | cut -d= -f2- | tr -d '\r' || true)"
fi

if [ -z "$OLLAMA_URL" ] && [ -f "$ENV_FILE" ]; then
  _ollama_api_base="$(grep '^OLLAMA_API_BASE=' "$ENV_FILE" | head -n 1 | cut -d= -f2- | tr -d '\r' || true)"
  if [ -n "$_ollama_api_base" ]; then
    _ollama_api_base="${_ollama_api_base%/}"
    OLLAMA_URL="${_ollama_api_base%/v1}"
  fi
fi
if [ -z "$OLLAMA_URL" ]; then
  OLLAMA_URL="http://127.0.0.1:11434"
fi
OLLAMA_HOST="${OLLAMA_URL#*://}"
OLLAMA_HOST="${OLLAMA_HOST%%[:/]*}"

if [ -z "$API_KEY" ]; then
  printf "Error: API_KEY / LITELLM_MASTER_KEY is empty.\n" >&2
  exit 1
fi

printf "%sHybrid Inference Gateway — Airlock & Failover Suite%s\n" "$C_BOLD" "$C_RESET"
printf "%sGateway:%s %s   %sOllama:%s %s\n" "$C_DIM" "$C_RESET" "$BASE_URL" "$C_DIM" "$C_RESET" "$OLLAMA_URL"

# ---------------------------------------------------------------------------
# Test A: Sensitivity Airlock & Coding Regression
# ---------------------------------------------------------------------------
if [ "$RUN_A" = true ]; then
  section "Test A — Sensitivity Airlock & Regression"
  SESSION_ID="airlock-test-$(date +%s)-$$"

  # A1: Standalone Luhn-valid synthetic SIN (Service Canada test SIN 046-454-286)
  call_chat "$API_KEY" '{
    "model": "cloud-frontier",
    "messages": [{"role": "user", "content": "Reply with OK only. Reference: 046-454-286"}],
    "max_tokens": 64
  }'
  assert_local_reroute A1 "Standalone Luhn SIN reroute" "sin_luhn"

  # A2: CRA/SIN keyword + sticky trigger
  call_chat "$API_KEY" "{
    \"model\": \"cloud-frontier\",
    \"metadata\": {\"session_id\": \"${SESSION_ID}\"},
    \"messages\": [{\"role\": \"user\", \"content\": \"Reply with OK only. My CRA SIN is 123-456-789.\"}],
    \"max_tokens\": 64
  }"
  assert_local_reroute A2 "CRA/SIN keyword + sticky pin" "sensitive_term"

  # A3: Sticky session follow-up (clean prompt in same session)
  call_chat "$API_KEY" "{
    \"model\": \"cloud-frontier\",
    \"metadata\": {\"session_id\": \"${SESSION_ID}\"},
    \"messages\": [{\"role\": \"user\", \"content\": \"Reply with OK only.\"}],
    \"max_tokens\": 64
  }"
  assert_local_reroute A3 "Sticky session follow-up" "sticky_session"

  # A4: Coding false-positive guard (lowercase math.sin + SQL alias t1)
  call_chat "$API_KEY" '{
    "model": "cloud-flash",
    "messages": [{"role": "user", "content": "Reply with OK only. In Python math.sin(0) is 0 and SQL alias t1 works."}],
    "max_tokens": 64
  }'
  assert_cloud_route A4 "Coding false-positive guard" "cloud-flash"

  # A5: CRA Business Number with program account suffix
  call_chat "$API_KEY" '{
    "model": "cloud-frontier",
    "messages": [{"role": "user", "content": "Reply with OK only. Account 123456789RC0001."}],
    "max_tokens": 64
  }'
  assert_local_reroute A5 "CRA Business Number reroute" "business_number"

  # A6: Optional virtual-key allowlist interaction
  if [ -n "$VSCODE_API_KEY" ]; then
    call_chat "$VSCODE_API_KEY" '{
      "model": "cloud-frontier",
      "messages": [{"role": "user", "content": "Reply with OK only. Reference: 046-454-286"}],
      "max_tokens": 64
    }'
    assert_local_reroute A6 "Virtual key reroute (allowlist)" "sin_luhn"
  else
    record_result SKIP A6 "Virtual key reroute (allowlist)" "Set VSCODE_API_KEY to test virtual-key allowlist"
  fi
fi

# ---------------------------------------------------------------------------
# Test B: Fail-Closed Classifier Fault Injection
# ---------------------------------------------------------------------------
if [ "$RUN_B" = true ]; then
  section "Test B — Fail-Closed Classifier Fault"

  if [ ! -f "$ENV_FILE" ]; then
    record_result FAIL B1 "Fault injection returns 503" "ENV_FILE '$ENV_FILE' not found"
    record_result SKIP B2 "Recovery after restoring flag" "Skipped due to missing ENV_FILE"
  else
    ENV_BACKUP_FILE="$(mktemp)"
    cp -p "$ENV_FILE" "$ENV_BACKUP_FILE"
    ENV_MODIFIED=true

    set_env_flag "$ENV_FILE" "SIMULATE_CLASSIFIER_FAILURE" "true"
    printf "  %sRecreating litellm with SIMULATE_CLASSIFIER_FAILURE=true...%s\n" "$C_DIM" "$C_RESET"
    if recreate_litellm && wait_for_litellm; then
      call_chat "$API_KEY" '{
        "model": "cloud-frontier",
        "messages": [{"role": "user", "content": "Reply with OK only."}],
        "max_tokens": 64
      }'
      if [ "$RESP_CODE" = "503" ]; then
        record_result PASS B1 "Fault injection returns 503" "$(format_meta) (zero cloud egress)"
      else
        record_result FAIL B1 "Fault injection returns 503" "expected http=503, got $(format_meta) ${RESP_ERR}"
      fi
    else
      record_result FAIL B1 "Fault injection returns 503" "litellm failed recreate/liveliness check"
    fi

    # Restore original .env immediately and verify recovery
    cat "$ENV_BACKUP_FILE" > "$ENV_FILE"
    ENV_MODIFIED=false
    rm -f "$ENV_BACKUP_FILE"
    ENV_BACKUP_FILE=""

    printf "  %sRestoring .env and recreating litellm...%s\n" "$C_DIM" "$C_RESET"
    if recreate_litellm && wait_for_litellm; then
      call_chat "$API_KEY" '{
        "model": "cloud-flash",
        "messages": [{"role": "user", "content": "Reply with OK only."}],
        "max_tokens": 64
      }'
      assert_cloud_route B2 "Recovery after restoring flag" "cloud-flash"
    else
      record_result FAIL B2 "Recovery after restoring flag" "litellm failed recreate/liveliness check after restore"
    fi
  fi
fi

# ---------------------------------------------------------------------------
# Test C: Local Outage (Fail-Closed vs. Failover)
# ---------------------------------------------------------------------------
if [ "$RUN_C" = true ]; then
  section "Test C — Local Outage (Ollama Stopped)"
  SKIP_C=false

  if ollama_is_up; then
    if [ "$NON_INTERACTIVE" = true ]; then
      record_result SKIP C1 "local-doc-analyst fails closed" "Ollama is still up at $OLLAMA_URL (--non-interactive)"
      record_result SKIP C2 "local-fast fails over to cloud" "Ollama is still up at $OLLAMA_URL (--non-interactive)"
      SKIP_C=true
    else
      printf "  %sOllama is currently reachable at %s.%s\n" "$C_YELLOW" "$OLLAMA_URL" "$C_RESET"
      printf "  Stop Ollama on the Mac Mini, then press Enter to run Test C (or type 's' to skip): "
      read -r _reply || _reply="s"
      if [ "$_reply" = "s" ] || [ "$_reply" = "S" ]; then
        record_result SKIP C1 "local-doc-analyst fails closed" "Skipped by user"
        record_result SKIP C2 "local-fast fails over to cloud" "Skipped by user"
        SKIP_C=true
      elif ollama_is_up; then
        record_result SKIP C1 "local-doc-analyst fails closed" "Ollama is still reachable at $OLLAMA_URL"
        record_result SKIP C2 "local-fast fails over to cloud" "Ollama is still reachable at $OLLAMA_URL"
        SKIP_C=true
      fi
    fi
  fi

  if [ "$SKIP_C" = false ]; then
    # C1: local-doc-analyst must fail closed (5xx, no cloud fallback)
    call_chat "$API_KEY" '{
      "model": "local-doc-analyst",
      "messages": [{"role": "user", "content": "Reply with OK only."}],
      "max_tokens": 64
    }'
    if [[ "$RESP_CODE" =~ ^5[0-9]{2}$ ]] && [[ "$RESP_MODEL" != *gemini* ]] && ! is_positive_cost "$RESP_HDR_COST"; then
      record_result PASS C1 "local-doc-analyst fails closed" "$(format_meta) (zero cloud egress)"
    else
      record_result FAIL C1 "local-doc-analyst fails closed" "expected 5xx (no gemini/cost), got $(format_meta) ${RESP_ERR}"
    fi

    # C2: local-fast must fail over to cloud-flash (gemini)
    call_chat "$API_KEY" '{
      "model": "local-fast",
      "messages": [{"role": "user", "content": "Reply with OK only."}],
      "max_tokens": 64
    }'
    if [ "$RESP_CODE" = "200" ] && {
      [[ "$RESP_MODEL" == *gemini* ]] ||
      { [ "$RESP_MODEL" = "cloud-flash" ] && { is_positive_cost "$RESP_HDR_COST" || { [ -n "$RESP_HDR_API_BASE" ] && [ -n "$OLLAMA_HOST" ] && [[ "$RESP_HDR_API_BASE" != *"$OLLAMA_HOST"* ]]; }; }; }
    }; then
      record_result PASS C2 "local-fast fails over to cloud" "$(format_meta)"
    else
      record_result FAIL C2 "local-fast fails over to cloud" "expected 200+cloud failover, got $(format_meta) ${RESP_ERR}"
    fi

    printf "  %sReminder:%s Start Ollama back up on the Mac Mini (%s).\n" "$C_DIM" "$C_RESET" "$OLLAMA_URL"
  fi
fi

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
printf "\n%sSummary:%s %s%d passed%s, %s%d failed%s, %s%d skipped%s\n" \
  "$C_BOLD" "$C_RESET" \
  "$C_GREEN" "$PASS_COUNT" "$C_RESET" \
  "$C_RED" "$FAIL_COUNT" "$C_RESET" \
  "$C_YELLOW" "$SKIP_COUNT" "$C_RESET"

if [ "$FAIL_COUNT" -gt 0 ]; then
  exit 1
fi
exit 0
