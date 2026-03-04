# PeachPal

A FastAPI chat application that serves as a frontend for an LLM, themed around peaches. PeachPal connects to a vLLM backend (optionally through a Guardrails Orchestrator) and streams responses to users via Server-Sent Events (SSE).

## Architecture

```
Browser  -->  PeachPal (FastAPI)  -->  Guardrails Orchestrator Gateway  -->  vLLM
                                          /all/v1/chat/completions
                                   or  /passthrough/v1/chat/completions
```

- **Guardrails enabled**: Requests go through `/all/v1/chat/completions` where the orchestrator applies content detectors (HAP, prompt injection, regex, language detection) before and after the LLM call.
- **Guardrails disabled**: Requests go through `/passthrough/v1/chat/completions`, bypassing all detectors and proxying directly to vLLM.

## Project Structure

```
peachpal/
├── app_fastapi.py      # FastAPI server with SSE streaming
├── requirements.txt    # Python dependencies
└── static/
    └── index.html      # Chat UI frontend
```

## Endpoints

| Route        | Method | Description                    |
|--------------|--------|--------------------------------|
| `/`          | GET    | Serves the chat UI             |
| `/api/chat`  | POST   | SSE streaming chat endpoint    |
| `/health`    | GET    | Health check                   |
| `/metrics`   | GET    | Prometheus metrics             |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GUARDRAILS_ENABLED` | `true` | Route through orchestrator detectors (`true`) or passthrough (`false`) |
| `GUARDRAILS_ORCHESTRATOR_SERVICE_SERVICE_HOST` | `localhost` | Orchestrator gateway hostname |
| `GUARDRAILS_ORCHESTRATOR_SERVICE_SERVICE_PORT_GATEWAY` | `8090` | Orchestrator gateway port |
| `VLLM_MODEL` | `llama32` | Model name to pass in requests |
| `VLLM_API_KEY` | _(empty)_ | Optional bearer token for the API |
| `MAX_TOKENS` | `200` | Maximum tokens in LLM response |
| `TEMPERATURE` | `0` | LLM sampling temperature |
| `LOG_LEVEL` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

The system prompt is loaded from `/system-prompt/prompt` if the file exists (mounted via ConfigMap in Kubernetes), otherwise a default peach-themed prompt is used.

## Running Locally

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variables
export GUARDRAILS_ORCHESTRATOR_SERVICE_SERVICE_HOST="your-orchestrator-host"
export GUARDRAILS_ORCHESTRATOR_SERVICE_SERVICE_PORT_GATEWAY="443"
export VLLM_MODEL="llama32-fp8"
export GUARDRAILS_ENABLED="true"
export LOG_LEVEL="DEBUG"

# Run the server
python app_fastapi.py
```

The app will be available at `http://localhost:8080`.

## Guardrails Detection Types

When guardrails are enabled, the orchestrator can flag content with:

| Detector | Description |
|----------|-------------|
| `hap` | Hate, Abuse, and Profanity detection |
| `prompt_injection` | Prompt injection attempts |
| `regex_competitor` | Off-topic fruit/content detection |
| `language_detection` | Non-English language detection |

Each detection type is displayed with a distinct color in the chat UI.
