# PMU RAG Evaluation Pipeline

This project evaluates answers from a Prince Mohammad Bin Fahd University (PMU)
retrieval-augmented generation (RAG) API against a JSONL test dataset. It sends
each question to the API, uses a Gemini model on Vertex AI to compare the
generated answer with the expected answer, and writes a JSON report.

## How it works

1. Load questions and expected answers from the dataset.
2. Send each question to the RAG endpoint using a Google ID token and a
   RAG API key in the `X-API-Key` header.
3. Ask Gemini to score correctness, completeness, and factual consistency
   independently, each from 0 to 1.
4. Average the three scores. An answer passes when its average is at least
   `PASS_THRESHOLD` (0.8 by default).
5. Write a summary report and append each completed result to a checkpoint.

Requests run concurrently and are retried on failures. The judge prompt treats
the question and answers as data and asks for evidence-based scoring. Gemini
scores are model judgments, not a substitute for human review.

## Prerequisites

- Python 3.13 (the version used by the included Docker image).
- A reachable RAG API that accepts `POST` requests with `{"query": "..."}`.
  The response field containing the answer is configurable; confirm it with
  the RAG developer (the current default is `ai_summary`).
- A Google Cloud project with Vertex AI enabled, access to the selected Gemini
  model, and Application Default Credentials (ADC) authorized to use Vertex AI.
- Permission to invoke the RAG service. For Cloud Run, the caller needs
  `roles/run.invoker` on that service, along with the required RAG API
  key. Local ADC must be able to obtain an ID token accepted by the service;
  for impersonated credentials the pipeline requests a token for the configured
  audience.

Running an evaluation calls external services and may incur Google Cloud and
API usage charges.

## Quick start

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/firoz-briotech/pmu-rag-testing-pipeline.git
cd pmu-rag-testing-pipeline
python -m venv .venv
```

Activate it and install the dependencies:

```bash
# macOS/Linux
source .venv/bin/activate
python -m pip install -r requirements.txt
```

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For local Google Cloud authentication, configure ADC (the Google Cloud CLI is
needed for this command):

```bash
gcloud auth application-default login
```

The pipeline uses ADC, which may be a different account from the one used by
`gcloud auth print-identity-token`. Ensure the ADC identity has the required
permissions; a successful manual call with a different account does not verify it.

Create a `.env` file in the project root and fill in your own values:

```dotenv
RAG_API_URL=https://pmu-pre-admissions-rag-api-bwwoe4hakq-wx.a.run.app/chat
RAG_API_KEY=YOUR_API_KEY
GOOGLE_CLOUD_PROJECT=YOUR_PROJECT_ID
GOOGLE_CLOUD_LOCATION=global
GEMINI_MODEL=YOUR_GEMINI_MODEL
```

Use the API key provided for the new RAG service. If the response uses a field
other than `ai_summary`, set `RAG_ANSWER_FIELD` to the actual top-level field
name. If the endpoint uses a custom domain, also set `RAG_ID_TOKEN_AUDIENCE` to
the service's `https://...run.app` URL, without the endpoint path. Do not
commit `.env` or credentials.

Run the evaluation:

```bash
python evaluation_pipeline.py
```

By default, the report is written to `output/evaluation_report.json` and the
checkpoint to `output/evaluation_report.partial.jsonl`. Progress and errors
are emitted as structured JSON logs.

## Configuration

The pipeline reads environment variables, including values from a local `.env`
file. Set the required values for your environment before running.

| Variable | Default | Description |
| --- | --- | --- |
| `RAG_API_URL` | New pre-admissions Cloud Run `/chat` URL | Full URL of the RAG endpoint, including its path. |
| `RAG_API_KEY` | Empty | Value sent in the `X-API-Key` header. The legacy `MIDDLEWARE_API_KEY` is accepted if this is unset. |
| `GOOGLE_CLOUD_PROJECT` | Empty | Google Cloud project used for Vertex AI. |
| `GOOGLE_CLOUD_LOCATION` | `global` | Vertex AI location. |
| `GEMINI_MODEL` | Unset | Gemini model used as the judge. |
| `RAG_ID_TOKEN_AUDIENCE` | URL origin of `RAG_API_URL` | ID token audience; set this to the Cloud Run service URL when using a custom domain. |
| `RAG_ANSWER_FIELD` | `ai_summary` | Top-level JSON response field containing the generated answer; confirm the new API's response format. |
| `INPUT_JSONL` | `data/test_dataset.jsonl` | Input dataset path. |
| `OUTPUT_JSON` | `output/evaluation_report.json` | Final report path. |
| `CHECKPOINT_JSONL` | Sibling of the output, with `.partial.jsonl` suffix | Checkpoint path. |
| `PASS_THRESHOLD` | `0.8` | Minimum average score for a passing answer. |
| `EVAL_CONCURRENCY` | `5` | Maximum number of cases evaluated concurrently. |
| `EVAL_MAX_RETRIES` | `4` | Maximum attempts for RAG and judge calls. |
| `LOG_LEVEL` | `INFO` | Minimum log level, such as `DEBUG`, `INFO`, or `WARNING`. |

## Dataset format

The included dataset is `data/test_dataset.jsonl`. Each non-empty line must be
a JSON object with `id`, `Question`, and `Answer` fields. `document_name` (or
`file_name`) and `source_url` are optional report metadata.

```json
{"id": 1, "Question": "Example question?", "Answer": "Expected answer.", "document_name": "example.txt", "source_url": "https://example.com"}
```

Point `INPUT_JSONL` at another file to evaluate a different dataset. The
repository ignores other files under `data/` by default.

## Reports and checkpoints

The report includes run configuration and duration, total and evaluated cases,
correct and incorrect counts, errors, score averages, and details of incorrect
or failed cases in `mismatches`. Accuracy is calculated over successfully
evaluated cases; pass rate and evaluation coverage use the total case count.
Check the error count and coverage alongside accuracy.

The checkpoint contains one JSON object per completed case, including passes,
failures, and errors. It helps inspect partial results after an interrupted run,
but is **not** used to resume a run: the pipeline deletes the existing
checkpoint at the start of each run. Preserve it elsewhere before rerunning if
needed. Generated reports and checkpoints are ignored by Git.

Individual case errors are recorded in the report and logs; inspect those
results rather than relying solely on the process exit status.

## Docker

The included `Dockerfile` builds an image with Python 3.13, the pipeline, and
the dataset:

```bash
docker build -t pmu-rag-evaluation .
```

At runtime, supply the configuration and usable Google ADC to the container.
Mount a writable output directory or otherwise persist the report outside the
container; files written only inside the container are not durable. On Cloud
Run, attach an appropriately authorized service account.
