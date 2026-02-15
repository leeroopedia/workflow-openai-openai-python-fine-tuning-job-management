# OpenAI Fine-Tuning Job Management

> Manage the complete fine-tuning lifecycle for OpenAI models -- from data validation and upload through job creation, monitoring, and model deployment.

## Overview

### What is this?

A workflow that wraps the OpenAI Python SDK's fine-tuning APIs into a structured, scriptable pipeline. It handles training data validation, file upload (including chunked upload for large datasets), fine-tuning job creation with configurable hyperparameters, real-time job monitoring, and inference against the resulting fine-tuned model.

### Why use this?

Fine-tuning an OpenAI model involves several API calls that must be coordinated in sequence: prepare data, upload files, create jobs, poll for status, then use the model. This workflow provides ready-made scripts and a composable Python library so you can run the entire process from the command line or integrate it into your own automation without stitching together raw API calls.

### When to use this?

Use this when prompt engineering alone isn't producing the consistency or quality you need, and you have a dataset of example conversations that demonstrate the desired behavior.

**Example use cases:**
- Training a customer support model that follows your company's tone and policies
- Building a domain-specific assistant (legal, medical, financial) with specialized knowledge
- Creating a model that outputs structured data in a consistent format
- Adapting a model for a specific language style or classification task

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key with fine-tuning permissions
- Training data in JSONL chat format

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-openai-openai-python-fine-tuning-job-management.git
cd workflow-openai-openai-python-fine-tuning-job-management
pip install -r requirements.txt
```

### Set your API key

```bash
export OPENAI_API_KEY="sk-..."
```

### Basic Usage

```bash
# 1. Validate your training data
python scripts/validate_data.py data/training_data.jsonl

# 2. Upload data and start a fine-tuning job
python scripts/upload_and_train.py --training-file data/training_data.jsonl --model gpt-4o-mini-2024-07-18

# 3. Monitor the job
python scripts/monitor_job.py <job_id> --events --wait

# 4. Test the fine-tuned model
python scripts/test_model.py <model_id> --prompt "Your test question"
```

---

## Project Structure

```
workflow-openai-openai-python-fine-tuning-job-management/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default fine-tuning configuration
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── validator.py          # JSONL training data validation
│   │   └── formatter.py          # Training example formatting utilities
│   ├── jobs/
│   │   ├── __init__.py
│   │   └── manager.py            # Fine-tuning job lifecycle manager
│   ├── models/
│   │   ├── __init__.py
│   │   ├── inference.py          # Chat completion with fine-tuned models
│   │   └── lifecycle.py          # Model listing and deletion
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML configuration loader
│       └── client.py             # OpenAI client initialization
├── scripts/
│   ├── validate_data.py          # Validate training data
│   ├── upload_and_train.py       # Upload data and create a job
│   ├── monitor_job.py            # Monitor job progress
│   └── test_model.py             # Test a fine-tuned model
├── examples/
│   ├── example_training_data.jsonl  # Sample training data
│   └── full_workflow.py             # End-to-end Python example
└── tests/
    └── test_validator.py         # Validation unit tests
```

**Why this structure?** Fine-tuning is a multi-stage ML training workflow. The `src/` package is split by responsibility -- data preparation, job management, and model usage -- so each stage can be used independently or composed together. The `scripts/` directory provides CLI entry points for each stage, and `config/` externalizes hyperparameters and settings.

---

## Configuration

The `config/default.yaml` file controls job settings. Copy it to create experiment-specific configs.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model` | Base model to fine-tune | `gpt-4o-mini-2024-07-18` |
| `training_file` | Path to JSONL training data | `data/training_data.jsonl` |
| `validation_file` | Path to optional validation data | `null` |
| `suffix` | Custom suffix for fine-tuned model name (max 64 chars) | `null` |
| `seed` | Random seed for reproducibility | `null` |
| `hyperparameters.n_epochs` | Number of training epochs | `"auto"` |
| `hyperparameters.batch_size` | Training batch size | `"auto"` |
| `hyperparameters.learning_rate_multiplier` | Learning rate multiplier | `"auto"` |
| `monitoring.poll_interval_seconds` | Seconds between status checks | `30` |

---

## Detailed Usage

### Step 1: Prepare Training Data

Training data must be a JSONL file where each line is a JSON object with a `messages` array in the OpenAI chat format:

```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

Each example must include at least one `user` and one `assistant` message. The `assistant` messages are what the model learns to produce.

See `examples/example_training_data.jsonl` for a complete sample.

### Step 2: Validate Data

```bash
python scripts/validate_data.py data/training_data.jsonl --verbose
```

The validator checks for:
- Valid JSON on every line
- Required `messages` field with proper structure
- Valid message roles (`system`, `user`, `assistant`, `tool`, `function`, `developer`)
- At least one `assistant` message per example
- Minimum example count (warns below 10)

### Step 3: Upload and Train

```bash
# Using config file
python scripts/upload_and_train.py --config config/default.yaml --wait

# Using CLI flags
python scripts/upload_and_train.py \
    --training-file data/train.jsonl \
    --validation-file data/val.jsonl \
    --model gpt-4o-mini-2024-07-18 \
    --suffix "my-experiment" \
    --wait
```

For files larger than 512MB, the upload automatically uses the chunked upload API.

### Step 4: Monitor Jobs

```bash
# List all jobs
python scripts/monitor_job.py --list

# Check specific job status
python scripts/monitor_job.py ftjob-abc123 --events

# Wait for completion
python scripts/monitor_job.py ftjob-abc123 --wait --poll-interval 60

# Cancel a job
python scripts/monitor_job.py ftjob-abc123 --cancel
```

### Step 5: Test the Model

```bash
# List fine-tuned models
python scripts/test_model.py --list

# Test with a prompt
python scripts/test_model.py ft:gpt-4o-mini:org:suffix:id \
    --system "You are a customer support assistant." \
    --prompt "How do I reset my password?" \
    --temperature 0.7

# Delete a model when no longer needed
python scripts/test_model.py ft:gpt-4o-mini:org:suffix:id --delete
```

### Python API

You can also use the library directly:

```python
from src.utils.client import create_client
from src.jobs.manager import FineTuningManager
from src.models.inference import run_inference

client = create_client()
manager = FineTuningManager(client)

# Upload and create job
file_id = manager.upload_training_file("data/train.jsonl")
job = manager.create_job(training_file_id=file_id, model="gpt-4o-mini-2024-07-18")

# Wait for completion
completed = manager.wait_for_completion(job.id)

# Use the model
completion = run_inference(
    client, completed.fine_tuned_model,
    messages=[{"role": "user", "content": "Hello"}],
)
print(completion.choices[0].message.content)
```

---

## Development

### Running Tests

```bash
python -m pytest tests/ -v
```

Or run directly:

```bash
python tests/test_validator.py
```

---

## References

- [OpenAI Fine-tuning Guide](https://platform.openai.com/docs/guides/fine-tuning)
- [OpenAI Fine-tuning API Reference](https://platform.openai.com/docs/api-reference/fine-tuning)
- [OpenAI Python SDK](https://github.com/openai/openai-python)

---

## License

MIT
