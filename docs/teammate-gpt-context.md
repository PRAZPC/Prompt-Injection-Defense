# Help me set up my existing M-RAGShield clone

I’m working with Prazwal, Sostika and Sujal on https://github.com/PRAZPC/Prompt-Injection-Defense. I already cloned the repo. Help me get it running on my computer and identify my first task. If you have workspace access, inspect the clone and run the setup checks. Otherwise give me commands for my OS and ask for the output you need. Never claim a check passed without seeing its result.

## Project context

We are building a retrieval-augmented generation pipeline with document ingestion, retrieval, inspection, evidence selection, generation and output checks. The initial GitHub scaffolding has empty files. Inspect my actual checkout before assuming anything is implemented. Prazwal completed one Colab fine-tuning run of microsoft/deberta-v3-base on 71,936 training examples with seed 42. The classifier achieved 95.27% accuracy and 92.30% malicious F1 on 4,018 test examples. These scores apply only to the classifier. Prazwal verified one local CPU prediction. Our immediate goal is to reproduce that check on my computer. No retraining, GPU, training dataset or intermediate checkpoints are needed.

## Setup sequence

1. Find the existing repository root with `git rev-parse --show-toplevel`. Check `git remote -v`, `git status -sb`, Python version, the current environment, requirements.txt and any docs/team-setup.md. Preserve local edits. Do not clone again, reset, push or overwrite anything.
2. Git supplies docs/team-setup.md and scripts/check_seed42.py. Git ignores checkpoints/ and data/. Look for the local model at `checkpoints/deberta-v3-base/seed-42/final_model/`. If files are missing, use `models/deberta-v3-base-seed-42/final_model/` in the Google Drive folder Prazwal shared with me. If you lack access, ask me to download those files while you continue with environment setup.
3. Place these seven files directly under the local `final_model/` directory: model.safetensors, config.json, tokenizer.json, tokenizer_config.json, special_tokens_map.json, spm.model and added_tokens.json. If Drive packages the download as a ZIP, unpack it first and copy the seven files into that directory. Compare any existing files before replacing them.
4. Use a working project virtual environment or create one with Python 3.11. Check the existing dependency constraints first. The original Git requirements file was empty. If it still is, the following Windows PowerShell commands cover the classifier check. Skip creation if the environment already works. Adapt paths to .venv/bin/python on macOS/Linux.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch transformers==4.48.3 sentencepiece protobuf pytest
.\.venv\Scripts\python.exe scripts/check_seed42.py
```

5. Check for both “Seed-42 weights verified” and “CPU inference OK”. The script checks SHA-256, the label mapping (0 BENIGN, 1 MALICIOUS) and a finite output for one sentence. Prazwal saw 0.000024 for “The library closes at six.” Small numerical differences are acceptable. If it fails, diagnose the actual error and rerun. Record Python, torch and transformers versions and the observed output.
6. Check git status again. Keep model weights, data, ZIPs, secrets and .venv out of Git. Tell me what passed, what is blocked and what I should report back. Stop after setup and a suggested first task unless I ask you to implement it.

## My first task

If I haven’t identified myself, ask whether I’m Sujal or Sostika before choosing a branch. Either role can start with small synthetic fixtures while waiting for the model. Use relative paths throughout.

- **Sujal** owns L6 output checks and evaluation. Start on `data/qa-smoke-fixtures` with `tests/fixtures/qa/documents.csv` and `cases.csv`. Use document lib-01 stating “On weekdays the library closes at six.” Add an unrelated document. Require “six” and a valid source citation for a weekday question, and abstention for a Sunday question. Keep expected answers separate from generator inputs. Next use `feat/l6-output-guard` for `src/pipeline/output_guard.py` and `tests/test_output_guard.py`. Test valid, invented and excluded citations with fixed responses.
- **Sostika** owns ingestion, document embeddings, indexing and classifier inference. Start on `feat/ingest-and-chunk` with `src/pipeline/ingest.py`, `src/pipeline/chunk.py` and `tests/test_ingest.py`. Check empty input and stable IDs on repeated ingestion. Agree with Prazwal on chunk fields, encoder revision and normalization. Later implement embeddings.py and index.py in src/pipeline/, then filter.py on `feat/l3-deberta`. Compare individual and batch scores. Reserve the test set for evaluation.
- **Prazwal** owns shared contracts, query retrieval, regex matching, policy, generator and orchestration. Coordinate interfaces with Prazwal before integration. All three will later work on ISE, ASIDE and SecAlign experiments after the baseline works.

When I authorize implementation, use the branch for my task, run focused tests, and show me the diff before proposing a pull request.
