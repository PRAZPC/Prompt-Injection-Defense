# Team setup | Prompt-Injection-Defense

Each person works in their own clone. All local paths below start at the folder containing README.md. Get the code from GitHub and the model from the Google Drive folder Prazwal shared with the team.

## First setup on Windows

Install Git and Python 3.11. If you already cloned the repo, open that clone and run `git pull --ff-only origin main` from `main`. Otherwise clone it from GitHub.

In the shared Drive folder, open `models/deberta-v3-base-seed-42/final_model/`. Download the seven inference files listed below and place them directly in `checkpoints/deberta-v3-base/seed-42/final_model/` inside the clone. If Drive wraps the folder download in a ZIP, extract it and copy those files into the local destination. The CPU check uses that exact path. Training checkpoints and datasets are optional for this step.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch transformers==4.48.3 sentencepiece protobuf pytest
.\.venv\Scripts\python.exe scripts/check_seed42.py
git status --short
```

The install command covers the classifier check and pytest. The Transformers version matches the saved model config. A successful check prints “Seed-42 weights verified” and “CPU inference OK”. It verifies the weights, labels and a single prediction. If the check reports a missing file, confirm that the model files sit directly under the local `final_model/`. In VS Code select the interpreter at `.venv/Scripts/python.exe`.

## Where everything goes

```text
Prompt-Injection-Defense/
  checkpoints/                         local, ignored by Git
    deberta-v3-base/
      training_summary.json            optional run summary
      seed-42/
        final_model/                   shared inference folder
          model.safetensors
          config.json
          tokenizer.json
          tokenizer_config.json
          special_tokens_map.json
          added_tokens.json
          spm.model
        metrics.json                   optional results
        evaluation/                    optional plots and tables
        test_predictions.parquet       optional held-out predictions
        checkpoint-4496/               optional training state
        checkpoint-8992/               optional training state
  data/                                local, ignored by Git
    raw/                               source files
    processed/filter/colab-seed-42/
      splits/                          train, validation, test_all
      manifests/                       source versions
      audit/                           quality checks
      test_sources/                    separate test sets
    indexes/                           proposed generated retrieval indexes
    runs/                              proposed raw experiment logs
  src/pipeline/                        runtime code
  src/train/                           training code
  config/                              shared YAML settings
  scripts/                             commands for setup, runs and scoring
  tests/fixtures/qa/                   small synthetic examples only
  tests/                               unit and integration tests
  docs/                                guides and reviewed summaries
  .venv/                               created independently on each PC
```

## Choose the files you need

- **Using the detector** requires the seven inference files and Python dependencies. Load final_model with local_files_only=True. Use the seed-42 Drive export for this check. No training_args.bin is needed for inference.
- **Reviewing results** requires the optional metrics and evaluation folders. Use held-out predictions only for final reporting.
- **Reproducing training** requires a separate authorized copy of data/processed/filter/colab-seed-42, the actual Colab training notebook, settings and environment versions. Preserve the directory tree. Read either CSV or Parquet per split. Use train for fitting, validation for threshold selection and test_all only for final scoring. The scaffold src/train/filter_bert.py alone cannot reproduce Colab. Keep a reviewed notebook in notebooks/ after removing secrets, private outputs and personal paths.
- **Resuming an interrupted run** requires its complete trusted checkpoint directory including optimizer, scheduler and trainer state. Keep new experiments under checkpoints/deberta-v3-base/<new-run-id>/ so seed-42 stays unchanged.
- **Working on retrieval or L6** can begin with synthetic documents and fixed responses before downloading any weights. Retrieval needs its own sentence encoder. Agree on its revision and normalization before integrating.

## First contributions

These are target files. Create missing modules and tests on the relevant branch. Agree on chunk IDs, text, source, rank, cited IDs and response status first.

| Owner | First branch | Files and handoff |
| --- | --- | --- |
| Prazwal | feat/pipeline-contracts | Define src/pipeline/contracts.py and sample objects. Then own retrieve.py, prompt_builder.py, generator.py, rules.py, policy.py and run.py in that folder. |
| Sostika | feat/ingest-and-chunk | Own src/pipeline/ingest.py, chunk.py, embeddings.py and index.py. Hand Prazwal the index loader. On feat/l3-deberta implement filter.py and tests/test_filter.py using the verified export. |
| Sujal | data/qa-smoke-fixtures | Create tests/fixtures/qa/documents.csv and cases.csv. On feat/l6-output-guard implement src/pipeline/output_guard.py and tests/test_output_guard.py. Add scripts/score_runs.py for evaluation. |

Use this example for Sostika, substituting your own branch and files. Start each new task from updated main. Open a PR into main, have a teammate review it, and merge contracts before dependent integration changes.

```powershell
git switch main
git pull --ff-only
git switch -c feat/ingest-and-chunk
# Implement the files and tests before continuing
.\.venv\Scripts\python.exe -m pytest tests/test_ingest.py
git add src/pipeline/ingest.py src/pipeline/chunk.py tests/test_ingest.py
git diff --cached --stat
git commit -m "Add document ingestion and stable chunk IDs"
git push -u origin feat/ingest-and-chunk
```

Keep ZIPs outside the clone or inside checkpoints/. Never force-add weights, datasets or credentials. Share any new model version separately and record its run ID in the PR.
