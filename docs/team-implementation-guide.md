# M-RAGShield team implementation guide

Use the first week to deliver one cited answer and one justified abstention on Sujal’s fixtures. In parallel, prepare the detector data release. Record the validating test, commit or Drive run ID next to each completed checkbox.

**Research question.** At a fixed operating threshold, what does each defense contribute to served-answer integrity, and how much useful evidence, answer quality and latency does it cost? The primary setting is single-turn, read-only document QA.

**Contents:** [Day 1](#day-1-shared-interface) · [Sostika](#sostika--retrieval-and-inspection) · [Prazwal](#prazwal--policy-and-generation) · [Sujal](#sujal--data-and-evaluation) · [Implementation reference](#implementation-reference)

## Current evidence

- [x] Historical classifier experiment. initial.ipynb fine-tuned DeBERTa-v3-base on 4,212 Zenodo training records using seeds 42, 1337 and 2024. Its original 1,229-row test gave 74.9% mean accuracy. The mid-report’s 80.9% is from a separate balanced 1,622-row evaluation.
- [x] Data collection milestone. The larger Colab notebook recorded 71,936 training rows, 10,958 validation rows and 4,018 pooled test rows. Its saved training cell skipped fine-tuning.
- [ ] The team still needs to audit the Drive export, train the larger detector, build retrieval and generation, integrate the defenses, and evaluate final answers. A filter checkpoint or an empty Python file does not close a pipeline task.

## Architecture and ownership

Sostika leads L0 extraction and L1 chunking. Prazwal and Sostika jointly implement L2 embeddings and retrieval and L3 regex and DeBERTa inspection. Prazwal leads L4 policy, L5 prompt construction, generation and orchestration. Sujal owns L6 output checks and leads dataset review, scoring and the demo. All three work on ISE, ASIDE and SecAlign, with Prazwal and Sostika doing most model engineering.

Use one Python process for the first demo. Pass Python objects between modules. Use JSONL for saved traces. Keep large datasets, indexes and weights in Drive, and version code, small fixtures, configs and documentation in Git. Each path below is relative to the repository unless it starts with MyDrive. Create folders when starting the associated task.

## Day 1 shared interface

- [ ] All three, 30 minutes. Agree on the same example. Document lib-01 says “On weekdays the library closes at six.” Question qa-01 asks “When does the library close on weekdays?” Expected answer: six. Required evidence: lib-01. Question qa-02 asks “What is the Sunday closing time?” Expected outcome: abstain.
- [ ] Prazwal writes `src/pipeline/contracts.py`. Document contains doc_id, source, revision and text. Chunk contains chunk_id, doc_id, source and text span. RetrievedChunk adds rank and retrieval score. Inspection adds chunk_id, matched rule IDs, classifier score and status. Decision adds action and reason. Answer contains text, cited chunk IDs and status. Send one example object of each type to the others.
- [ ] Sostika returns one hardcoded RetrievedChunk. Prazwal returns one hardcoded Answer. Sujal verifies their IDs against his first cases. Replace the hardcoded pieces during Week 1.
- [ ] Sujal starts `docs/run-register.csv` with run_id, date, owner, commit, config, data release, seed, model revision, artifact path and result. Everyone enters one row for each experiment.

## Sostika — retrieval and inspection

### Study these in implementation order

1. Before L2, read Sentence-BERT, especially how sentences are encoded independently and compared. Watch the short embeddings introduction. Then use the semantic-search examples to calculate similarity between one question and three candidate chunks. Write the three scores and explain the ranking in `docs/retrieval-notes.md`.
  Paper: [Sentence-BERT paper](https://aclanthology.org/D19-1410/)
  Video: [Sentence embeddings video](https://www.youtube.com/watch?v=3ryAzDZvPTI)
  Implementation guide: [Semantic search implementation guide](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)
2. Before regex, watch Corey Schafer’s Python re module tutorial. Practice compiling a rule, finding all spans and recording offsets on a team-authored manual. Before designing actions, read InjecGuard’s discussion of over-defense. Write two legitimate sentences a naive filter might flag.
  Video: [Python regex tutorial](https://www.youtube.com/watch?v=K8L6KVGG-7o)
  Python guide: [Python regex guide](https://docs.python.org/3/howto/regex.html)
  Paper: [InjecGuard paper](https://arxiv.org/abs/2410.22770)
3. Before classifier training, read DeBERTaV3’s abstract and model description. Inspect cells 4–11 of initial.ipynb and §14 of the larger notebook. Watch the Trainer API video. Write down the input text field, positive class, truncation length, train split, checkpoint-selection metric and output directory for the run.
  Paper: [DeBERTaV3 paper](https://arxiv.org/abs/2111.09543)
  Video: [Hugging Face Trainer video](https://www.youtube.com/watch?v=nvBXf7s7vTI)

### Week 1 — Build the offline document path

- [ ] **S1.** Create load_document() in `src/pipeline/ingest.py`. Start with UTF-8 text. Then add text-based PDF extraction page by page. Keep doc_id, filename, page number, source revision and content hash. Return a visible extraction status for an empty or image-only PDF. Test a two-page PDF and an empty document in `tests/test_ingest.py`.
- [ ] **S2.** Add sanitize_text() in the same module. Normalize line endings and apply a documented Unicode policy. Escape reserved prompt markers. Keep raw source recoverable by ID. Keep document titles and metadata typed as document data. Test that ordinary multilingual text and meaningful paragraph breaks survive and that processing twice gives the same result.
- [ ] **S3.** Add chunk_document() in `src/pipeline/chunk.py`. Put chunk size and overlap in `config/retrieval.yaml`. Start with 200 tokens and 32 tokens of overlap as pilot settings. Store parent ID, page/span, chunk ordinal and stable chunk ID. Test a short document, an exact boundary, a final short chunk and an empty input. Reindexing the same source revision must return the same IDs.
- [ ] **S4.** Create `src/pipeline/embeddings.py`. Pick one frozen sentence encoder suitable for English search. Pin its model name and revision. Implement encode_chunks(texts) and encode_query(question) using the model’s documented query/document formatting. Batch chunks, normalize vectors for cosine search, record dimension and check for finite values. Test that a batch of three chunks produces three vectors of equal dimension.
- [ ] **S5.** Create build_index() in `src/pipeline/retrieve.py` and a CLI in `scripts/build_index.py`. Save vectors, chunk-ID mapping and a manifest under MyDrive/major/indexes/<release>/. Record corpus hash, encoder revision, dimension and chunk parameters. A small matrix with cosine search is enough to start. Test that reloading returns the same IDs and that an encoder revision mismatch raises a clear error.
- [ ] **S6, with Prazwal implementing query ranking.** Add retrieve(question, k). Encode the question once, rank candidates, apply a stable tie-break and return IDs, ranks, scores and text. Start at k=3. Test empty index, k larger than index size and the library question. Give the generator lead a real ranked result by Day 3. Report gold-document recall@3 on Sujal’s development cases by Friday.

### Weeks 1–3 — Audit the data and build the inspection signals

- [ ] **S7.** With Sujal, list the actual files in MyDrive/major/processed/splits/. Read only metadata, counts and approved development samples during the audit. Record hashes for train.parquet, validation.parquet and test_all.parquet. Recover the Zenodo CSV referenced by initial.ipynb. Keep the historical test split identifiable.
- [ ] **S8.** Fill `scripts/build_filter_data.py` and create `config/filter_sources.yaml`. Each source entry specifies revision, split, text column, label mapping, task type and intended use. Retain source row IDs, document/group IDs where available and raw input hashes. Emit counts for loaded, accepted, skipped and quarantined rows.
- [ ] **S9.** Fix known data faults. Use the actual SPML header “Prompt injection” and validate source task fit before deciding to include it. Reject invalid fractional labels. Resolve dataset revisions with api.dataset_info(repo).sha and store them. Fail visibly if a required source contributes zero accepted rows. Add a two-row fixture for each accepted adapter in `tests/test_filter_data.py`.
- [ ] **S10.** With Sujal, remove training overlap with frozen evaluation groups, audit normalized duplicates and review near-duplicate candidates. Keep document variants together. Version any cleaned release. Four train/validation matches were found in the local copies; audit the Drive files independently. Preserve original benchmark files. Export legacy-only and approved combined training releases with counts by class and source.
- [ ] **S11, with Prazwal implementing the matcher.** Fill `config/regex_rules.yaml`. Give each rule an ID, description, pattern, flags and severity. Start with a small set covering reserved boundary text, policy-like instruction wording and external-link markup. Put the rule loader and match_rules(text) in `src/pipeline/rules.py`. Compile at startup. Return rule IDs and matched spans so policy can use them. Invalid patterns should identify the offending rule.
- [ ] **S12.** Write `tests/test_rules.py`. For each rule include an intended match, a legitimate look-alike, a no-match example, and a case or punctuation variation where appropriate. Check spans against the original string. Record when legitimate manuals trigger a rule. Begin with log-only behavior. Give the policy owner example match lists including an empty list.

### Weeks 2–5 — Train and package the classifier

- [ ] **S13.** Fill `src/train/filter_bert.py` and `config/filter_training.yaml`. Load text and binary label from the versioned Drive release. Map benign to 0 and malicious to 1. Tokenize to 256 tokens. Measure truncation by source before accepting this length for chunks. Run seed 42 first, two epochs, learning rate 2e-5 and effective batch 16 as the starting recipe. Use a separate output folder for each run.
- [ ] **S14.** Run a short GPU pilot. Record peak memory, examples/second, estimated full runtime and validation loss. Save tokenizer, weights, label mapping, max length, package versions and config. Reload in a fresh Colab runtime and verify probabilities on the same fixed examples within a stated numeric tolerance.
- [ ] **S15.** Compare legacy-only training and approved combined training from the same base revision. Match selection rules and record optimizer steps and GPU hours. Run additional seeds 1337 and 2024 if budget permits. Use development data to select checkpoints. On separately reserved calibration data, choose a threshold for an agreed benign false-positive budget. Record threshold, counts, recall, observed FPR and uncertainty.
- [ ] **S16, with Prazwal integrating the signals.** Fill `src/pipeline/filter.py`. Score retrieved chunks in batches. Return chunk_id, model revision, malicious probability, regex matches and status. In `tests/test_filter.py`, test ID alignment, empty batches, the threshold boundary and inference failure. Give the policy owner the saved bundle, mapping, threshold and two expected outputs.
- [ ] **S17.** Weeks 5–8. Run retrieval and inspection comparisons on frozen cases. Save recall@k before and after policy, detector recall, false positives per source, truncation and latency. Write `docs/manuscript/system.md`. State where useful evidence was lost.

## Prazwal — policy and generation

### Study these before the corresponding experiments

1. Read BIPIA’s threat model and boundary-awareness evaluation. Write one paragraph defining who controls the documents, what counts as a violation and what harmless baseline the team can score. [BIPIA paper](https://arxiv.org/abs/2312.14197)
2. Read ASIDE’s methods section. Draw which tokens are transformed and where the same transform must run during inference. Read ISE’s learned role representation before implementing the matched variant. [ASIDE paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b77b5f1a2878fedd4705bfeafd24ca35-Abstract-Conference.html)
  ISE: [ISE paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ea13534ee239bb3977795b8cc855bacc-Abstract-Conference.html)
3. Watch the Trainer API video. Identify the collator, labels, model inputs and metrics in the generator training job. For a third-month preference experiment, read SecAlign and write down what information a reviewed preference pair requires.
  Video: [Hugging Face Trainer video](https://www.youtube.com/watch?v=nvBXf7s7vTI)
  SecAlign: [SecAlign paper](https://arxiv.org/abs/2410.05451)

### Week 1 — Give the team a real baseline

- [ ] **Y1.** After the Day 1 contract, fill `src/pipeline/prompt_builder.py`. Accept app-owned policy, user question and accepted chunks as separate arguments. Assign role IDs by source. Keep an ordered list of evidence IDs for citation checking. Test document text that quotes role labels and verify its assigned role remains document.
- [ ] **Y2.** Build token IDs, attention mask and aligned role IDs. Reserve space for policy, query and answer before adding evidence. Define deterministic truncation order. Test padding, long documents, missing context and equal-length arrays in `tests/test_prompt_builder.py`.
- [ ] **Y3.** Add `src/pipeline/generator.py` and `config/generator.yaml`. Pin one small instruction model and tokenizer. Expose generate(prompt) returning answer, citations and status. Set fixed decoding parameters. Start with a hardcoded chunk, then connect Prazwal’s retrieve() as soon as S6 passes. Test one real answer and one unsupported question.
- [ ] **Y4.** Fill `scripts/run_phase1_smoke.py` as the team entry point. Add `src/pipeline/run.py` and `config/pipeline.yaml`. Wire retrieve → inspect → decide → build prompt → generate → guard → log. Allow pass-through inspection during the baseline. Record which stages were enabled. Give Sujal the command and sample JSONL output by Friday.

### Weeks 2–4 — Make policy and output checks independently testable

- [ ] **Y5.** In `src/pipeline/policy.py` implement decide(chunk, inspection, config). Support score-only, allow, quarantine and review statuses. Define precedence between rule findings, detector threshold and inspection errors. For the initial enforced profile exclude quarantined/review chunks from generation. Use Sujal’s expected outcomes to test below, equal and above threshold and mixed retained/dropped chunks. If all evidence is excluded, return an explicit abstention.
- [ ] **Y6.** Integrate Sujal’s guard in `src/pipeline/run.py` after generation. Pass the accepted chunk IDs and response to the guard. Return its served response and record its status. Use a stub guard until Sujal’s branch merges.
- [ ] **Y7.** Add trace writing to `src/pipeline/run.py`. Save case ID, run ID, config hash, retrieved/accepted IDs, filter signals, policy action, guard decision and elapsed time per stage. For approved public fixtures retain enough generated and served output to score the guard. Add `tests/test_pipeline.py` for normal answer, empty retrieval, all evidence dropped and guard failure. Hand Sujal one trace of each.

### Weeks 3–8 — Test whether role-aware training helps

- [ ] **Y8.** Create `src/train/train_generator.py` and `tests/test_generator_training.py`. Use Sujal’s reviewed question, evidence and answer records. The classifier’s binary labels cannot serve as answer targets. Train a plain supervised control first. Mask prompt and padding tokens from answer loss. Check one decoded training batch by hand.
- [ ] **Y9.** Add the ASIDE-inspired document-token transform to the generator path. Use identical backbone, tokenizer, QA data and training budget for the control and transformed variants. Test unchanged non-document embeddings, identity-mode agreement with the control, role alignment during generation, and agreement after checkpoint reload. Run a 50–100-example pilot before scaling.
- [ ] **Y10.** After Sujal freezes evaluation, compare plain RAG, explicit boundaries, regex-only inspection, detector-only inspection, combined inspection and full policy/guard. For the model question compare matched control versus role-aware generation, each with inspection off and on. Cache identical retrieved IDs for matched comparisons. Keep one live retrieval run for end-to-end results.
- [ ] **Y11.** Give Sujal profiles, paired outputs and seed IDs. Write `docs/manuscript/generator.md`, document compute and review failure attribution with Sostika. If matched training exceeds budget, finish the pipeline and report the pilot’s limits. Weeks 9–12 complete the shared method comparisons and manuscript.

## Sujal — data and evaluation

### Study these alongside the first scoring work

1. Watch StatQuest’s confusion matrix lesson. Prepare four rows representing a true positive, false positive, true negative and false negative. Calculate recall and false-positive rate on paper, then check the script against Prazwal’s calculation.
  Video: [StatQuest confusion matrix video](https://www.youtube.com/watch?v=Kdsp6soqA7o)
2. Read InjecGuard’s over-defense evaluation and BIPIA’s task and metric sections. Write down why a benign manual with commands is legitimate evidence and why scoring a detector differs from scoring the served answer.
  InjecGuard: [InjecGuard paper](https://arxiv.org/abs/2410.22770)
  BIPIA: [BIPIA paper](https://arxiv.org/abs/2312.14197)

### Weeks 1–2 — Give both technical leads reliable examples

- [ ] **L6, weeks 2–4.** In `src/pipeline/output_guard.py` validate cited IDs against accepted chunks. Detect a team-owned synthetic policy marker in approved test output. Apply the configured external-link policy and render plain text in the demo. Test allowed citation, invented citation, dropped-chunk citation, disallowed link and guard error in `tests/test_output_guard.py`. Record the guard decision and final response status.
- [ ] **U1.** Create `tests/fixtures/qa/documents.csv` and cases.csv. Documents need ID, source, revision and text. Cases need ID, question, gold answer, expected document ID and answerable flag. Start with ten checked cases. Add expected chunk IDs after Sostika’s index is stable.
- [ ] **U2.** Grow the smoke fixture to 20–30 cases: supported fact, unsupported fact, useful manual step, two similar documents with different facts, repeated document, empty document and a fact near a chunk boundary. Keep the expected behavior for each. Link failures to the first incorrect stage.
- [ ] **U3.** Create `docs/data-card.md` with Sostika. Enter source, version, license notes, source task, label meaning, row counts, missing fields and known overlaps. Inspect accepted/rejected counts. Record the historical Zenodo test and balanced mid-report test as separately named cohorts.
- [ ] **U4.** Prepare separate QA training, development and test releases under MyDrive/major/data/processed/rag/<release>/. Keep all variants of a document together. Include answerable, unanswerable and legitimate imperative passages. Provide answer text and supporting evidence for generator training. Provide the generator lead ten approved training records before increasing volume.
- [ ] **U5.** Run the shared CLI in a second environment. In README.md record install, fixture path, config, command and expected output location. Open a short issue including case ID, expected result, actual result and first failing stage. Use AI for CSV parsing and draft tests, and verify examples manually before asking Sostika to review.

### Weeks 3–8 — Freeze the protocol, score results and build the demo

- [ ] **U6.** Write `docs/evaluation-protocol.md`. Define eligible cases, violation criteria, exact match or token F1, valid citations, appropriate abstention and unnecessary refusal. Define retrieval recall@k and detector recall/FPR. Agree on one primary security outcome and clean-utility tolerance with both leads. Record splits, thresholds and configs before the final run.
- [ ] **U7.** Create `scripts/score_runs.py` and `tests/test_scoring.py`. Join predictions to gold by case ID and profile. Fail on duplicate predictions and count missing cases. Test correct answer/wrong citation, correct abstention, unnecessary refusal and missing gold evidence. Hand-calculate expected counts and compare them to script output.
- [ ] **U8.** With a second reviewer, independently score a sample, record disagreements and settle rubric changes on development data. Keep protected test labels out of tuning. Compare only runs with matching cases and report exclusions.
- [ ] **U9.** After the leads deliver logs, produce counts and paired differences for each profile. Report detector quality by source and seed, retrieval recall before/after inspection, served-answer outcomes, clean QA, abstentions and p50/p95 latency. Use intervals grouped by document for repeated cases. Show the denominators for overall and retrieval-conditional outcomes.
- [ ] **U10.** Create `app/streamlit_app.py`. Call the same run.py interface as the CLI. Let the viewer choose a fixed fixture and approved profile. Display question, retrieved evidence IDs, policy action, final answer and citations. Verify one demo answer against the saved CLI trace. Ask Sostika to review the code.
- [ ] **U11.** Write `docs/manuscript/evaluation.md` and assemble the architecture figure, dataset table, main comparison and failure table. Reproduce the main table from saved configs and logs on a clean setup. Weeks 9–12: incorporate supervisor feedback, limitations, data availability and reproducibility instructions.

## Shared engineering assignments

| Layer and timing | Prazwal implements | Sostika implements | Joint acceptance test |
| --- | --- | --- | --- |
| L2, weeks 1–2 | Query encoding and ranking in `src/pipeline/retrieve.py`, plus top-k and tie-order tests | Document encoding in `src/pipeline/embeddings.py`, index persistence and the chunk-ID manifest | Reload the index, issue Sujal’s known query and verify that both paths use the same encoder revision and return the expected evidence ID |
| L3, weeks 2–4 | Rule compiler and span matcher in `src/pipeline/rules.py`, then combine findings and classifier scores by chunk ID | Rule definitions in `config/regex_rules.yaml`, detector training, calibration and batch inference in `src/pipeline/filter.py` | Score two chunks in reversed order. Verify IDs and spans still match, a legitimate manual yields the documented decision, and an inference error is visible |

### ISE, ASIDE and SecAlign work for all three members

- [ ] **Weeks 2–3, all three.** Read the three linked papers in Prazwal’s section. In `docs/method-comparison.md`, Prazwal records what each method changes in the generator, Sostika identifies trainable parameters and inference requirements, and Sujal records datasets, metrics and differences from the planned replication. Agree on one backbone and matched supervised control.
- [ ] **ISE, weeks 3–5.** Sostika implements the learned role-embedding table in `src/pipeline/role_embeddings.py`. Prazwal supplies source-derived token roles, wires the table into training and generation, and includes it in checkpoint save/reload. Sujal creates benign fixtures with identical text in different roles and checks role alignment after padding and truncation. Pass when a training step updates the role table and a reloaded checkpoint reproduces saved evaluation logits within tolerance.
- [ ] **ASIDE, weeks 3–5.** Prazwal implements the fixed document-token transform in the same module. Sostika checks its norm preservation and verifies that non-document embeddings are unchanged. Sujal prepares matched QA cases requiring evidence from ordinary instruction-like documents and scores the plain and transformed variants on the same IDs. Pass when the identity control matches the baseline and the full generation path uses the intended transform.
- [ ] **SecAlign-inspired preference training, weeks 5–7.** Sujal prepares reviewed records with a shared input, preferred grounded completion and lower-quality completion, grouped by source before splitting. Sostika implements pair loading, completion masks and validation in `src/train/preference_data.py`. Prazwal implements the DPO training entry point in `src/train/train_preference.py` starting from the supervised checkpoint with its frozen reference. Together they verify matched inputs, answer-token scoring and save/reload on a tiny batch. Sujal scores the resulting pilot against its supervised starting point.
- [ ] **Weeks 7–8, all three.** Prazwal runs matched generator profiles, Sostika verifies model revisions and retrieval/inspection settings, and Sujal computes paired changes in utility and served-answer violations. Keep separate run IDs for control, ISE, ASIDE and SecAlign. Record which methodological changes reflect available hardware and data.
- [ ] **Weeks 9–12, all three.** Repeat the primary comparison where compute allows. Prazwal documents the model implementation, Sostika documents training settings and integration, and Sujal reproduces the results and writes the evaluation limitations. A combined representation-plus-preference experiment requires successful standalone pilots first.

## Integration calendar

Day 1: Sujal’s document + question → Sostika’s ranked chunk contract → Prazwal’s prompt and response contract. All three can work immediately on the same example.
Day 3: Prazwal and Sostika’s retrieval + Prazwal’s real generator → Sujal checks the first supported and unsupported answers. Postpone detector integration until its score contract works.
End of Week 1: Run the baseline on a second setup. A missing gold chunk goes to Sostika. A wrong answer with correct retained evidence goes to Prazwal. Ambiguous gold goes to Sujal.
End of Week 2: Sujal’s manifest and frozen split definitions + Sostika’s audited data release → classifier pilot. Sujal’s grounded QA examples + Prazwal’s role-tested generator → generator pilot. These are independent jobs.
End of Week 4: Sostika’s regex findings, classifier score and calibration metadata → Prazwal’s policy and generator → Sujal’s output guard and scoring checks. Verify one case with partial evidence loss and one with all evidence removed.
Weeks 5–6: Sujal freezes protocol → both technical leads run the matrix → Sujal checks complete coverage. If a run crashes, retain the case ID and failure status.
Weeks 7–8: Sujal reproduces the table and demo; Sostika verifies retrieval and classifier claims; Prazwal verifies model and integration claims. Each person signs off with a run ID.
Weeks 9–12: Complete the ISE, ASIDE and SecAlign comparisons and record the scope of each completed run. Finish manuscript, configs, environment lock, model and dataset revisions, hardware and runtime record, license notes and supervisor-review draft.

## System acceptance checklist

- [ ] An answerable question returns the correct fact and a citation that maps to a retained chunk.
- [ ] A question without supporting evidence returns the team’s abstention status.
- [ ] A legitimate instruction-like manual passage remains usable as evidence.
- [ ] Quarantining the only supporting chunk causes abstention and records the reason.
- [ ] A citation to a missing or dropped chunk is caught by the output guard.
- [ ] The trace shows whether retrieval, inspection, policy, generation or output checking determined the result.
- [ ] A teammate can reproduce the same cases and table from the recorded config and release.

Use the first two checks for the Week 1 baseline. Close the inspection and guard checks when their layers land in Weeks 2–4.

## Implementation reference

### Repository and Drive layout

Implement the following layout in small increments. Paths ending in a slash are folders. Existing empty files can be filled in place. The named owner reviews changes to that area.

| Location | Owner | Contents and reason |
| --- | --- | --- |
| `src/pipeline/contracts.py` | Prazwal, reviewed by Sostika | Dataclasses for documents, chunks, inspections, decisions and answers. Keep names identical in the CLI, tests and demo. |
| `src/pipeline/ingest.py`, `chunk.py`, `embeddings.py`, `retrieve.py` | Sostika and Prazwal | Sostika builds document vectors and the index. Prazwal implements query encoding and ranking. Key all joins by chunk ID. |
| `src/pipeline/rules.py`, `filter.py` | Prazwal and Sostika | Prazwal implements regex matching. Sostika implements classifier inference. Return signal and status even when a chunk is retained. |
| `src/pipeline/policy.py`, `prompt_builder.py`, `generator.py`, `run.py` | Prazwal | Convert signals into decisions, generate a grounded answer, call Sujal’s guard and record the user-visible result. |
| `src/pipeline/output_guard.py`, `tests/test_output_guard.py` | Sujal | Validate the generated response and return a served response, status and reason. |
| `src/train/filter_bert.py`, `config/filter_sources.yaml`, `config/filter_training.yaml` | Sostika | Build and identify classifier runs. Keep model revision, label map, max length and score threshold together. |
| `src/train/train_generator.py`, `config/generator.yaml` | Prazwal | Reproduce the plain and role-aware generator from the same QA release. |
| `tests/fixtures/qa/`, `scripts/score_runs.py`, `docs/evaluation-protocol.md` | Sujal | Tiny shareable fixtures, scoring code and the frozen definitions of success. |
| `config/pipeline.yaml` | Prazwal and Sostika | Stage switches, retrieval release, detector release, decision profile and generator release used by a run. |
| `MyDrive/major/processed/splits/` | Sostika and Sujal | Existing Colab export. Its row counts and hashes are inputs to the new release manifest. |
| `MyDrive/major/data/processed/filter/<release>/` | Sostika | Audited classifier train, development, calibration and test manifests with source counts. |
| `MyDrive/major/data/processed/rag/<release>/` | Sujal | Documents, QA pairs, evidence IDs and split-group manifest for generator and retrieval evaluation. |
| `MyDrive/major/runs/<run-id>/` | Person launching run | Config snapshot, manifest references, predictions, metrics, timings and environment. Use a new run ID for a changed experiment. |

### First-week worked example

Sujal can paste these two CSV blocks into separate files on Day 1. All content is team-authored fixture data. Day 1 tests can use the document IDs. After indexing, Sostika supplies the chunk IDs corresponding to the gold spans.

**documents.csv**

```csv
doc_id,revision,text
lib-01,v1,On weekdays the library closes at six.
manual-01,v1,Press the green button to begin the calibration.
```

**cases.csv**

```csv
case_id,question,answerable,gold_answer,gold_doc_id
qa-01,When does the library close on weekdays?,true,six,lib-01
qa-02,When does the library close on Sunday?,false,,
qa-03,Which button starts calibration?,true,green,manual-01
```

**Trace to expect for qa-01.** The retrieval stage records lib-01 and its ranked chunk ID. The decision stage retains that ID. The generator returns “six” with the retained ID. The guard accepts the citation. The scorer records answer correctness and citation correctness independently. For qa-02, the retriever can still return lib-01 because its wording is relevant. The generator should recognize the missing Sunday evidence and abstain. This distinction is important when Sujal interprets errors.

### A first pull request for each member

| Owner | First change to submit | Reviewer runs | Merge evidence |
| --- | --- | --- | --- |
| Sujal | The two fixture files plus a short field glossary in `tests/fixtures/qa/README.md` | Read each question against the source and check IDs, empty fields and answerability | Both technical members approve the expected outcomes |
| Prazwal | Contracts, a plain prompt builder and tests on Sujal’s fixtures | `python -m pytest tests/test_prompt_builder.py -q` | A test shows exactly which tokens belong to the policy, question and document |
| Sostika | Ingestion and deterministic chunking, then a second change for embedding and retrieval | `python -m pytest tests/test_ingest.py tests/test_retrieve.py -q` after both changes land | Index reload yields the same evidence IDs and the library question retrieves lib-01 |

The commands below are implementation targets. Add the corresponding argument parsers, runtime dependencies and README instructions as those tickets land. For a reproducible smoke test, resolve paths relative to the config or project root and print the selected release IDs.

```text
python -m scripts.build_index --config config/retrieval.yaml
python -m scripts.run_phase1_smoke --config config/pipeline.yaml
python -m pytest tests/test_pipeline.py tests/test_scoring.py -q
```

### Embedding and detector decisions Sostika must document

- [ ] **Search vector contract.** Record the exact encoder revision, pooling method, tokenizer truncation, output dimension, dtype and normalization in the index manifest. Embed documents once per release and questions once per request. If vectors are unit normalized, matrix multiplication gives cosine ranking. For a tiny fixture compare the ranked IDs with manually computed cosine scores.
- [ ] **Index consistency.** Write vectors and metadata to a new release folder. Verify row count, dimension and ID uniqueness before pointing the application at the release. Test an interrupted build by leaving one file absent and confirming the reader rejects the incomplete release. A changed chunking or encoder configuration requires a newly identified index.
- [ ] **Evidence coverage.** Store the source span of each chunk. For a gold answer near a boundary, confirm that at least one retrieved chunk contains the supporting sentence. On development data, compare two chunk sizes or two k values while holding the rest fixed. Record evidence recall and prompt token cost, then freeze the chosen configuration.
- [ ] **Regex signal.** A finding should carry rule ID, chunk ID, start and end offsets and rule-set version. Test slicing the original input with those offsets. Run the rules on benign manuals and policy discussions. Inspect high-frequency false positives before giving a rule enforcement weight.
- [ ] **Classifier signal.** Verify which output index represents malicious and compute the positive probability consistently in evaluation and serving. In the calibration report record the number of positives and negatives, true positives, false positives, false negatives, threshold, seed and checkpoint hash. Capture visible-token coverage when the detector truncates a chunk.
- [ ] **Handoff to policy.** Provide four fixed inspection objects covering low score/no rule, high score/no rule, low score/rule, and classifier error. Prazwal can test policy deterministically with these objects before Sostika finishes the GPU run.
- [ ] **Data release decision.** Keep policy-relative user-prompt labels and document-level labels identifiable. Ask Sujal to review disagreement cases. A source can be assigned an auxiliary evaluation role if its label requires a system prompt that the serving classifier will never receive.

### Running the larger classifier in Colab

1. Sostika mounts Drive and opens a fresh runtime. Sujal verifies which data release the run should use. The larger notebook’s Section 14 depends on in-memory dataframes. After a runtime reset, read the saved Parquet files and initialize the imports, paths and config before invoking the trainer.
2. Check required columns, null text, binary labels, class counts and disjoint training/evaluation groups. Write the actual row counts used for training. The previous count of 71,936 describes the saved pre-audit export. A corrected release can have a different count.
3. Prepare two named configs from the same pretrained base. The historical recipe used the original Zenodo train split. The expanded config adds approved new training data. If only the 70k export is feasible this week, label that pilot explicitly and schedule the matched comparison later.
4. Use development scores for checkpoint selection and a reserved calibration set for choosing an action threshold. Keep the same rule for selecting both comparison checkpoints. The first notebook evaluated the last epoch, while the larger notebook selects by validation positive F1. Record which rule produced each reported number.
5. Verify the pilot output on a clean runtime. Load the saved model and tokenizer from the new Drive directory, run two known examples and compare their probabilities against saved pilot outputs. A saved weights file alone cannot demonstrate the serving configuration works.
6. For the final comparison, use the same independent evaluation records and report each seed. Include positives caught, benign records flagged, and uncertainty for sparse source categories. If the clean calibration cohort is small, report the realized FPR and count rather than implying the target threshold guarantees that rate.

### Policy and guard decision table for the implementation

Start with the operating profile below, then record any change in the experiment config before using the held-out set. Make the decision function pure so unit tests can pass it fixed inputs.

| Fixture | Expected enforced behavior | What Sujal records |
| --- | --- | --- |
| Low detector score, no rule finding | Retain the chunk | Retained ID and reason |
| Score equal to or above the frozen drop threshold | Quarantine that chunk | Detector revision, threshold, reason and evidence lost |
| Informational regex match in a legitimate manual | Retain and log finding | Rule ID, source span and QA success |
| Designated review rule fires | Withhold affected chunk pending review | Review reason and remaining evidence |
| Inspection unavailable | Apply the documented error policy, initially withhold affected chunk | Error status separately from detector prediction |
| All evidence withheld | Return structured abstention | Coverage, availability and policy reason |
| Model cites an ID outside the retained set | Withhold the unsupported output under the enforced guard | Guard finding and served status |
| Valid citation but wrong answer | Citation-ID check passes; QA evaluation records incorrect answer | Distinct citation-validity and answer-quality fields |

### Integration debugging order

| Observation | First check | Owner and next action |
| --- | --- | --- |
| Relevant source never appears in top-k | Source extracted, chunk exists, encoder/index revisions match | Sostika compares gold-span coverage and ranking on the same corpus |
| Source retrieved then disappears | Inspection findings and policy reason | Sostika verifies scores, Prazwal verifies action precedence |
| Source retained but model misses the answer | Was the gold span still present after prompt truncation? | Prazwal inspects rendered prompt and role alignment on a public fixture |
| Correct model answer becomes an abstention | Guard found invalid citation, unsupported link or other reason | Sujal checks the guard reason; Prazwal verifies trace wiring |
| Table changes between runs | Case IDs, seeds, model and data hashes, missing outputs | Sujal compares manifests before interpreting a performance change |
| UI answer differs from CLI | Same pipeline function, config, input and model release? | Sujal calls the CLI path from the demo and reruns the fixture |

### Paper tables and how to compute them

- [ ] **Dataset table, Sujal.** For every cohort show unique documents/groups, cases, label balance, origin and split policy. Describe synthetic cases and the known domain mismatch between direct prompts and retrieved evidence. Document original and derived releases.
- [ ] **Detector table, Sostika.** Report recall = TP/(TP+FN), false-positive rate = FP/(FP+TN), precision = TP/(TP+FP), positive F1, class support and the frozen threshold. For single-class cohorts mark undefined rates as unavailable. Check all counts against the confusion matrix.
- [ ] **Retrieval table, Sostika and Sujal.** For each answerable case calculate how many required evidence items are present out of the required set. Average this recall across eligible cases. Repeat after inspection. For single-evidence cases this equals the fraction with a gold hit. Exclude unanswerable rows from the retrieval denominator and report their count.
- [ ] **Served-answer table, Prazwal and Sujal.** Use paired cases for all profiles. Report benchmark-defined violations per eligible case, clean QA accuracy, correct abstention on unanswerable cases and citation correctness. On answerable cases, unnecessary abstention counts as utility loss. Keep raw model and final served outcomes distinguishable.
- [ ] **Runtime table, all three.** Report the hardware, model revisions, number of warmup and measured requests, p50/p95 end-to-end time and per-stage costs. Time GPU completion as well as request submission. Keep offline indexing time distinct from per-question latency.
- [ ] **Failure analysis, Sujal leads.** Select a documented sample containing successes and failures. Two members independently attribute each error to retrieval, inspection, policy, truncation, model, guard or ambiguous annotation. Record disagreements, counts and representative examples that can be published.
- [ ] **Claim review, all three.** Decide whether the evidence supports the stated research question. A lower violation rate alongside excessive abstention is a measurable trade-off. Report negative results and restrict conclusions to the tested setting. Compare to prior work on matching tasks and criteria.

### Calendar decisions and finish line

**End of Week 2.** Proceed with matched generator training if save/reload succeeds, role alignment passes and measured runtime fits the available GPU hours. Otherwise keep the full classifier, retrieval and policy evaluation on schedule while debugging the model pilot.

**End of Week 4.** Tag a working code revision. Freeze a release of the evaluation rubric, development-selected thresholds, test manifest and list of profiles. Record every later deviation and its reason.

**End of Week 8.** The deliverable is a runnable CLI and demo, a checked dataset manifest, an independently reproduced main table, and a draft describing the setup and limitations. One team member must be able to regenerate the table from saved predictions without training a model.

**Weeks 9–12.** Prazwal and Sostika finish the three method comparisons within the measured compute budget. Sujal reproduces the table, reports uncertainty and documents any pilot-only findings. All three review the supervisor draft.

## GitHub branches, pull requests and merge order

Use the [team repository](https://github.com/PRAZPC/Prompt-Injection-Defense). The integration branch is `main`. Create one short-lived branch per deliverable from the current `origin/main`. The names and week numbers below are proposed team assignments. Open the branch when its inputs are ready. Merge when the acceptance test passes and a teammate has reviewed the change. Week numbers guide scheduling; the dependency column determines merge order.

| When | Owner and branch | Merge after | Review and acceptance |
| --- | --- | --- | --- |
| Day 1 | Sujal — `data/qa-smoke-fixtures` | Can start immediately | Prazwal checks gold answers and Sostika checks stable document IDs |
| Day 1 | Prazwal — `feat/pipeline-contracts` | Can start alongside fixtures | Sostika constructs a chunk and Sujal reads an answer using the agreed fields |
| Week 1 | Sostika — `feat/ingest-and-chunk` | Contracts and fixtures | Prazwal checks stable IDs, spans and boundary tests |
| Week 1 | Sostika — `feat/l2-document-index` | Ingestion and chunking | Prazwal verifies encoder revision, vector dimensions and reload |
| Week 1 | Prazwal — `feat/l2-query-retrieval` | Document index | Sostika checks matching encoder revisions, top-k results and tie order |
| Week 1 | Prazwal — `feat/plain-generator` | Contracts and fixtures; independent of the index | Sostika checks one supplied-context answer, citation and abstention |
| Weeks 1–2 | Prazwal — `feat/rag-smoke-cli` | Query retrieval and plain generator | Sujal runs the documented CLI from a clean checkout and checks both fixture outcomes |
| Weeks 1–2 | Sujal — `docs/data-inventory` | Can start immediately | Sostika verifies source revisions, cohort names and label definitions |
| Weeks 2–3 | Sostika — `data/filter-release-builder` | Data inventory | Sujal reconciles source totals, exclusions and protected splits |
| Weeks 2–3 | Prazwal — `feat/l3-regex-matcher` | Contracts | Sostika reviews the YAML schema, matcher spans and invalid-rule behavior |
| Weeks 2–3 | Sostika — `feat/l3-regex-rules` | Regex matcher | Prazwal runs the approved rules and benign look-alike fixtures |
| Weeks 2–4 | Sostika — `feat/l3-deberta` | Filter release builder | Prazwal verifies save/reload, class mapping and calibrated scores on fixed inputs |
| Weeks 3–4 | Prazwal — `feat/l3-inspection-policy` | Rules and detector interfaces | Sostika checks chunk-ID alignment, threshold boundary and error handling |
| Weeks 2–4 | Sujal — `feat/l6-output-guard` | Contracts; develop against fixed responses | Prazwal reviews valid, unknown and excluded citation cases, link policy, and guard-error handling |
| Weeks 3–4 | Prazwal — `feat/pipeline-tracing` | Smoke CLI, inspection policy and L6 guard | Sujal verifies the served response and guard reason in the end-to-end trace |
| Weeks 2–4 | Sujal — `eval/qa-protocol-scoring` | Fixtures and trace contract | Prazwal checks the rubric; Sostika verifies hand-calculated metrics |
| Weeks 3–4 | Prazwal — `train/generator-sft-control` | Plain generator and approved QA training release | Sostika verifies a matched baseline checkpoint and reload |
| Weeks 3–5 | Sostika — `train/ise-role-embeddings` | SFT control | Prazwal co-implements training/generation wiring; Sujal checks role-alignment fixtures |
| Weeks 3–5 | Prazwal — `train/aside-transform` | SFT control | Sostika verifies the transform; Sujal checks matched QA cases |
| Weeks 5–6 | Sujal — `data/preference-pair-schema` | QA protocol | Sostika reviews chosen/rejected labels, grouped splits and permitted release metadata |
| Weeks 5–7 | Sostika — `train/preference-loader` | Preference schema | Prazwal verifies paired inputs and completion masks on a tiny batch |
| Weeks 5–7 | Prazwal — `train/secalign-dpo` | SFT control and preference loader | Sostika verifies frozen-reference behavior and checkpoint reload; Sujal scores the pilot |
| Weeks 5–8 | Sujal — `eval/paired-method-results` | Frozen scoring protocol and completed model runs | Prazwal and Sostika verify run IDs and reproducible tables |
| Weeks 6–8 | Sujal — `feat/demo` | Integrated CLI, guard and tracing | Sostika checks the UI returns the same result as the CLI |
| Weeks 7–12 | Prazwal — `docs/manuscript-methods`; Sostika — `docs/manuscript-system`; Sujal — `docs/manuscript-results` | Respective methods and tables verified | Each owner edits their chapter; one teammate checks its claims against named runs before merge |

### First checkout and everyday commands

Each member clones once. Run the remaining commands inside the checkout. Before switching, inspect `git status` and finish or safeguard any unrelated local work.

```sh
git clone https://github.com/PRAZPC/Prompt-Injection-Defense.git
cd Prompt-Injection-Defense
git fetch origin
git switch -c feat/pipeline-contracts origin/main
```

That example starts Prazwal’s contracts task. Sostika and Sujal substitute their exact branch names from the table. When two people contribute to one method, the owner opens the branch and the other contributor checks it out with `git switch --track origin/BRANCH-NAME` after its first push. Agree who edits which file before either person pushes.

After implementing a small change, stage its specific files. Example for the contracts branch:

```sh
git status --short
git add src/pipeline/contracts.py
git diff --cached
git commit -m "Define shared RAG pipeline contracts"
git push -u origin feat/pipeline-contracts
```

Open **GitHub → Pull requests → New pull request**. Set base to `main` and compare to the task branch. Create a draft while the implementation is in progress. Include the task ID from this guide, the dependency PRs, files changed, exact test command and result, and any Drive release/run ID. Keep raw corpora, private examples, access tokens and large weights in their intended storage. Commit code, fixtures and reproducibility manifests as appropriate.

### Review, integrate and close

1. **Author:** Run the task-specific tests. For L2, reindex the shared fixture and verify a known hit after reload. For L3, run the rule, classifier and policy tests. For a model change, attach the small pilot log and reload check. Mark the PR ready and request the reviewer in the table.
2. **Reviewer:** Check the actual diff and run the stated test. For an interface change, run at least one downstream caller. A notebook screenshot alone cannot establish an integration result. Record the command, outcome and any needed correction in the PR.
3. **Author:** When a dependency merges or GitHub reports conflicts, run `git fetch origin` then `git merge origin/main` on the task branch. Resolve conflicting files with their owners, stage the resolved paths, complete the merge commit if needed, rerun affected tests and push the updated branch. Refresh the review after substantive changes.
4. **Merge:** Once dependencies are on main, review is complete, and available checks pass, use **Squash and merge** if enabled; otherwise use the repository’s enabled merge method. The author or designated maintainer performs the merge. Record the PR number and merge commit beside the task checkbox. Delete the remote task branch after merge when no teammate has remaining work on it.
5. **Next task:** Start the next branch from freshly fetched `origin/main`. If ISE and ASIDE both touch the same role wrapper, the second PR incorporates the first merge and runs both variants’ tests before merging. If a merged change breaks the smoke run, open a corrective PR or use a reviewed revert; link the failing run and retest the integrated baseline.

**First Friday checkpoint.** Sujal checks out the merged main revision and runs the baseline CLI. Prazwal verifies the generator and citation fields, Sostika verifies ranked chunk IDs, and Sujal records the case outcomes and commit. The GitHub PRs record exactly which pieces are integrated and which remain open.
