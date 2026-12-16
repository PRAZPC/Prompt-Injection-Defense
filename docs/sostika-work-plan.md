# Sostika — independent developer plan

Start with two local text documents and fixed chunk IDs. Test ingestion and embeddings locally while Sujal inventories Drive and Prazwal builds the query path.

## Implementation checklist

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

## Joint implementation and model experiments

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

## Branches, dependencies and merge criteria

| When | Owner and branch | Merge after | Review and acceptance |
| --- | --- | --- | --- |
| Week 1 | Sostika — `feat/ingest-and-chunk` | Contracts and fixtures | Prazwal checks stable IDs, spans and boundary tests |
| Week 1 | Sostika — `feat/l2-document-index` | Ingestion and chunking | Prazwal verifies encoder revision, vector dimensions and reload |
| Weeks 2–3 | Sostika — `data/filter-release-builder` | Data inventory | Sujal reconciles source totals, exclusions and protected splits |
| Weeks 2–3 | Sostika — `feat/l3-regex-rules` | Regex matcher | Prazwal runs the approved rules and benign look-alike fixtures |
| Weeks 2–4 | Sostika — `feat/l3-deberta` | Filter release builder | Prazwal verifies save/reload, class mapping and calibrated scores on fixed inputs |
| Weeks 3–5 | Sostika — `train/ise-role-embeddings` | SFT control | Prazwal co-implements training/generation wiring; Sujal checks role-alignment fixtures |
| Weeks 5–7 | Sostika — `train/preference-loader` | Preference schema | Prazwal verifies paired inputs and completion masks on a tiny batch |
| Weeks 7–12 | Prazwal — `docs/manuscript-methods`; Sostika — `docs/manuscript-system`; Sujal — `docs/manuscript-results` | Respective methods and tables verified | Each owner edits their chapter; one teammate checks its claims against named runs before merge |

### First checkout and everyday commands

Each member clones once. Run the remaining commands inside the checkout. Before switching, inspect `git status` and finish or safeguard any unrelated local work.

```sh
git clone https://github.com/PRAZPC/Prompt-Injection-Defense.git
cd Prompt-Injection-Defense
git fetch origin
git switch -c feat/ingest-and-chunk origin/main
```

Use the branch for the current task from the table. Stage the files owned by that task and inspect the diff before committing.

```sh
git status --short
git add src/pipeline/ingest.py
git diff --cached
git commit -m "Implement document ingestion"
git push -u origin feat/ingest-and-chunk
```

Open **GitHub → Pull requests → New pull request**. Set base to `main` and compare to the task branch. Create a draft while the implementation is in progress. Include the task ID from this guide, the dependency PRs, files changed, exact test command and result, and any Drive release/run ID. Keep raw corpora, private examples, access tokens and large weights in their intended storage. Commit code, fixtures and reproducibility manifests as appropriate.

### Review, integrate and close

1. **Author:** Run the task-specific tests. For L2, reindex the shared fixture and verify a known hit after reload. For L3, run the rule, classifier and policy tests. For a model change, attach the small pilot log and reload check. Mark the PR ready and request the reviewer in the table.
2. **Reviewer:** Check the actual diff and run the stated test. For an interface change, run at least one downstream caller. A notebook screenshot alone cannot establish an integration result. Record the command, outcome and any needed correction in the PR.
3. **Author:** When a dependency merges or GitHub reports conflicts, run `git fetch origin` then `git merge origin/main` on the task branch. Resolve conflicting files with their owners, stage the resolved paths, complete the merge commit if needed, rerun affected tests and push the updated branch. Refresh the review after substantive changes.
4. **Merge:** Once dependencies are on main, review is complete, and available checks pass, use **Squash and merge** if enabled; otherwise use the repository’s enabled merge method. The author or designated maintainer performs the merge. Record the PR number and merge commit beside the task checkbox. Delete the remote task branch after merge when no teammate has remaining work on it.
5. **Next task:** Start the next branch from freshly fetched `origin/main`. If ISE and ASIDE both touch the same role wrapper, the second PR incorporates the first merge and runs both variants’ tests before merging. If a merged change breaks the smoke run, open a corrective PR or use a reviewed revert; link the failing run and retest the integrated baseline.
