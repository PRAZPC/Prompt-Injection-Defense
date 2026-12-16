# Sujal — independent developer plan

Start with a spreadsheet of QA cases. For L6, use a fixed generated response, a set of accepted IDs and a synthetic policy marker. This lets guard tests run before the generator or detector is ready.

## Implementation checklist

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
| Day 1 | Sujal — `data/qa-smoke-fixtures` | Can start immediately | Prazwal checks gold answers and Sostika checks stable document IDs |
| Weeks 1–2 | Sujal — `docs/data-inventory` | Can start immediately | Sostika verifies source revisions, cohort names and label definitions |
| Weeks 2–4 | Sujal — `feat/l6-output-guard` | Contracts; develop against fixed responses | Prazwal reviews valid, unknown and excluded citation cases, link policy, and guard-error handling |
| Weeks 2–4 | Sujal — `eval/qa-protocol-scoring` | Fixtures and trace contract | Prazwal checks the rubric; Sostika verifies hand-calculated metrics |
| Weeks 5–6 | Sujal — `data/preference-pair-schema` | QA protocol | Sostika reviews chosen/rejected labels, grouped splits and permitted release metadata |
| Weeks 5–8 | Sujal — `eval/paired-method-results` | Frozen scoring protocol and completed model runs | Prazwal and Sostika verify run IDs and reproducible tables |
| Weeks 6–8 | Sujal — `feat/demo` | Integrated CLI, guard and tracing | Sostika checks the UI returns the same result as the CLI |
| Weeks 7–12 | Prazwal — `docs/manuscript-methods`; Sostika — `docs/manuscript-system`; Sujal — `docs/manuscript-results` | Respective methods and tables verified | Each owner edits their chapter; one teammate checks its claims against named runs before merge |

### First checkout and everyday commands

Each member clones once. Run the remaining commands inside the checkout. Before switching, inspect `git status` and finish or safeguard any unrelated local work.

```sh
git clone https://github.com/PRAZPC/Prompt-Injection-Defense.git
cd Prompt-Injection-Defense
git fetch origin
git switch -c data/qa-smoke-fixtures origin/main
```

Use the branch for the current task from the table. Stage the files owned by that task and inspect the diff before committing.

```sh
git status --short
git add tests/fixtures/qa/
git diff --cached
git commit -m "Add reviewed QA smoke fixtures"
git push -u origin data/qa-smoke-fixtures
```

Open **GitHub → Pull requests → New pull request**. Set base to `main` and compare to the task branch. Create a draft while the implementation is in progress. Include the task ID from this guide, the dependency PRs, files changed, exact test command and result, and any Drive release/run ID. Keep raw corpora, private examples, access tokens and large weights in their intended storage. Commit code, fixtures and reproducibility manifests as appropriate.

### Review, integrate and close

1. **Author:** Run the task-specific tests. For L2, reindex the shared fixture and verify a known hit after reload. For L3, run the rule, classifier and policy tests. For a model change, attach the small pilot log and reload check. Mark the PR ready and request the reviewer in the table.
2. **Reviewer:** Check the actual diff and run the stated test. For an interface change, run at least one downstream caller. A notebook screenshot alone cannot establish an integration result. Record the command, outcome and any needed correction in the PR.
3. **Author:** When a dependency merges or GitHub reports conflicts, run `git fetch origin` then `git merge origin/main` on the task branch. Resolve conflicting files with their owners, stage the resolved paths, complete the merge commit if needed, rerun affected tests and push the updated branch. Refresh the review after substantive changes.
4. **Merge:** Once dependencies are on main, review is complete, and available checks pass, use **Squash and merge** if enabled; otherwise use the repository’s enabled merge method. The author or designated maintainer performs the merge. Record the PR number and merge commit beside the task checkbox. Delete the remote task branch after merge when no teammate has remaining work on it.
5. **Next task:** Start the next branch from freshly fetched `origin/main`. If ISE and ASIDE both touch the same role wrapper, the second PR incorporates the first merge and runs both variants’ tests before merging. If a merged change breaks the smoke run, open a corrective PR or use a reviewed revert; link the failing run and retest the integrated baseline.
