# Prazwal — independent developer plan

Start with a handwritten ranked chunk and a stub guard. Return a cited answer and a trace. Sostika can build retrieval and Sujal can build L6 against these interfaces in parallel.

## Implementation checklist

### Study these before the corresponding experiments

1. Read BIPIA’s threat model and boundary-awareness evaluation. Write one paragraph defining who controls the documents, what counts as a violation and what harmless baseline the team can score. [BIPIA paper](https://arxiv.org/abs/2312.14197)
2. Read ASIDE’s methods section. Draw which tokens are transformed and where the same transform must run during inference. Read ISE’s learned role representation before implementing the matched variant. [ASIDE paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b77b5f1a2878fedd4705bfeafd24ca35-Abstract-Conference.html)
  ISE: [ISE paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ea13534ee239bb3977795b8cc855bacc-Abstract-Conference.html)
3. Watch the Trainer API video. Identify the collator, labels, model inputs and metrics in the generator training job. For a third-month preference experiment, read SecAlign and write down what information a reviewed preference pair requires.
  Video: [Hugging Face Trainer video](https://www.youtube.com/watch?v=nvBXf7s7vTI)
  SecAlign: [SecAlign paper](https://arxiv.org/abs/2410.05451)

### Week 1 — Give the team a real baseline

- [ ] **L2.** Implement query encoding and top-k ranking in `src/pipeline/retrieve.py` against Sostika’s published index format.
- [ ] **L3.** Implement `src/pipeline/rules.py` and join rule matches and detector scores by chunk ID.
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
| Day 1 | Prazwal — `feat/pipeline-contracts` | Can start alongside fixtures | Sostika constructs a chunk and Sujal reads an answer using the agreed fields |
| Week 1 | Prazwal — `feat/l2-query-retrieval` | Document index | Sostika checks matching encoder revisions, top-k results and tie order |
| Week 1 | Prazwal — `feat/plain-generator` | Contracts and fixtures; independent of the index | Sostika checks one supplied-context answer, citation and abstention |
| Weeks 1–2 | Prazwal — `feat/rag-smoke-cli` | Query retrieval and plain generator | Sujal runs the documented CLI from a clean checkout and checks both fixture outcomes |
| Weeks 2–3 | Prazwal — `feat/l3-regex-matcher` | Contracts | Sostika reviews the YAML schema, matcher spans and invalid-rule behavior |
| Weeks 3–4 | Prazwal — `feat/l3-inspection-policy` | Rules and detector interfaces | Sostika checks chunk-ID alignment, threshold boundary and error handling |
| Weeks 3–4 | Prazwal — `feat/pipeline-tracing` | Smoke CLI, inspection policy and L6 guard | Sujal verifies the served response and guard reason in the end-to-end trace |
| Weeks 3–4 | Prazwal — `train/generator-sft-control` | Plain generator and approved QA training release | Sostika verifies a matched baseline checkpoint and reload |
| Weeks 3–5 | Prazwal — `train/aside-transform` | SFT control | Sostika verifies the transform; Sujal checks matched QA cases |
| Weeks 5–7 | Prazwal — `train/secalign-dpo` | SFT control and preference loader | Sostika verifies frozen-reference behavior and checkpoint reload; Sujal scores the pilot |
| Weeks 7–12 | Prazwal — `docs/manuscript-methods`; Sostika — `docs/manuscript-system`; Sujal — `docs/manuscript-results` | Respective methods and tables verified | Each owner edits their chapter; one teammate checks its claims against named runs before merge |

### First checkout and everyday commands

Each member clones once. Run the remaining commands inside the checkout. Before switching, inspect `git status` and finish or safeguard any unrelated local work.

```sh
git clone https://github.com/PRAZPC/Prompt-Injection-Defense.git
cd Prompt-Injection-Defense
git fetch origin
git switch -c feat/pipeline-contracts origin/main
```

Use the branch for the current task from the table. Stage the files owned by that task and inspect the diff before committing.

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
