# M-RAGShield | From trained classifier to working RAG

Seed 42 is trained and evaluated. Start with three parallel tasks. The first Friday target is a real retrieval and generation run on a second machine. The first defended run follows once L3, L4 and L6 pass their tests.

```mermaid
flowchart TD
    A["Day 1 · Agree on case, chunk and answer fields"]
    A --> P["Prazwal · Contracts, prompt builder and generator with sample chunks"]
    A --> S["Sostika · Extract, chunk, embed and save two documents"]
    A --> U["Sujal · Gold QA cases and L6 tests using fixed answers"]
    S --> R["L2 · Sostika supplies index, Prazwal ranks results"]
    R --> B["Days 3–5 · Run baseline CLI"]
    P --> B
    U --> B
    B --> V{"Can Sujal reproduce the cited answer and abstention?"}
    V -->|No| F["Check gold evidence, retrieval, prompt and answer in order"]
    F --> B
    V -->|Yes| C["Freeze baseline traces"]
    P --> M["Prazwal · L3 regex matching and L4 decisions"]
    S --> D["Sostika · Load seed 42, verify scores and calibrate on labeled chunks"]
    U --> G["Sujal · L6 citation, marker and link checks"]
    M --> I["Weeks 2–3 · Join L3 findings by chunk ID"]
    D --> I
    I --> T["Prazwal wires policy, generator, guard and trace"]
    G --> T
    C --> T
    T --> E["Week 4 · Sujal scores paired cases and team reviews failures"]
    E --> H["Weeks 5–8 · Matched generator experiments and paper tables"]
```

## First 30 minutes

Use one text document with ID `lib-01` stating “On weekdays the library closes at six.” A weekday question requires “six” and a citation to its retained chunk. A Sunday question requires abstention even when retrieval returns the library document. Use a second, unrelated document to check ranking.

Agree on these fields before splitting up. Prazwal records them in `src/pipeline/contracts.py`. Sujal keeps gold answers in the scorer only.

| Object | Fields |
| --- | --- |
| Case | case_id, question, answerable, gold_answer, gold_doc_id |
| Ranked chunk | chunk_id, doc_id, text, rank, retrieval_score |
| Inspection | chunk_id, rule_ids, malicious_probability, status |
| Policy decision | chunk_id, action, reason |
| Generated answer | text, cited_chunk_ids, status |
| Guard result | served_text, status, reason |

## Parallel work and first pull requests

### Prazwal

- [ ] **Day 1 · `feat/pipeline-contracts`** Define the objects above. Give Sostika and Sujal one sample of each. Merge once Sostika can construct a chunk and Sujal can score an answer.
- [ ] **Days 1–3 · `feat/plain-generator`** Fill `src/pipeline/prompt_builder.py` and create `src/pipeline/generator.py`. Start with manually supplied evidence. Test role alignment, missing evidence and a real cited answer in `tests/test_prompt_builder.py` and `tests/test_generator.py`.
- [ ] **Days 2–4 · `feat/l2-query-retrieval`** Implement query encoding and stable top-k ranking in `src/pipeline/retrieve.py`. Start with fixed vectors. Merge after Sostika’s index reloads and both sides use the same encoder revision and normalization.
- [ ] **Days 4–5 · `feat/rag-smoke-cli`** Connect the real retriever and generator in `src/pipeline/run.py`. Fill `scripts/run_phase1_smoke.py` and `config/pipeline.yaml`. Send Sujal the command, setup instructions and one JSONL trace.

### Sostika

- [ ] **Days 1–2 · `feat/ingest-and-chunk`** Fill `src/pipeline/ingest.py` and add `src/pipeline/chunk.py`. Start with two local documents. Test short text, empty input and stable chunk IDs after reindexing. Merge after contracts and fixtures.
- [ ] **Days 2–3 · `feat/l2-document-index`** Add `src/pipeline/embeddings.py`, `src/pipeline/index.py` and `scripts/build_index.py`. Save vectors, chunk IDs, encoder revision and normalization settings. Verify that a reload preserves the ID-to-vector mapping. Pass the index loader to Prazwal.
- [ ] **Days 3–5 · `feat/l3-deberta`** Load `checkpoints/deberta-v3-base/seed-42/final_model/` in `src/pipeline/filter.py`. Verify the positive class, 256-token setting and scores for a fixed batch. Compare individual and batch predictions in `tests/test_filter.py`. Send Prazwal scored chunks. Keep the saved test set out of threshold selection.

### Sujal

- [ ] **Day 1 · `data/qa-smoke-fixtures`** Create `tests/fixtures/qa/documents.csv` and `cases.csv`. Deliver the first two questions immediately. Grow to ten reviewed questions including missing evidence and useful manual instructions. Merge after both leads verify IDs and expected answers.
- [ ] **Days 2–4 · `feat/l6-output-guard`** Add `src/pipeline/output_guard.py` and `tests/test_output_guard.py`. Feed fixed answers and retained IDs directly to the guard. Check accepted, invented and dropped citations, a synthetic policy marker, a disallowed link and a guard error. Return a reason for each decision. Prazwal reviews the interface.
- [ ] **Day 5 · `eval/qa-protocol-scoring`** Reproduce the baseline in a second setup. Record case ID, ranked evidence, answer, citation and expected outcome. Give the team a list of failures grouped by the first stage that went wrong.

## Weeks 2–4

- [ ] **Sujal and Sostika** prepare independent labeled calibration chunks, including benign manuals. Sostika measures false positives and recall, records the chosen threshold and model identity, and supplies initial rules in `config/regex_rules.yaml`.
- [ ] **Prazwal and Sostika** test `src/pipeline/rules.py` and `filter.py` separately, then join results by chunk ID. Reverse one batch to catch order-dependent bugs. Verify that an inspection error has an explicit status.
- [ ] **Prazwal** implements L4 in `src/pipeline/policy.py` and connects Sujal’s L6 after generation. Verify that excluded evidence never enters the prompt and that losing all evidence yields abstention.
- [ ] **Sujal** runs the same cases on baseline and defended profiles using `scripts/score_runs.py`. Report correct answers, unnecessary refusals, lost evidence, response violations and latency. Track pre-guard and served outcomes separately.
- [ ] **All three** freeze case IDs, scoring rules and configurations before the final comparisons. Record the commit and run ID beside each checked item.

## Weeks 5–8 and the third month

| Experiment | Prazwal | Sostika | Sujal |
| --- | --- | --- | --- |
| Matched supervised control | Train and reload the generator | Verify retrieval and compute settings | Supply grounded QA training pairs and held-out cases |
| ISE | Wire token roles through training and inference | Implement the learned role table | Verify role fixtures and score matched cases |
| ASIDE | Implement the document-token transform | Check norm preservation and identity control | Compare evidence use and clean QA |
| SecAlign-inspired DPO | Train from the supervised checkpoint with a frozen reference | Implement pair loading and completion masks | Review preferred/rejected pairs and measure changes |

Start ISE and ASIDE after the matched control reloads successfully. Start DPO when the control and reviewed pairs are available. Use weeks 9–12 for repeats, independent reproduction and manuscript review. See the [full implementation guide](team-implementation-guide.md) for detailed method tasks and review procedures.
