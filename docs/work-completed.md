# M-RAGShield — Work completed through 16 December 2026

**Team:** Prazwal, Sostika and Sujal  
**Project:** [Prompt Injection Defense for RAG](https://github.com/PRAZPC/Prompt-Injection-Defense)

**Milestone reached — a trained, evaluated and locally runnable DeBERTa classifier.** The team completed one fine-tuning run in Google Colab and verified that the exported model runs on Prazwal’s CPU. It detected 1,138 of 1,206 malicious test examples and incorrectly flagged 122 of 2,812 benign examples. The next milestone is a working retrieval and generation baseline.

## 1. Completed work

- [x] Documented the layered RAG design, research roadmap, team responsibilities, proposed branches and integration order.
- [x] Created the repository structure for pipeline code, training, configuration, scripts and tests.
- [x] Prepared and exported labeled training, validation and test splits, source manifests and audit records.
- [x] Fine-tuned `microsoft/deberta-v3-base` for binary classification in Colab with seed 42. The saved validation record covers two epochs. The selected checkpoint was `checkpoint-8992`.
- [x] Exported weights and tokenizer files with labels `0 = BENIGN` and `1 = MALICIOUS`.
- [x] Saved test predictions, classification metrics, confusion matrices and evaluation plots.
- [x] Organized the downloaded model, training states, processed data and reports in the local repository.
- [x] Created a teammate ZIP, verified the packaged weights against the original SHA-256 hash and documented fresh-clone setup.
- [x] Loaded the local classifier offline and completed one CPU prediction with the verification script.

## 2. Dataset and quality checks

| Split | Benign | Malicious | Total |
| --- | ---: | ---: | ---: |
| Training | 51,305 | 20,631 | 71,936 |
| Validation | 7,188 | 3,770 | 10,958 |
| Test | 2,812 | 1,206 | 4,018 |
| **Total** | **61,305** | **25,607** | **86,912** |

The audit recorded zero exact overlaps for all three split pairs and zero group overlap between training and validation. It also recorded 124 near-duplicate rows removed from training and validation. The separate 942-row reference set is excluded from the totals above. CSV and Parquet are alternate copies of the same splits.

## 3. Classifier results

| Metric | Validation | Test |
| --- | ---: | ---: |
| Accuracy | 99.15% | 95.27% |
| Malicious precision | 99.20% | 90.32% |
| Malicious recall | 98.33% | 94.36% |
| Malicious F1 | 98.76% | 92.30% |
| Macro F1 | 99.06% | 94.44% |

### Test confusion matrix

| Actual class | Predicted benign | Predicted malicious |
| --- | ---: | ---: |
| Benign | 2,690 | 122 |
| Malicious | 68 | 1,138 |

The classifier missed **68 malicious examples (5.64%)** and flagged **122 benign examples (4.34%)**. Malicious F1 fell by **6.47 percentage points** from validation to test, calculated before rounding. This gap warrants checking how the detector performs on retrieved document chunks before using its scores to exclude evidence.

These results describe one seed and one classifier test set. They do not establish performance across seeds, end-to-end attack prevention, answer quality or pipeline latency. Keep the test set out of threshold selection.

## 4. Reproduction and handoff

Run the following from the repository root in the configured Windows environment.

```powershell
.\.venv\Scripts\python.exe scripts/check_seed42.py
```

The recorded CPU check returned a malicious probability of `0.000024` for “The library closes at six.” This confirms that the saved model loaded and produced a prediction. The evaluation figures above come from the Colab run.

| Artifact | Repository-relative location |
| --- | --- |
| Active detector | [final_model](../checkpoints/deberta-v3-base/seed-42/final_model/) |
| Split audit | [leakage_audit_summary.json](../data/processed/filter/colab-seed-42/audit/leakage_audit_summary.json) |
| Training summary | [training_summary.json](../checkpoints/deberta-v3-base/training_summary.json) |
| Validation and test metrics | [metrics.json](../checkpoints/deberta-v3-base/seed-42/metrics.json) |
| Detailed evaluation | [evaluation_summary.json](../checkpoints/deberta-v3-base/seed-42/evaluation/evaluation_summary.json) |
| Full technical report | [DeBERTa report](reports/MAJOR_Prompt_Injection_DeBERTa_Full_Report.md) |
| Inference package, approximately 749 MB | [team-seed42.zip](../checkpoints/team-seed42.zip) |
| Setup and verification | [Team setup](team-setup.md) · [CPU check](../scripts/check_seed42.py) |
| Planning | [Research roadmap](research-roadmap.md) · [Work flowchart](work-plan-flowchart.md) · [Implementation guide](team-implementation-guide.md) |

Git ignores `checkpoints/` and `data/`. Their links work on machines with the matching local files. The ZIP contains seven inference files, the setup guide and the verification script. Training data and intermediate training states remain separate. At this review, the documentation, notebooks and verification script were untracked locally, and the requirements update was uncommitted. Teammate installation remains unverified.

## 5. Remaining work and first handoffs

The pipeline, training and test placeholders reviewed in the repository are empty. The completed Colab run and local verification script are the working classifier assets.

| Area | Current state | Next owner and deliverable |
| --- | --- | --- |
| L1 ingestion and L2 retrieval | Planned | Sostika builds chunks and an embedding index. Prazwal implements query ranking using the same encoder. |
| L3 inspection | Classifier trained and locally verified | Sostika implements batch inference and calibration. Prazwal implements regex checks. Both join results by chunk ID. |
| L4 policy | Planned | Prazwal implements evidence selection and abstention when no usable evidence remains. |
| L5 generation | Planned | Prazwal connects the prompt builder and generator. Sostika reviews evidence handling. |
| L6 output guard | Planned | Sujal builds citation checks, fixed-response tests and evaluation fixtures. |
| Research experiments | Planned | All three establish a baseline before comparing ISE, ASIDE and SecAlign-inspired variants. |

### Next milestone checklist

- [ ] Prazwal shares the package privately and publishes the reviewed setup files through GitHub.
- [ ] Sostika or Sujal reproduces the CPU check on a second machine.
- [ ] Prazwal defines the shared chunk and answer fields. Sujal supplies two small documents and answerable and unanswerable questions.
- [ ] Sostika hands a reloadable index to Prazwal. Prazwal connects retrieval to generation.
- [ ] Sujal independently verifies a correct cited answer and an abstention for missing evidence. Save baseline traces before adding the defence layers.
