# Code interview guide

Jiarui HE contributed Option B failure selection and inference-time answer review. Use the tables to locate the method you want to explain.

## Option B

The trainer runs both parents on the same training batch. A selection strategy chooses which mistakes the optimizer sees. The original feedback formatter still writes the training examples given to the optimizer. Dev selects the final skill, and frozen test cases are used for evaluation.

| File and entry point | What to explain |
| --- | --- |
| [run_local.py](run_local.py), `controls`, `run`, `evaluate_frozen` | How a variant reuses Original's initialization, checks the training batches, freezes its selected skill, and compares under common call and generated-token ceilings. |
| [sampling_local.py](sampling_local.py), `DisagreementFeedback.observe` and `DiverseDisagreementFeedback.select` | `D_diverse` in the code is `B_diverse` on the poster. It first looks for a miss another parent solved with the same visible context, then looks for evidence of different error types. |
| [diagnose_failures.py](diagnose_failures.py), `ModelFailureDiagnoser` | How the training-only diagnostic labels feed the sampler and how evidence is checked. |
| [weighted.py](weighted.py), `is_regression` and `WeightedFeedback.select` | `B_weighted` runs fixed training probes to find correct-to-incorrect changes along a skill lineage. The ranking also considers evidence confidence and error coverage. |
| [route_sampling.py](route_sampling.py), `route_pools` and `RouteFeedback.select` | `B_routes` distinguishes a route with both hits and misses from a coverage gap with two or more distinct misses and no current-skill hit. |
| [boundary_sampling.py](boundary_sampling.py), `boundary_case` and `BoundaryFeedback.select` | `B_boundary` groups cited missing-word and extra-word mistakes. It looks for two cases in one direction and one contrast, and falls back to diverse selection when no valid triple exists. |
| [contrast_options.py](contrast_options.py), `RepairSelection.select` | `B_repair` chooses an evidence-backed anchor, optionally corroborates it on a distinct question, and fills the remaining slots with exploration examples. |

## Inference-time answer review

| File and entry point | What to explain |
| --- | --- |
| [consensus.py](consensus.py), `review_needed`, `decide` | Keep Original by default. A valid, different challenger answer triggers a third independent answer. Switch only when the challenger and reviewer answers match after normalization. |
| [consensus.py](consensus.py), `freeze` | Pick the reviewer from distinct evolved Original candidates across the recorded rounds, including candidates eliminated later. Rank each by how many development-set answers the full gate repairs minus how many it breaks. |
| [consensus.py](consensus.py), `replay` | Reuse the two recorded test outputs. Reuse a compatible third output if present, or make a new call for that disagreement. Deployment cost counts the two initial answers plus the rate of review calls. |

For a short code walkthrough, open `DiverseDisagreementFeedback.select`, then `review_needed` and `decide`, then `freeze`. On HotpotQA, diverse selection repaired 22 answers and regressed on 28 relative to Original. With review, the final comparison was 15 repairs and 9 regressions. The review was a retrospective test replay. See [report.md](../report.md) for the comparison and cost.

Run the offline tests from the repository root:

```bash
PYTHONPATH=Explore_direction2:Baseline:Explore:api:Baseline/vendor/GraphSkillEvo \
  python -m unittest discover -s Explore_direction2 -p 'test_*.py'
```

Use fresh output directories for new runs. Archived manifests contain hashes of the source used for those runs, including the version before the interview readability edits.
