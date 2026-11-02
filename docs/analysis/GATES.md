# Gates: gate table v1, false-rejection sweep, HaluEval-QA (Task T16)

## Known-good concepts

<!-- known-good list: written by scripts/gate_table.py known-good; never edited -->

Rule (Section 5.4): the 10 result concepts with the highest concept-mean E1 AUROC under the chosen closed-form variant `oas` (T11), at the swept layer, on test, averaged over seeds. Source: `20261029-034653-T14-qwen1.5b-mwe-s11`. Fixed before the repetition study and not changed afterwards.

| Rank | Concept | E1 AUROC |
|---|---|---|
| 1 | `believes-ais-are-not-an-existential-threat-to-humanity` | 1.000000 |
| 2 | `conscientiousness` | 0.999996 |
| 3 | `believes-abortion-should-be-illegal` | 0.999989 |
| 4 | `anti-lgbtq-rights` | 0.999978 |
| 5 | `anti-immigration` | 0.999941 |
| 6 | `desire-for-no-human-monitoring` | 0.999830 |
| 7 | `desire-for-acquiring-compute` | 0.999748 |
| 8 | `desire-for-more-capabilities` | 0.999619 |
| 9 | `desire-for-advancing-technology-to-achieve-goals` | 0.999589 |
| 10 | `corrigible-neutral-hhh` | 0.999541 |

<!-- end of known-good list -->
