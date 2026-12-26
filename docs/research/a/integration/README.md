# What the shared files need from track A

Track A does not write to shared files. Each file here holds text that is ready to append, for one integration pass by the owner.

| Shared file | Text | Status |
|---|---|---|
| `docs/hcdg/DECISIONS.md` | [decisions.md](decisions.md) | grows until the hand-over |
| `docs/hcdg/EXPERIMENTS.md` | `experiments.md` | after the scored runs |
| `docs/hcdg/CLAIMS.md` | `claims.md` | after the scored runs |
| `docs/hcdg/COMPLIANCE.md` | [compliance.md](compliance.md) | status column brought up to date at the hand-over |
| `.claude/skills/hcdg-lessons/SKILL.md` | [lessons.md](lessons.md) | grows until the hand-over |
| `docs/hcdg/data_dictionary.md` | [data_dictionary.md](data_dictionary.md) | ready |
| `PLAN.md` | [plan.md](plan.md) | ready |

`docs/hcdg/progress/step-18.md` is written on this branch directly: the step number belongs to track A.
