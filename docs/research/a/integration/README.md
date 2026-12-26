# What the shared files need from track A

Track A does not write to shared files. Each file here holds text that is ready to append, for one integration pass by the owner.

| Shared file | Text | Status |
|---|---|---|
| `docs/hcdg/DECISIONS.md` | [decisions.md](decisions.md) | grows until the hand-over |
| `docs/hcdg/EXPERIMENTS.md` | `experiments.md` | after the scored runs |
| `docs/hcdg/CLAIMS.md` | `claims.md` | after the scored runs |
| `docs/hcdg/COMPLIANCE.md` | `compliance.md` | at the hand-over |
| `.claude/skills/hcdg-lessons/SKILL.md` | [lessons.md](lessons.md) | grows until the hand-over |
| `PLAN.md` | `plan.md` | at the hand-over |

`docs/hcdg/progress/step-18.md` is written on this branch directly: the step number belongs to track A.
