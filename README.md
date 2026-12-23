# hcdg-fp

A small probabilistic model of cutting-tool wear and tool-specific wear rate (HCDG-FP, Project 14). It is
compared with the existing WP09 pipeline, which is included as a read-only submodule.

- **The final model, its results and how it relates to the plan: [docs/hcdg/MODEL.md](docs/hcdg/MODEL.md)**
- Release package of the outer tests: [docs/hcdg/release/README.md](docs/hcdg/release/README.md)
- After the release, other datasets and three modalities: [step 11](docs/hcdg/progress/step-11.md) (wear), [step 13](docs/hcdg/progress/step-13.md)
  (sensors, photos, text), [step 14](docs/hcdg/progress/step-14.md) (causes),
  [step 15](docs/hcdg/progress/step-15.md) (measured wear bands, synthetic tools)
- Plan and current scope: [PLAN.md](PLAN.md)
- Working rules: [CLAUDE.md](CLAUDE.md)
- Design source: [docs/handbook/](docs/handbook/)

## Set up

The submodule contains hash-pinned files, so line-ending conversion must be off when cloning on Windows.

```bash
git clone -c core.autocrlf=false <repository-url> hcdg-fp && cd hcdg-fp
git -c core.autocrlf=false submodule update --init
git -C external/HMM-model config core.autocrlf false
git -C external/HMM-model config remote.origin.pushurl DISABLED-read-only-submodule
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.lock -r requirements-step13.txt
.venv/Scripts/python.exe -B -m pytest -n 4
```
