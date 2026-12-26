# Suggestion for the owner of `p14_common`

**`write_atomic` can fail on Windows for a moment.** `os.replace` raised `PermissionError` (WinError 5) once on this laptop, in the test campaign of 26 December 2026, on `status.json`: the file could not be replaced for a moment, probably because a
scanner held it. The campaign stopped. Track B repeats such writes for up to six seconds (`wp13_evidence/common.py`, `patient`), only for the system errors 5 and 32. The same three lines inside `write_atomic` would protect everybody. Nothing else in the foundation had to be worked around.

**MATWI's table of settings.** `docs/research/b/FINDINGS.md`, F-3 and F-6: the published speeds of sets 2, 3 and 15 do not agree with their recordings, and set 16 changes its speed. Whoever uses these columns should know.
