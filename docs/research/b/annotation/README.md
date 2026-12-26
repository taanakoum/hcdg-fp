# Annotation of onset and fault

These templates are empty. No label in this project was made with them, so onset detection and fault diagnosis on milling tools stay **blocked** until two people have filled them in.

**Who.** Two raters who know milling tools and work alone. A third person settles disagreements.

**What a rater sees.** The recordings of one tool in their order, under a random code. Not shown: the tool's name, the measured wear, the remaining life, the forecasts of any model and the
other rater's answers. The person who prepares the material keeps the list of codes.

**What counts.**

- *Onset of an abnormal state*: the first visible or audible change that a machinist would write down. Give the last pass that is certainly normal and the first that is certainly abnormal. The truth
  lies between them. Reaching a wear limit is not an onset.
- *Fault*: the damage pattern itself (chipping, fracture, built-up edge, crater, notch, adhesion, flank wear, other), its place, and what was used to decide. Several can be present at once.
- *Not decidable* is a valid answer and is never turned into *normal*.
- A tool that shows nothing up to its last recording is *censored* there, not healthy for ever.
- If a sensor behaves oddly and the tool does not, write *instrument* and not a tool fault.

**Afterwards.** Report agreement before the third person decides: overlap of the onset intervals, and kappa per fault. Only adjudicated rows become labels. `python -B -m scripts.research.b.check_annotations
<file>` checks a filled-in table.
