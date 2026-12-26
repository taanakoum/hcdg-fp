# Correction for `docs/hcdg/data_dictionary.md`

Replace the last section, "Not available", by:

> ## Cutting conditions
>
> The files hold no value for speed, feed, depth or tool diameter. The data paper ([Data in Brief 62, 111905](https://doi.org/10.1016/j.dib.2025.111905)) states: "Only one tool type, one
> workpiece material (C45 tempered steel), and a single set of machining parameters (spindle speed, feed rate) were used during data collection." The force confirms one speed
> for all ten tools: a line at 66.6655 Hz with 4 parts per million between tools. It cannot confirm the feed or the depth; the load on fresh tools differs by 0.43 in log2
> (`docs/research/a/results/conditions-A.json`). No value may be assumed for them: in NASA a wrong setting taken as certain costs more than an unknown one.
>
> ## Not available
>
> Values of speed, feed and depth, capture times, independent operator notes and repeated grades. See `missing_inputs` in `manifest.json`.
