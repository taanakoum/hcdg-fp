# Does the wear law carry over between data sets (E8)?

Written by `scripts/research/a/transfer_table.py`. Wear readings only, no sensors. Score: energy score of the wear changes 200, 400 and 800 s ahead,
lower is better. Gain: score of `local` minus score of the method on the same tools and reference sets, with a 95% interval over tools; positive means that borrowing helps.

- `local`: reference tools only
- `pooled`: reference tools and the other cohorts in one fit
- `source`: other cohorts only
- `partial`: other cohorts, population moved towards the reference tools
- `aligned`: other cohorts, population moved onto the reference tools
- `-neural`: the same with a learned drift

## matwi

| Reference tools | Method | Score | 90% coverage at 400 s | Gain | 95% interval | Tools better |
|---:|---|---:|---:|---:|---|---:|
| 1 | `local` | 0.764 | 0.88 | - | - | - |
| 1 | `pooled` | 0.826 | 0.91 | -0.063 | -0.188 to +0.045 | 6/14 |
| 1 | `source` | 0.826 | 0.93 | -0.062 | -0.164 to +0.035 | 4/14 |
| 1 | `partial` | 0.807 | 0.88 | -0.043 | -0.160 to +0.064 | 8/14 |
| 1 | `aligned` | 0.800 | 0.76 | -0.037 | -0.150 to +0.067 | 7/14 |
| 1 | `source-neural` | 0.953 | 0.87 | -0.189 | -0.301 to -0.093 | 0/14 |
| 1 | `partial-neural` | 0.902 | 0.84 | -0.138 | -0.251 to -0.041 | 5/14 |
| 1 | `aligned-neural` | 0.866 | 0.74 | -0.103 | -0.212 to -0.002 | 7/14 |
| 2 | `local` | 0.732 | 0.92 | - | - | - |
| 2 | `pooled` | 0.809 | 0.89 | -0.077 | -0.193 to +0.024 | 6/14 |
| 2 | `source` | 0.823 | 0.92 | -0.091 | -0.195 to +0.003 | 3/14 |
| 2 | `partial` | 0.798 | 0.85 | -0.066 | -0.194 to +0.037 | 6/14 |
| 2 | `aligned` | 0.790 | 0.77 | -0.058 | -0.170 to +0.035 | 7/14 |
| 2 | `source-neural` | 0.953 | 0.89 | -0.222 | -0.336 to -0.126 | 0/14 |
| 2 | `partial-neural` | 0.881 | 0.82 | -0.149 | -0.253 to -0.057 | 5/14 |
| 2 | `aligned-neural` | 0.864 | 0.75 | -0.133 | -0.252 to -0.025 | 6/14 |
| 4 | `local` | 0.712 | 0.96 | - | - | - |
| 4 | `pooled` | 0.801 | 0.88 | -0.089 | -0.222 to +0.019 | 4/14 |
| 4 | `source` | 0.817 | 0.93 | -0.105 | -0.224 to +0.000 | 2/14 |
| 4 | `partial` | 0.799 | 0.84 | -0.087 | -0.227 to +0.032 | 5/14 |
| 4 | `aligned` | 0.773 | 0.78 | -0.061 | -0.204 to +0.048 | 8/14 |
| 4 | `source-neural` | 0.949 | 0.90 | -0.237 | -0.324 to -0.161 | 0/14 |
| 4 | `partial-neural` | 0.879 | 0.81 | -0.167 | -0.290 to -0.057 | 3/14 |
| 4 | `aligned-neural` | 0.843 | 0.77 | -0.131 | -0.241 to -0.031 | 7/14 |
| 8 | `local` | 0.722 | 0.93 | - | - | - |
| 8 | `pooled` | 0.796 | 0.88 | -0.075 | -0.196 to +0.038 | 3/14 |
| 8 | `source` | 0.820 | 0.91 | -0.098 | -0.217 to +0.022 | 3/14 |
| 8 | `partial` | 0.775 | 0.76 | -0.054 | -0.161 to +0.055 | 6/14 |
| 8 | `aligned` | 0.769 | 0.75 | -0.048 | -0.149 to +0.052 | 6/14 |
| 8 | `source-neural` | 0.974 | 0.87 | -0.252 | -0.379 to -0.149 | 0/14 |
| 8 | `partial-neural` | 0.861 | 0.77 | -0.139 | -0.256 to -0.034 | 6/14 |
| 8 | `aligned-neural` | 0.825 | 0.73 | -0.103 | -0.201 to -0.016 | 7/14 |

## nasa

| Reference tools | Method | Score | 90% coverage at 400 s | Gain | 95% interval | Tools better |
|---:|---|---:|---:|---:|---|---:|
| 1 | `local` | 1.333 | 0.88 | - | - | - |
| 1 | `pooled` | 1.666 | 0.94 | -0.333 | -0.700 to +0.025 | 5/12 |
| 1 | `source` | 1.718 | 0.94 | -0.384 | -0.785 to +0.000 | 5/12 |
| 1 | `partial` | 1.521 | 0.95 | -0.187 | -0.448 to +0.075 | 5/12 |
| 1 | `aligned` | 1.332 | 0.97 | +0.002 | -0.085 to +0.087 | 6/12 |
| 1 | `source-neural` | 1.763 | 0.94 | -0.429 | -0.862 to -0.015 | 5/12 |
| 1 | `partial-neural` | 1.538 | 0.95 | -0.205 | -0.478 to +0.064 | 5/12 |
| 1 | `aligned-neural` | 1.367 | 0.97 | -0.034 | -0.120 to +0.056 | 5/12 |
| 2 | `local` | 1.285 | 0.88 | - | - | - |
| 2 | `pooled` | 1.653 | 0.95 | -0.368 | -0.725 to -0.011 | 4/12 |
| 2 | `source` | 1.729 | 0.94 | -0.444 | -0.856 to -0.039 | 4/12 |
| 2 | `partial` | 1.506 | 0.95 | -0.222 | -0.462 to +0.021 | 5/12 |
| 2 | `aligned` | 1.367 | 0.97 | -0.083 | -0.174 to +0.014 | 4/12 |
| 2 | `source-neural` | 1.775 | 0.94 | -0.490 | -0.934 to -0.059 | 4/12 |
| 2 | `partial-neural` | 1.505 | 0.95 | -0.220 | -0.454 to +0.016 | 5/12 |
| 2 | `aligned-neural` | 1.397 | 0.98 | -0.112 | -0.208 to -0.013 | 4/12 |
| 4 | `local` | 1.218 | 0.86 | - | - | - |
| 4 | `pooled` | 1.605 | 0.94 | -0.386 | -0.757 to -0.043 | 4/12 |
| 4 | `source` | 1.719 | 0.94 | -0.501 | -0.960 to -0.085 | 4/12 |
| 4 | `partial` | 1.476 | 0.95 | -0.258 | -0.531 to -0.010 | 3/12 |
| 4 | `aligned` | 1.369 | 0.96 | -0.151 | -0.327 to +0.014 | 4/12 |
| 4 | `source-neural` | 1.771 | 0.93 | -0.553 | -1.037 to -0.114 | 4/12 |
| 4 | `partial-neural` | 1.489 | 0.95 | -0.270 | -0.553 to -0.016 | 3/12 |
| 4 | `aligned-neural` | 1.415 | 0.96 | -0.197 | -0.391 to -0.025 | 3/12 |
| 8 | `local` | 1.019 | 0.93 | - | - | - |
| 8 | `pooled` | 1.531 | 0.96 | -0.511 | -0.983 to -0.095 | 4/12 |
| 8 | `source` | 1.692 | 0.93 | -0.673 | -1.267 to -0.147 | 4/12 |
| 8 | `partial` | 1.414 | 0.97 | -0.395 | -0.785 to -0.065 | 4/12 |
| 8 | `aligned` | 1.363 | 0.97 | -0.344 | -0.671 to -0.070 | 4/12 |
| 8 | `source-neural` | 1.740 | 0.93 | -0.721 | -1.342 to -0.172 | 4/12 |
| 8 | `partial-neural` | 1.410 | 0.96 | -0.391 | -0.781 to -0.062 | 4/12 |
| 8 | `aligned-neural` | 1.368 | 0.97 | -0.349 | -0.689 to -0.066 | 4/12 |

## nonastreda

| Reference tools | Method | Score | 90% coverage at 400 s | Gain | 95% interval | Tools better |
|---:|---|---:|---:|---:|---|---:|
| 1 | `local` | 0.702 | 0.88 | - | - | - |
| 1 | `pooled` | 0.696 | 0.92 | +0.006 | -0.031 to +0.064 | 2/10 |
| 1 | `source` | 0.686 | 0.91 | +0.016 | -0.032 to +0.099 | 2/10 |
| 1 | `partial` | 0.691 | 0.91 | +0.012 | -0.025 to +0.076 | 2/10 |
| 1 | `aligned` | 0.682 | 0.92 | +0.020 | -0.015 to +0.078 | 2/10 |
| 1 | `source-neural` | 0.698 | 0.91 | +0.005 | -0.032 to +0.061 | 3/10 |
| 1 | `partial-neural` | 0.679 | 0.92 | +0.024 | -0.025 to +0.105 | 2/10 |
| 1 | `aligned-neural` | 0.677 | 0.93 | +0.025 | -0.012 to +0.085 | 3/10 |
| 2 | `local` | 0.702 | 0.90 | - | - | - |
| 2 | `pooled` | 0.689 | 0.91 | +0.013 | -0.042 to +0.098 | 3/10 |
| 2 | `source` | 0.695 | 0.91 | +0.007 | -0.047 to +0.088 | 3/10 |
| 2 | `partial` | 0.686 | 0.92 | +0.016 | -0.028 to +0.087 | 3/10 |
| 2 | `aligned` | 0.679 | 0.94 | +0.023 | -0.019 to +0.097 | 2/10 |
| 2 | `source-neural` | 0.703 | 0.91 | -0.001 | -0.046 to +0.068 | 3/10 |
| 2 | `partial-neural` | 0.689 | 0.92 | +0.013 | -0.027 to +0.076 | 3/10 |
| 2 | `aligned-neural` | 0.684 | 0.93 | +0.018 | -0.019 to +0.079 | 2/10 |
| 4 | `local` | 0.726 | 0.91 | - | - | - |
| 4 | `pooled` | 0.697 | 0.91 | +0.030 | -0.037 to +0.141 | 4/10 |
| 4 | `source` | 0.696 | 0.90 | +0.031 | -0.043 to +0.146 | 4/10 |
| 4 | `partial` | 0.689 | 0.93 | +0.037 | -0.017 to +0.133 | 4/10 |
| 4 | `aligned` | 0.695 | 0.94 | +0.032 | -0.019 to +0.123 | 3/10 |
| 4 | `source-neural` | 0.688 | 0.91 | +0.039 | -0.042 to +0.174 | 3/10 |
| 4 | `partial-neural` | 0.682 | 0.93 | +0.045 | -0.015 to +0.150 | 4/10 |
| 4 | `aligned-neural` | 0.692 | 0.94 | +0.035 | -0.019 to +0.133 | 3/10 |
