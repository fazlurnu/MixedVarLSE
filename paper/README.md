# The TRC paper

Code and data behind *Deriving communication, navigation, and surveillance requirements from a loss-of-separation
target: mixed-variable level-set estimation for decentralised UAV separation assurance* (Rahman, Zakaria, Ellerbroek,
Hoekstra; submitted to Transportation Research Part C).

## Redraw the figures

```bash
pip install -e "..[paper]"      # from this folder; mvlse plus matplotlib, pandas, joblib
jupyter lab figures.ipynb       # needs pdflatex; pdftoppm (poppler) to show the figures inline
```

`figures.ipynb` draws every figure of the paper from `data/` into `figures/` in a few minutes. Nothing is
simulated. Figs. 1–3 are drawings (the EUROCONTROL figures, the concept and the workflow) and are not redrawn; Fig. 4 is a toy problem fitted in the notebook.

## Files

| file | what |
|---|---|
| `figures.ipynb` | every figure of the paper, from `data/` |
| `config.py` | every parameter of the CNS campaign and the test-cases |
| `cns_campaign.py` | the CNS campaign: 500 samples, 1e5 simulated encounters each. Needs [BlueSkyCDaRR](https://github.com/fazlurnu/CDaRR) |
| `test_cases.py` | the analytical test-cases: 4 models × 10 seeds on Goldstein (250 samples) and Himmelblau (500) |
| `refit.py` | recomputes the model-derived files in `data/` from the samples (about an hour) |
| `common.py`, `sim.py` | run bookkeeping and the simulator, for `cns_campaign.py` |

## Data

| file | made by | what |
|---|---|---|
| `cns_samples.jsonl` | `cns_campaign.py` | the campaign's 500 samples: design point, log10 P(LoS) and its standard error |
| `cns_campaign.log` | `cns_campaign.py` | the campaign's console log; the max straddle per round (Fig. 7) |
| `gp_params.json` | `refit.py` | the surrogate model's fitted hyperparameters |
| `cns_fields.npz` | `refit.py` | the worst case over classes and headings on the (reception, range) grid (Figs. 8, 9) |
| `requirement95_map.npz` | `refit.py` | max mean and max 95% upper bound on the requirement map (Fig. 10) |
| `requirement95_profiles.csv` | `refit.py` | the same along the two slices through the requirement (Fig. 11) |
| `test_cases.json` | `test_cases.py` | F1 and max straddle per round of every test-case run, and the seed-1 samples (Fig. 5) |
| `test_fields.npz` | `refit.py` | the test-case surrogate models on the planes of Figs. 6, A2–A4 |
| `map_check.csv` | direct simulation | 64 random designs at 30 m and 3 m/s, at 2°/20 kt and 180°/60 kt, 1e5 encounters each (Fig. 8) |
| `requirement95_direct.csv` | direct simulation | the map-check points above the requirement, with their one-sided 95% Jeffreys bound (Fig. 10) |
| `requirement_check.csv` | direct simulation | the corner, the slices and the cross points of the requirement (Figs. 10, 11) |

`refit.py` reproduces every file to rounding, except one snapshot of Fig. 6 (Himmelblau, hypersphere model, 100
samples), where the likelihood optimiser lands on a nearby optimum: 4 of 14,400 grid cells change side. `data/` holds
the paper's arrays.

The three direct-simulation files were run with `sim.blackbox()` of this folder at the points listed in each file.
