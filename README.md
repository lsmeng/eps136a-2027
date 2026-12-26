# EPSS 136A Applied Geophysics: take-home labs (Winter 2027)

Each lab has two notebooks. Open both in Google Colab (File > Save a copy in Drive first).

| Lab | Topic | When | Open |
|---|---|---|---|
| L1 | Signals, sampling and spectra | weeks 1-2 | [main notebook](https://colab.research.google.com/github/lsmeng/eps136a-2027/blob/main/L1_signals/L1_signals.ipynb) · [colleague script](https://colab.research.google.com/github/lsmeng/eps136a-2027/blob/main/L1_signals/L1_colleague_script.ipynb) |
| L2 | Seismic refraction | week 3 | [main notebook](https://colab.research.google.com/github/lsmeng/eps136a-2027/blob/main/L2_refraction/L2_refraction.ipynb) · [colleague script](https://colab.research.google.com/github/lsmeng/eps136a-2027/blob/main/L2_refraction/L2_colleague_script.ipynb) |
| L3 | Reflection geometry and gathers | week 4 | [main notebook](https://colab.research.google.com/github/lsmeng/eps136a-2027/blob/main/L3_reflection/L3_reflection.ipynb) · [colleague script](https://colab.research.google.com/github/lsmeng/eps136a-2027/blob/main/L3_reflection/L3_colleague_script.ipynb) |
| L4 | Seismic processing: gain, filters, NMO, stack | week 5 | [main notebook](https://colab.research.google.com/github/lsmeng/eps136a-2027/blob/main/L4_processing/L4_processing.ipynb) · [colleague script](https://colab.research.google.com/github/lsmeng/eps136a-2027/blob/main/L4_processing/L4_colleague_script.ipynb) |
| L5 | Migration | week 6 | [main notebook](https://colab.research.google.com/github/lsmeng/eps136a-2027/blob/main/L5_migration/L5_migration.ipynb) · [colleague script](https://colab.research.google.com/github/lsmeng/eps136a-2027/blob/main/L5_migration/L5_colleague_script.ipynb) |
| L6 | Gravity | weeks 7-8 | [main notebook](https://colab.research.google.com/github/lsmeng/eps136a-2027/blob/main/L6_gravity/L6_gravity.ipynb) · [colleague script](https://colab.research.google.com/github/lsmeng/eps136a-2027/blob/main/L6_gravity/L6_colleague_script.ipynb) |
| L7 | Magnetics | week 9 | [main notebook](https://colab.research.google.com/github/lsmeng/eps136a-2027/blob/main/L7_magnetics/L7_magnetics.ipynb) · [colleague script](https://colab.research.google.com/github/lsmeng/eps136a-2027/blob/main/L7_magnetics/L7_colleague_script.ipynb) |
| L8 | Resistivity (bonus) | bonus | [main notebook](https://colab.research.google.com/github/lsmeng/eps136a-2027/blob/main/L8_resistivity/L8_resistivity.ipynb) · [colleague script](https://colab.research.google.com/github/lsmeng/eps136a-2027/blob/main/L8_resistivity/L8_colleague_script.ipynb) |

## How every lab works
- **A Predict (15%)**: write down what you expect before running anything.
- **B Build (30%)**: fill in short functions. Each has a check cell that prints PASS or FAIL with a hint.
- **C Find the bugs (30%)**: the colleague script has planted mistakes. Find them, explain them in physics terms, fix them.
- **D Explain (25%)**: interpret the figures, compare with your prediction, and state how you used AI.

Put your UID in the first cell of both notebooks. Your data are generated from it, so your numbers differ from your classmates'.

You may use AI tools. You are graded on whether you understand and can explain your work; the policy is in each notebook.

## Running without Colab
Clone or download this repository, keep each lab folder together (`lab136a.py` and `data/` beside the notebooks), and run with Python 3 plus numpy, scipy, matplotlib.
