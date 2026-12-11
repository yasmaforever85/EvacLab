# EvacLab — X-Ray Laboratory for a Deterministic Evacuation Metamodel

**EvacLab** is an interactive single-file Python laboratory (Tkinter + OR-Tools) that executes, **step by step and in plain sight**, the two-phase deterministic metamodel for family-based hurricane evacuation planning presented in Chapter II of the doctoral thesis of Yasmany Fernández-Fernández (University of Havana).

![Main view](docs/img/main_annot.png)

## What it does

The tool reproduces the information flow of the deterministic metamodel (Figure 2.2 of the thesis):

```
Demand f0(h,i) ──Alg I──► I ──P_I^D──► x^F ──Alg II──► Ω ──Alg III──► {Ω_o} ──Alg IV (DJO) / monolithic──► P_II^D ──► post-optimal (2.20)
```

| Component | Content |
|---|---|
| **Algorithm I** | Family identifiers `id ≡ (h, i)` |
| **P_I^D** | Integer multicommodity family flow with node activation (Eqs. 2.3–2.15) |
| **Algorithms II & III** | Family-route extraction by bottleneck decomposition and partition by origin |
| **P_II^D** | Heterogeneous fleet scheduling with route consolidation (Eqs. 2.18–2.34) |
| **Algorithm IV (DJO)** | Hierarchical Decomposition by Origin: master problem (2.38–2.41) and per-origin subproblems; Lemma 2.1, Theorem 2.1, Proposition 2.1 |
| **Post-optimal** | Terminal return policy ρ_v (Eqs. 2.20a–c) |

## Features

- **Live X-ray:** highlights the active line of the thesis pseudocode and the actual Python line being executed, with an execution counter per line.
- **Multicommodity view and live ledger:** each arc shows its flow as `q×h` (q families of size h). Each origin shows the families still waiting per size, and each shelter shows `lodged/π` filling up in real time, during Algorithm II or with **Play flow x^F**.
- **Animated reticular network:** shows family flows, Algorithm II paths and bottlenecks, family routes, and fleet playback over time.
- **Automatic interpretation:** each figure has an insight card next to it, computed from the actual results (binding capacities, main corridors, load factors, cost drivers, decomposition gains, growth laws). Interpretation balloons appear as each stage finishes, and an integral summary window explains the essence of every run and experiment.
- **Model radiography:** shows each constraint family with its row count and builds the sparsity pattern of the constraint matrix A live.
- **Complexity lab:**
  - Scaling sweeps with exponential vs. polynomial fits (AIC), the effort threshold n* and the logistic time-out threshold n₅₀.
  - Integrality gap and 2-D sensitivity surfaces.
  - Numerical verification of Theorem 2.1 and Proposition 2.1.
  - A bin-packing reduction embedded in P_II^D.
- **Data:** every step is stored as JSON (`trace.json`, `experiment.json`) and every stage is rendered as PNG images.
- **Configurable networks:** set the number of origins, transit nodes and shelters. The **New lattice** button re-randomises the links while always guaranteeing a path from every origin to every shelter, and the instance header verifies it.
- **Built-in cases:** thesis Examples 2.1, 2.2 (cases A and B) and 2.4, a georeferenced Havana network, and random lattice instances.

| Algorithm II, live | Theorem 2.1 verification |
|---|---|
| ![Alg II](docs/img/ex22B_alg2.png) | ![Theorem 2.1](docs/img/lab_theorem.png) |

## Interface language (English / Spanish)

The whole platform is available in **English** and **Spanish**: labels, menus, tool-tips, pseudocode,
step messages, automatic interpretations, figures (titles, axes, legends, tick labels), saved PNG images
and the JSON trace. Choose the language in **⚙ Advanced config → Solver & visualization → Language / Idioma**
or in the **Language / Idioma** menu. The window reopens in the new language keeping the configuration and
the current instance; the choice is stored in `EvacLab_settings.json` next to the script.

## Installation

Requires Python 3.9 or later. Tkinter ships with Python.

```bash
pip install -r requirements.txt
```

## Usage

**Spyder (Anaconda), recommended:**
1. Open `Evac_Lab.py`.
2. Under *Run ▸ Configuration per file*, enable *Execute in a dedicated console*.
3. Press **F5**.

**Terminal:**
```bash
python Evac_Lab.py
```

Keyboard shortcuts:

| Key | Action |
|---|---|
| F5 | Run the pipeline |
| Space | Pause / resume |
| → | Single step |
| Esc | Stop |
| Ctrl+S | Save the JSON trace |
| Ctrl+K | Advanced configuration |

Outputs are written to `EvacLab_runs/`, next to the script.

## Documentation

A complete user and interpretation guide (in Spanish) is available at [`docs/Guia_Evac_Lab.pdf`](docs/Guia_Evac_Lab.pdf). It covers every button, the mathematical formulation, and worked examples whose values can be verified by hand.

## Repository structure

```
EvacLab/
├── Evac_Lab.py            # complete laboratory (single file)
├── requirements.txt
├── CITATION.cff
├── README.md
└── docs/
    ├── Guia_Evac_Lab.pdf  # user & interpretation guide (Spanish)
    └── img/               # screenshots
```

## Author

**Yasmany Fernández-Fernández** — PhD candidate in Mathematical Sciences, University of Havana (MATCOM); Research Lecturer, Universidad Politécnica Estatal del Carchi (UPEC), Ecuador. ORCID: [0000-0002-9530-4028](https://orcid.org/0000-0002-9530-4028)

If you use this software, please cite it as described in `CITATION.cff`.
