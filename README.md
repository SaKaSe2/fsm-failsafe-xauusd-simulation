# FSM Fail-Safe XAUUSD Simulation

## Dataset

Download `XAUUSD_5m_Dataset.csv` from Zenodo (https://doi.org/10.5281/zenodo.24165577) and put it at `data/XAUUSD_5m_Dataset.csv`.

The loader sorts records chronologically and drops the 34 live rows missing `Outcome_1.50R`, leaving 18,908 uniform 1.50R signals (Feb 11 to Sep 21, 2026).

## Setup

Tested on Python 3.10.5 (Windows 11 64-bit):

```bash
pip install -r requirements.txt
```

Experiment parameters (initial capital USD 10,000, SL USD 1.50/oz, 2.5 pips spread, seed 42, 25-minute hold lock, throttling and FSM thresholds) are stored in [`config/experiment_config.json`](config/experiment_config.json) and loaded directly by the scripts.

## Running the Experiments

Run from the repository root:

```bash
python scripts/01_run_risk_mitigation_experiment.py
python scripts/02_generate_journal_visualizations.py
python scripts/03_run_s4_sensitivity_ofat.py
python scripts/04_run_statistical_stability.py
python scripts/05_run_floating_proxy_stress.py
```

- `01`: 2x2 factorial scenarios S1-S4 (Tables 4 and 5) and equity trajectories
- `02`: figures for the paper (Fig. 2 and Fig. 4-8, 300 DPI)
- `03`: OFAT parameter sensitivity on S4 (Table 6)
- `04`: 30-seed and 8-block multi-period stability with Wilcoxon tests (Table 7)
- `05`: floating equity proxy stress check (Section 4.3)

Outputs are saved to `results/` and `figures/`. Local halt latency (`time.perf_counter_ns()`) depends slightly on host hardware; all other metrics are deterministic.

## License

MIT License. See [LICENSE](LICENSE).
