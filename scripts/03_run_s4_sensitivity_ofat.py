# One-Factor-at-a-Time (OFAT) sensitivity analysis for Scenario S4 (Table 6)

import os
import importlib.util
import numpy as np
import pandas as pd


def load_experiment_module():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    exp_path = os.path.join(script_dir, "01_run_risk_mitigation_experiment.py")
    spec = importlib.util.spec_from_file_location("risk_mitigation_exp", exp_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compute_opportunity_autocorr(df: pd.DataFrame, hold_min: float) -> tuple:
    timestamps = df["Timestamp"].tolist()
    outcomes = (df["Outcome_1.50R"].astype(str).str.strip().str.upper() == "WIN").astype(int).tolist()

    opp_outcomes = []
    busy_until = None
    delta = pd.Timedelta(minutes=float(hold_min))

    for t, y in zip(timestamps, outcomes):
        if busy_until is None or t >= busy_until:
            opp_outcomes.append(y)
            busy_until = t + delta

    lag1 = float(pd.Series(opp_outcomes).autocorr(lag=1)) if len(opp_outcomes) > 2 else np.nan
    return len(opp_outcomes), round(lag1, 4)


def run_single_ofat(
    exp,
    df_base: pd.DataFrame,
    entry_slips: np.ndarray,
    exit_slips: np.ndarray,
    param_group: str,
    value_label: str,
    low_dd: float = 5.0,
    high_dd: float = 10.0,
    halt_dd: float = 15.0,
    cooldown_min: int = 60,
    max_consec: int = 3,
    hold_min: float = 25.0,
) -> dict:
    orig = (
        exp.PENALTY_LOW_DD,
        exp.PENALTY_HIGH_DD,
        exp.MAX_DRAWDOWN_HALT_PCT,
        exp.COOLDOWN_MINUTES,
        exp.MAX_CONSEC_LOSSES,
    )

    try:
        exp.PENALTY_LOW_DD = float(low_dd)
        exp.PENALTY_HIGH_DD = float(high_dd)
        exp.MAX_DRAWDOWN_HALT_PCT = float(halt_dd)
        exp.COOLDOWN_MINUTES = int(cooldown_min)
        exp.MAX_CONSEC_LOSSES = int(max_consec)

        df_run = df_base if hold_min == 25.0 else df_base.assign(HoldMinutes=float(hold_min))
        metrics, res_df = exp.simulate_scenario(
            df_run,
            entry_slips,
            exit_slips,
            enable_throttling=True,
            enable_circuit_breaker=True,
            scenario_name=f"S4_{param_group}_{value_label}",
        )
    finally:
        (
            exp.PENALTY_LOW_DD,
            exp.PENALTY_HIGH_DD,
            exp.MAX_DRAWDOWN_HALT_PCT,
            exp.COOLDOWN_MINUTES,
            exp.MAX_CONSEC_LOSSES,
        ) = orig

    exec_df = res_df[res_df["executed"]]
    exec_outcomes = (exec_df["status"] == "WIN").astype(int)
    exec_lag1 = float(exec_outcomes.autocorr(lag=1)) if len(exec_outcomes) > 2 else np.nan
    opp_count, opp_lag1 = compute_opportunity_autocorr(df_base, hold_min)

    cap_preserved_pct = round((metrics["Final_Balance_USD"] / exp.INITIAL_CAPITAL) * 100.0, 2)
    halt_idx = metrics["Halt_Signal_Index"]
    halt_str = f"#{halt_idx}" if halt_idx >= 0 else "No Halt"

    return {
        "Parameter": param_group,
        "Value": value_label,
        "Executed_Trades": metrics["Executed_Trades"],
        "Win_Rate_Pct": metrics["Win_Rate_Pct"],
        "Final_Balance_USD": metrics["Final_Balance_USD"],
        "Capital_Preserved_Pct": cap_preserved_pct,
        "MBD_Pct": metrics["MBD_Pct"],
        "MED_Pct": metrics["MED_Pct"],
        "PF": metrics["Profit_Factor"],
        "RF": metrics["Recovery_Factor"],
        "Tier3_Halt_Signal": halt_str,
        "Halt_Signal_Index": halt_idx,
        "ASR_Pct": metrics["Survival_Rate_Pct"],
        "Entry_Opportunities": opp_count,
        "Opp_Lag1_Autocorr": opp_lag1,
        "Exec_Lag1_Autocorr": round(exec_lag1, 4) if pd.notna(exec_lag1) else np.nan,
    }


def main():
    exp = load_experiment_module()
    cfg = exp.CONFIG
    ofat_cfg = cfg["sensitivity_ofat"]

    data_dir = exp.resolve_data_dir()
    results_dir = exp.resolve_results_dir()
    dataset_path = os.path.join(data_dir, cfg["dataset"]["filename"])

    df_base = exp.load_dataset(dataset_path)

    rng = np.random.default_rng(exp.DEFAULT_SEED)
    entry_slips = rng.uniform(0.0, exp.ENTRY_SLIPPAGE_MAX, size=len(df_base))
    exit_slips = rng.uniform(0.0, exp.EXIT_SLIPPAGE_MAX, size=len(df_base))

    base_lbl = (
        f"{int(exp.PENALTY_LOW_DD)}%/{int(exp.PENALTY_HIGH_DD)}%/{int(exp.MAX_DRAWDOWN_HALT_PCT)}% | "
        f"{exp.COOLDOWN_MINUTES}m | {exp.MAX_CONSEC_LOSSES} | {int(exp.DEFAULT_HOLD_MINUTES)}m"
    )
    configs = [{"param_group": "Baseline (S4)", "value_label": base_lbl}]
    for low_dd, high_dd, halt_dd in ofat_cfg["drawdown_thresholds"]:
        configs.append({
            "param_group": "Drawdown Thresholds",
            "value_label": f"{int(low_dd)}% / {int(high_dd)}% / {int(halt_dd)}%",
            "low_dd": low_dd,
            "high_dd": high_dd,
            "halt_dd": halt_dd,
        })
    for cd in ofat_cfg["cooldown_minutes"]:
        configs.append({
            "param_group": "Cooldown Duration",
            "value_label": f"{int(cd)} min",
            "cooldown_min": int(cd),
        })
    for cl in ofat_cfg["consecutive_losses"]:
        configs.append({
            "param_group": "Consecutive Losses",
            "value_label": f"{int(cl)} losses",
            "max_consec": int(cl),
        })
    for hm in ofat_cfg["hold_minutes"]:
        configs.append({
            "param_group": "Holding Time",
            "value_label": f"{int(hm)} min",
            "hold_min": float(hm),
        })

    print("Running OFAT sensitivity on S4...")
    results = [run_single_ofat(exp, df_base, entry_slips, exit_slips, **c) for c in configs]
    res_df = pd.DataFrame(results)

    summary_cols = [
        "Parameter", "Value", "Executed_Trades", "Capital_Preserved_Pct",
        "MED_Pct", "PF", "Tier3_Halt_Signal", "ASR_Pct",
        "Entry_Opportunities", "Opp_Lag1_Autocorr",
    ]
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1200)
    print("\nTable 6 - OFAT sensitivity results:")
    print(res_df[summary_cols].to_string(index=False))

    out_path = os.path.join(results_dir, "table_6_s4_sensitivity_ofat.csv")
    res_df.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
