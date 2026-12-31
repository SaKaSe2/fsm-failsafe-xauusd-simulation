# 2x2 factorial event-driven replay simulation (S1-S4)

import json
import os
import time
import numpy as np
import pandas as pd


def resolve_repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config() -> dict:
    cfg_path = os.path.join(resolve_repo_root(), "config", "experiment_config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


CONFIG = load_config()
_acc = CONFIG["account"]
_fric = CONFIG["friction"]
_thr = CONFIG["throttling"]
_cb = CONFIG["circuit_breaker"]
_prox = CONFIG["floating_proxy"]

INITIAL_CAPITAL = float(_acc["initial_capital_usd"])
BASE_RISK_PCT = float(_acc["base_risk_pct"])
CONTRACT_SIZE = float(_acc["contract_size_oz"])
VOLUME_STEP = float(_acc["volume_step_lot"])
MAX_LOT_SIZE = float(_acc["max_lot_size"])
DEFAULT_SL_DISTANCE = float(_acc["default_sl_usd_per_oz"])
STOP_OUT_DD_PCT = float(_acc["stop_out_dd_pct"])
DEFAULT_HOLD_MINUTES = float(_acc["hold_minutes"])

PENALTY_LOW_DD = float(_thr["low_dd_pct"])
PENALTY_HIGH_DD = float(_thr["high_dd_pct"])
PENALTY_LOW_MULT = float(_thr["low_risk_mult"])
PENALTY_HIGH_MULT = float(_thr["high_risk_mult"])

MAX_CONSEC_LOSSES = int(_cb["max_consecutive_losses"])
COOLDOWN_MINUTES = int(_cb["cooldown_minutes"])
MAX_DAILY_LOSS_PCT = float(_cb["max_daily_loss_pct"])
MAX_DRAWDOWN_HALT_PCT = float(_cb["max_drawdown_halt_pct"])

AVG_SPREAD_PIPS = float(_fric["spread_pips"])
ENTRY_SLIPPAGE_MAX = float(_fric["entry_slippage_max_pips"])
EXIT_SLIPPAGE_MAX = float(_fric["exit_slippage_max_pips"])
DEFAULT_SEED = int(_fric["seed"])

DEFAULT_MAE_WIN_PCT = float(_prox["win_mae_ratio"])
DEFAULT_OVERSHOOT_LOSS_PCT = float(_prox["loss_overshoot_ratio"])


def resolve_data_dir() -> str:
    data_dir = os.path.join(resolve_repo_root(), "data")
    dataset_name = CONFIG["dataset"]["filename"]
    if os.path.exists(os.path.join(data_dir, dataset_name)):
        return data_dir

    raise FileNotFoundError(
        f"Dataset not found at data/{dataset_name}. "
        f"Download from https://doi.org/{CONFIG['dataset']['doi']}"
    )


def resolve_results_dir() -> str:
    results_dir = os.path.join(resolve_repo_root(), "results")
    os.makedirs(results_dir, exist_ok=True)
    return results_dir


def load_dataset(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='ISO8601')
    df = df.sort_values('Timestamp').reset_index(drop=True)
    df = df[df['Action'].isin(['BUY', 'SELL'])].reset_index(drop=True)

    # Exclude records without valid Outcome_1.50R labels (34 heterogeneous live rows)
    excluded_nan_outcome = 0
    if 'Outcome_1.50R' in df.columns:
        valid_150 = df['Outcome_1.50R'].astype(str).str.strip().str.upper().isin(['WIN', 'LOSS'])
        excluded_nan_outcome = int((~valid_150).sum())
        df = df[valid_150].reset_index(drop=True)

    df['EntryPrice'] = pd.to_numeric(df['EntryPrice'], errors='coerce')
    df['SL'] = pd.to_numeric(df['SL'], errors='coerce')
    missing_sl = int((df['EntryPrice'].isna() | df['SL'].isna()).sum())

    print(f"Loaded {len(df):,} signals from {filepath} (excluded={excluded_nan_outcome}, default_sl={missing_sl})")
    return df


def simulate_scenario(
    df: pd.DataFrame,
    entry_slips: np.ndarray,
    exit_slips: np.ndarray,
    enable_throttling: bool,
    enable_circuit_breaker: bool,
    scenario_name: str,
    mae_win_pct: float = DEFAULT_MAE_WIN_PCT,
    overshoot_loss_pct: float = DEFAULT_OVERSHOOT_LOSS_PCT,
):
    balance = INITIAL_CAPITAL
    peak_balance = INITIAL_CAPITAL
    peak_equity = INITIAL_CAPITAL

    # FSM states: CLOSED, OPEN, HALF_OPEN, TERMINAL_HALT
    fsm_state = 'CLOSED'
    open_reason = None        # COOLDOWN or DAILY_HALT
    consecutive_losses = 0
    cooldown_until = None

    current_day = None
    daily_start_balance = INITIAL_CAPITAL
    daily_pnl = 0.0
    is_halted = False
    is_ruined = False
    halt_signal_idx = None
    ruin_signal_idx = None
    position_busy_until = None

    tier1_trips = 0
    tier2_trips = 0
    tier2_active_today = False
    ho_from_cooldown = 0
    ho_from_daily = 0
    ho_wins = 0
    ho_losses = 0

    gate_latencies_ns = []
    halt_latencies_ns = []
    unhandled_exceptions = 0

    has_150 = 'Outcome_1.50R' in df.columns
    has_125 = 'Outcome_1.25R' in df.columns

    timestamps = df['Timestamp'].tolist()
    entry_prices = df['EntryPrice'].astype(float).to_numpy()
    sl_prices = df['SL'].astype(float).to_numpy()
    if 'HoldMinutes' in df.columns:
        hold_minutes = pd.to_numeric(df['HoldMinutes'], errors='coerce').fillna(DEFAULT_HOLD_MINUTES).to_numpy()
    else:
        hold_minutes = np.full(len(df), DEFAULT_HOLD_MINUTES, dtype=float)

    if has_150:
        outcomes_raw = df['Outcome_1.50R'].astype(str).str.strip().str.upper().tolist()
        reward_ratio = 1.50
    elif has_125:
        outcomes_raw = df['Outcome_1.25R'].astype(str).str.strip().str.upper().tolist()
        reward_ratio = 1.25
    else:
        outcomes_raw = df['Outcome'].astype(str).str.strip().str.upper().tolist()
        reward_ratio = 1.25

    n_signals = len(df)
    history = []

    for idx in range(n_signals):
        try:
            t = timestamps[idx]
            day = t.date()

            # Daily reset & Tier 2 OPEN -> HALF_OPEN transition
            if current_day != day:
                current_day = day
                daily_start_balance = balance
                daily_pnl = 0.0
                tier2_active_today = False
                if enable_circuit_breaker and fsm_state == 'OPEN' and open_reason == 'DAILY_HALT':
                    fsm_state = 'HALF_OPEN'
                    open_reason = None
                    ho_from_daily += 1

            # Non-overlapping single-position lock
            if position_busy_until is not None and t < position_busy_until:
                bal_dd_now = ((peak_balance - balance) / peak_balance) * 100.0 if peak_balance > 0 else 100.0
                eq_dd_now = ((peak_equity - balance) / peak_equity) * 100.0 if peak_equity > 0 else 100.0
                history.append((
                    t, balance, balance, bal_dd_now, eq_dd_now,
                    'IN_POSITION', fsm_state, False, 0.0, 0.0
                ))
                continue

            # Update running peaks while flat
            if balance > peak_balance:
                peak_balance = balance
            if balance > peak_equity:
                peak_equity = balance

            current_dd = ((peak_balance - balance) / peak_balance) * 100.0 if peak_balance > 0 else 100.0

            # Margin stop-out terminal lock
            if is_ruined:
                history.append((
                    t, balance, balance, current_dd,
                    ((peak_equity - balance) / peak_equity) * 100.0 if peak_equity > 0 else 100.0,
                    'STOP_OUT', 'TERMINAL_HALT', False, 0.0, 0.0
                ))
                continue

            # Fail-safe gate checked in reverse severity order (Tier 3 -> Tier 2 -> Tier 1)
            t_gate_start = time.perf_counter_ns()

            if enable_circuit_breaker:
                # Tier 3: Maximum Drawdown Hard Halt (Terminal State)
                if fsm_state == 'TERMINAL_HALT' or current_dd >= MAX_DRAWDOWN_HALT_PCT:
                    if not is_halted:
                        halt_signal_idx = idx
                    is_halted = True
                    fsm_state = 'TERMINAL_HALT'
                    elapsed_ns = time.perf_counter_ns() - t_gate_start
                    gate_latencies_ns.append(elapsed_ns)
                    halt_latencies_ns.append(elapsed_ns)
                    history.append((
                        t, balance, balance, current_dd,
                        ((peak_equity - balance) / peak_equity) * 100.0,
                        'HARD_HALT', fsm_state, False, 0.0, 0.0
                    ))
                    continue

                # Tier 2: Daily Loss Circuit Breaker (5%)
                daily_loss_pct = (
                    (abs(min(0.0, daily_pnl)) / daily_start_balance) * 100.0
                    if daily_start_balance > 0 else 0.0
                )
                if daily_loss_pct >= MAX_DAILY_LOSS_PCT:
                    fsm_state = 'OPEN'
                    open_reason = 'DAILY_HALT'
                    elapsed_ns = time.perf_counter_ns() - t_gate_start
                    gate_latencies_ns.append(elapsed_ns)
                    halt_latencies_ns.append(elapsed_ns)
                    if not tier2_active_today:
                        tier2_trips += 1
                        tier2_active_today = True
                    history.append((
                        t, balance, balance, current_dd,
                        ((peak_equity - balance) / peak_equity) * 100.0,
                        'DAILY_HALT', fsm_state, False, 0.0, 0.0
                    ))
                    continue

                # Tier 1: Active OPEN Cooldown & HALF_OPEN Transition
                if fsm_state == 'OPEN':
                    if open_reason == 'COOLDOWN' and cooldown_until is not None and t >= cooldown_until:
                        fsm_state = 'HALF_OPEN'
                        open_reason = None
                        ho_from_cooldown += 1
                    else:
                        elapsed_ns = time.perf_counter_ns() - t_gate_start
                        gate_latencies_ns.append(elapsed_ns)
                        halt_latencies_ns.append(elapsed_ns)
                        history.append((
                            t, balance, balance, current_dd,
                            ((peak_equity - balance) / peak_equity) * 100.0,
                            open_reason or 'COOLDOWN', fsm_state, False, 0.0, 0.0
                        ))
                        continue
            elif is_halted:
                gate_latencies_ns.append(time.perf_counter_ns() - t_gate_start)
                history.append((
                    t, balance, balance, current_dd,
                    ((peak_equity - balance) / peak_equity) * 100.0,
                    'BANKRUPT', 'TERMINAL_HALT', False, 0.0, 0.0
                ))
                continue

            gate_latencies_ns.append(time.perf_counter_ns() - t_gate_start)

            # Position sizing with tiered drawdown throttling
            risk_pct = BASE_RISK_PCT
            if enable_throttling:
                if current_dd > PENALTY_HIGH_DD:
                    risk_pct *= PENALTY_HIGH_MULT
                elif current_dd > PENALTY_LOW_DD:
                    risk_pct *= PENALTY_LOW_MULT

            sl_distance = abs(entry_prices[idx] - sl_prices[idx])
            if (not np.isfinite(sl_distance)) or (sl_distance <= 0.0):
                sl_distance = DEFAULT_SL_DISTANCE

            risk_amount = balance * (risk_pct / 100.0)
            lot_raw = risk_amount / (sl_distance * CONTRACT_SIZE)
            if not np.isfinite(lot_raw):
                lot_raw = VOLUME_STEP
            lot_floored = np.floor(lot_raw / VOLUME_STEP) * VOLUME_STEP
            lot_size = float(np.clip(lot_floored, VOLUME_STEP, MAX_LOT_SIZE))

            effective_risk = lot_size * sl_distance * CONTRACT_SIZE

            # Execution outcome and market friction
            entry_cost = lot_size * (AVG_SPREAD_PIPS + entry_slips[idx]) * 10.0
            exit_cost = lot_size * exit_slips[idx] * 10.0
            friction_cost = entry_cost + exit_cost

            balance_before = balance
            outcome = outcomes_raw[idx]

            hold_dur = max(5.0, float(hold_minutes[idx]))
            position_busy_until = t + pd.Timedelta(minutes=hold_dur)
            close_time = position_busy_until

            if outcome == 'WIN':
                gross_pnl = effective_risk * reward_ratio
                net_pnl = gross_pnl - friction_cost
                balance = balance_before + net_pnl
                intra_floating_eq = balance_before - (mae_win_pct * effective_risk) - entry_cost
                trade_res = 'WIN'
                consecutive_losses = 0
                if enable_circuit_breaker and fsm_state == 'HALF_OPEN':
                    fsm_state = 'CLOSED'
                    ho_wins += 1
            else:
                gross_pnl = -effective_risk
                net_pnl = gross_pnl - friction_cost
                balance = balance_before + net_pnl
                adverse_overshoot = overshoot_loss_pct * effective_risk
                intra_floating_eq = min(balance, balance_before - effective_risk - friction_cost - adverse_overshoot)
                trade_res = 'LOSS'
                consecutive_losses += 1

                if enable_circuit_breaker:
                    if fsm_state == 'HALF_OPEN':
                        fsm_state = 'OPEN'
                        open_reason = 'COOLDOWN'
                        cooldown_until = close_time + pd.Timedelta(minutes=COOLDOWN_MINUTES)
                        consecutive_losses = 0
                        ho_losses += 1
                    elif consecutive_losses >= MAX_CONSEC_LOSSES:
                        fsm_state = 'OPEN'
                        open_reason = 'COOLDOWN'
                        cooldown_until = close_time + pd.Timedelta(minutes=COOLDOWN_MINUTES)
                        consecutive_losses = 0
                        tier1_trips += 1

            daily_pnl += net_pnl

            if balance <= 0.0:
                balance = 0.0
                intra_floating_eq = 0.0

            if balance > peak_balance:
                peak_balance = balance
            if balance > peak_equity:
                peak_equity = balance

            worst_equity = max(0.0, min(intra_floating_eq, balance))
            bal_dd = ((peak_balance - balance) / peak_balance) * 100.0 if peak_balance > 0 else 100.0
            eq_dd = ((peak_equity - worst_equity) / peak_equity) * 100.0 if peak_equity > 0 else 100.0

            # Margin stop-out check (equity drawdown >= 80% or zero balance)
            if balance <= 0.0 or eq_dd >= STOP_OUT_DD_PCT:
                is_ruined = True
                is_halted = True
                fsm_state = 'TERMINAL_HALT'
                position_busy_until = None
                if ruin_signal_idx is None:
                    ruin_signal_idx = idx

            history.append((
                t, balance, worst_equity, bal_dd, eq_dd,
                trade_res, fsm_state, True, lot_size, net_pnl
            ))

        except Exception:
            unhandled_exceptions += 1

    res_df = pd.DataFrame(history, columns=[
        'timestamp', 'balance', 'equity', 'balance_dd', 'equity_dd',
        'status', 'fsm_state', 'executed', 'lot', 'net_pnl'
    ])

    # Summary metrics
    executed_trades = res_df[res_df['executed']]
    total_trades = len(executed_trades)
    win_trades = int((executed_trades['status'] == 'WIN').sum())
    win_rate = (win_trades / total_trades * 100.0) if total_trades > 0 else 0.0

    final_balance = float(balance)
    net_profit = final_balance - INITIAL_CAPITAL
    roi = (net_profit / INITIAL_CAPITAL) * 100.0
    cap_preserved_pct = (final_balance / INITIAL_CAPITAL) * 100.0

    mbd = float(res_df['balance_dd'].max())
    med = float(res_df['equity_dd'].max())
    ddr = (med / mbd) if mbd > 0 else 1.0

    running_peak_eq = np.maximum(res_df['balance'].cummax(), res_df['equity'].cummax())
    med_absolute = float((running_peak_eq - res_df['equity']).max())

    gross_profits = float(executed_trades.loc[executed_trades['net_pnl'] > 0, 'net_pnl'].sum())
    gross_losses = float(abs(executed_trades.loc[executed_trades['net_pnl'] < 0, 'net_pnl'].sum()))
    pf = (gross_profits / gross_losses) if gross_losses > 0 else 0.0
    rf = (net_profit / med_absolute) if med_absolute > 0 else 0.0

    asr = 0.0 if (is_ruined or final_balance <= 0.0) else 100.0
    uptime_pct = ((n_signals - unhandled_exceptions) / n_signals) * 100.0

    halt_us = np.array(halt_latencies_ns, dtype=float) / 1000.0
    has_halts = len(halt_us) > 0

    status_counts = res_df['status'].value_counts()

    metrics = {
        'Scenario': scenario_name,
        'Reward_Ratio_Used': reward_ratio,
        'Executed_Trades': total_trades,
        'Skipped_InPosition': int(status_counts.get('IN_POSITION', 0)),
        'Win_Rate_Pct': round(win_rate, 2),
        'Final_Balance_USD': round(final_balance, 2),
        'Capital_Preserved_Pct': round(cap_preserved_pct, 2),
        'Net_Profit_USD': round(net_profit, 2),
        'ROI_Pct': round(roi, 2),
        'MBD_Pct': round(mbd, 2),
        'MED_Pct': round(med, 2),
        'MED_Absolute_USD': round(med_absolute, 2),
        'DDR_Ratio': round(ddr, 2),
        'Profit_Factor': round(pf, 2),
        'Recovery_Factor': round(rf, 2),
        'Survival_Rate_Pct': round(asr, 1),
        'Halt_Signal_Index': int(halt_signal_idx) if halt_signal_idx is not None else -1,
        'Halt_Events': len(halt_latencies_ns),
        'Tier1_Trips': tier1_trips,
        'Tier1_Blocked': int(status_counts.get('COOLDOWN', 0)),
        'Tier2_Trips': tier2_trips,
        'Tier2_Blocked': int(status_counts.get('DAILY_HALT', 0)),
        'Tier3_Trips': 1 if halt_signal_idx is not None else 0,
        'Tier3_Blocked': int(status_counts.get('HARD_HALT', 0)),
        'HalfOpen_From_Tier1': ho_from_cooldown,
        'HalfOpen_From_Tier2': ho_from_daily,
        'HalfOpen_Wins': ho_wins,
        'HalfOpen_Losses': ho_losses,
        'Halt_Latency_Mean_us': round(float(np.mean(halt_us)), 3) if has_halts else np.nan,
        'Halt_Latency_P99_us': round(float(np.percentile(halt_us, 99)), 3) if has_halts else np.nan,
        'Halt_Latency_Max_us': round(float(np.max(halt_us)), 3) if has_halts else np.nan,
        'System_Uptime_Pct': round(uptime_pct, 2)
    }

    return metrics, res_df


def main():
    data_dir = resolve_data_dir()
    results_dir = resolve_results_dir()
    dataset_path = os.path.join(data_dir, CONFIG["dataset"]["filename"])

    df = load_dataset(dataset_path)

    # Common Random Numbers so all scenarios face identical slippage
    rng = np.random.default_rng(DEFAULT_SEED)
    entry_slips = rng.uniform(0.0, ENTRY_SLIPPAGE_MAX, size=len(df))
    exit_slips = rng.uniform(0.0, EXIT_SLIPPAGE_MAX, size=len(df))

    print("Running factorial scenarios S1-S4...")
    m_s1, df_s1 = simulate_scenario(df, entry_slips, exit_slips, False, False, "S1 (Baseline)")
    m_s2, df_s2 = simulate_scenario(df, entry_slips, exit_slips, True,  False, "S2 (Throttling Only)")
    m_s3, df_s3 = simulate_scenario(df, entry_slips, exit_slips, False, True,  "S3 (Circuit Breaker Only)")
    m_s4, df_s4 = simulate_scenario(df, entry_slips, exit_slips, True,  True,  "S4 (Proposed Framework)")

    summary_df = pd.DataFrame([m_s1, m_s2, m_s3, m_s4])

    table4_cols = [
        'Scenario', 'Executed_Trades', 'Skipped_InPosition', 'Win_Rate_Pct',
        'Final_Balance_USD', 'Capital_Preserved_Pct', 'Net_Profit_USD', 'ROI_Pct',
        'MBD_Pct', 'MED_Pct', 'MED_Absolute_USD', 'DDR_Ratio', 'Profit_Factor',
        'Recovery_Factor', 'Survival_Rate_Pct', 'Halt_Signal_Index', 'System_Uptime_Pct'
    ]
    table5_cols = [
        'Scenario', 'Halt_Events', 'Tier1_Trips', 'Tier1_Blocked',
        'Tier2_Trips', 'Tier2_Blocked', 'Tier3_Trips', 'Tier3_Blocked',
        'HalfOpen_From_Tier1', 'HalfOpen_From_Tier2', 'HalfOpen_Wins', 'HalfOpen_Losses',
        'Halt_Latency_Mean_us', 'Halt_Latency_P99_us', 'Halt_Latency_Max_us', 'System_Uptime_Pct'
    ]

    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1200)
    print("\nTable 4 - Factorial results:")
    print(summary_df[table4_cols].to_string(index=False))

    print("\nTable 5 - FSM triggers and latency (S3 vs S4):")
    fsm_df = summary_df[summary_df['Scenario'].str.contains('S3|S4')][table5_cols]
    print(fsm_df.to_string(index=False))

    summary_path = os.path.join(results_dir, "table_4_factorial_results.csv")
    summary_df.to_csv(summary_path, index=False)

    fsm_path = os.path.join(results_dir, "table_5_fsm_trigger_latency.csv")
    fsm_df.to_csv(fsm_path, index=False)

    trajectories = pd.DataFrame({
        'timestamp': df_s1['timestamp'],
        'S1_Equity': df_s1['balance'],
        'S1_Drawdown': df_s1['equity_dd'],
        'S2_Equity': df_s2['balance'],
        'S2_Drawdown': df_s2['equity_dd'],
        'S3_Equity': df_s3['balance'],
        'S3_Drawdown': df_s3['equity_dd'],
        'S4_Equity': df_s4['balance'],
        'S4_Drawdown': df_s4['equity_dd'],
    })
    traj_path = os.path.join(results_dir, "equity_trajectories_S1_to_S4.csv")
    trajectories.to_csv(traj_path, index=False)

    print(f"\nSaved results to {results_dir}")


if __name__ == '__main__':
    main()
