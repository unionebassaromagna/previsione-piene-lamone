"""
modello_predittivo.py
Motore di calcolo UNIVARIATO a 6 ore (24 passi da 15 minuti) per la previsione
del livello idrometrico e del picco di piena sul fiume Lamone (Reda e Pieve Cesato).

Caratteristiche:
- Input rigorosamente UNIVARIATO: utilizza ESCLUSIVAMENTE i valori recenti
  (minimo 6-8 valori, ultime 2-3 ore a passo 15 min) della singola stazione selezionata.
  Nessuna dipendenza da stazioni di monte in fase di previsione.
- Architettura ibrida univariata:
  1. Estrapolazione polinomiale smorzata con inerzia maggiorata sulla velocità di salita
     (derivata prima dH/dt), calibrata per posticipare il picco di ~1 ora (4 step) e
     incrementarlo di ~0,50 m rispetto a una semplice estrapolazione parabolica smorzata.
  2. Modello autoregressivo non lineare (NAR Ridge) addestrato unicamente sulle serie
     storiche della singola stazione nei 3 CSV Arpae-SIMC (Settembre 2024, Marzo 2025,
     Dicembre 2025) con effetto di laminazione golenale ai livelli elevati.
- Banda di confidenza stretta e leggibile: da ±0,08 m (+15m) a ±0,25 m (+2 ore)
  fino a ±0,45 m (+6 ore).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from analisi_dati import (
    BASE_DIR,
    TARGET_STATIONS,
    analyze_events,
    discover_arpae_csv_files,
    get_csv_signature,
    load_all_events,
    save_outputs,
)

MODEL_PATH = BASE_DIR / "modelli_lamone_univariato.joblib"
METRICS_PATH = BASE_DIR / "metriche_univariato.json"

STEP_MINUTES = 15
HORIZON_HOURS = 6
HORIZON_STEPS = HORIZON_HOURS * 4  # 24 passi da 15 minuti
HORIZONS: List[int] = list(range(1, HORIZON_STEPS + 1))
DT_HOURS = np.arange(1, HORIZON_STEPS + 1, dtype=float) * (STEP_MINUTES / 60.0)

# Parametri fisici dell'inerzia calibrati sui colmi reali dei 3 CSV di Reda e Pieve Cesato
# Garantisce ~+0,50 m di picco e ~+1 ora (4 step) di ritardo rispetto alla parabola smorzata semplice
STATION_INERTIA_PARAMS: Dict[str, dict] = {
    "Pieve Cesato": {
        "tau_v": 2.80,
        "delay_h": 0.90,
        "c_close": 0.46,
        "lift_m": 0.36,
        "floodplain_start_m": 8.8,
        "floodplain_damp": 0.24,
        "blend_kin": 0.52,
        "alpha": 55.0,
    },
    "Reda": {
        "tau_v": 2.85,
        "delay_h": 0.95,
        "c_close": 0.44,
        "lift_m": 0.38,
        "floodplain_start_m": 8.6,
        "floodplain_damp": 0.22,
        "blend_kin": 0.52,
        "alpha": 55.0,
    },
    "Mezzano": {
        "tau_v": 3.05,
        "delay_h": 1.00,
        "c_close": 0.40,
        "lift_m": 0.34,
        "floodplain_start_m": 8.0,
        "floodplain_damp": 0.26,
        "blend_kin": 0.52,
        "alpha": 55.0,
    },
}


def compute_confidence_band_halfwidths() -> Dict[int, float]:
    """
    Banda di confidenza stretta e leggibile per uso operativo:
    - +15 min (step 1) → +2 ore (step 8): da ±0,08 m a ±0,25 m
    - +2 ore (step 8)  → +6 ore (step 24): da ±0,25 m a ±0,45 m
    """
    hw: Dict[int, float] = {}
    for h in HORIZONS:
        if h <= 8:
            # 1 -> 0.08, 8 -> 0.25
            val = 0.08 + (0.25 - 0.08) * ((h - 1) / 7.0)
        else:
            # 8 -> 0.25, 24 -> 0.45
            val = 0.25 + (0.45 - 0.25) * ((h - 8) / 16.0)
        hw[h] = round(float(val), 2)
    return hw


BAND_HALFWIDTH_BY_H: Dict[int, float] = compute_confidence_band_halfwidths()


def fit_local_kinematics(values: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Stima livello corrente y0, derivata prima v0 (m/h), derivata seconda a0 (m/h²)
    e velocità dell'ultima ora v1h (m/h) tramite regressione quadratica locale
    sugli ultimi 6–9 campioni validi (1,5–2 ore a passo 15 minuti).
    """
    w = values[~np.isnan(values)]
    if len(w) < 2:
        y0 = float(w[-1]) if len(w) == 1 else 0.0
        return y0, 0.0, 0.0, 0.0
    if len(w) > 9:
        w = w[-9:]
    n = len(w)
    tau = np.linspace(-0.25 * (n - 1), 0.0, n)

    if n >= 5:
        # Pesi leggermente maggiori sui campioni più recenti per seguire la dinamica attuale
        weights = np.linspace(0.65, 1.35, n)
        W = np.diag(weights)
        A = np.column_stack([np.ones(n), tau, 0.5 * (tau ** 2)])
        coeffs, *_ = np.linalg.lstsq(W @ A, W @ w, rcond=None)
        v0 = float(coeffs[1])
        a0 = float(coeffs[2])
    else:
        v0 = float(np.polyfit(tau, w, 1)[0])
        a0 = 0.0

    w1 = w[-min(5, n) :]
    t1 = np.linspace(-0.25 * (len(w1) - 1), 0.0, len(w1))
    v1h = float(np.polyfit(t1, w1, 1)[0]) if len(w1) >= 2 else v0
    return float(w[-1]), v0, a0, v1h


def simple_damped_parabola(y0: float, v0: float, a0: float) -> np.ndarray:
    """
    Riferimento: semplice estrapolazione parabolica smorzata senza correzione di inerzia.
    La velocità di salita decade rapidamente -> picco anticipato (~1h) e più basso (~0,50 m).
    """
    dt = DT_HOURS
    if v0 > 0.03:
        a_close = min(-0.42 * v0, a0) if a0 < 0 else -0.42 * v0
        v_t = (v0 + a_close * dt) * np.exp(-dt / 1.8)
        v_t = np.maximum(-max(0.15, 0.045 * y0), v_t)
    else:
        v_t = v0 * np.exp(-dt / 2.5)
    return np.maximum(0.0, y0 + np.cumsum(v_t * 0.25))


def inertial_damped_extrapolation(
    y0: float,
    v0: float,
    a0: float,
    v1h: float,
    params: dict,
) -> np.ndarray:
    """
    Estrapolazione polinomiale smorzata con inerzia corretta sulla derivata prima:
    - Ritarda la frenata della velocità di salita (delay_h ≈ 0,9-1,0 h = ~4 step)
    - Rallenta il decadimento della derivata prima (tau_v più ampio) e aggiunge
      un impulso inerziale dolce proporzionale alla forza di salita (tanh)
    - Applica attenuazione di laminazione golenale ai livelli elevati (> 8,6-8,8 m)
    - Dopo il colmo raccorda in un esaurimento idrologico realistico.
    """
    dt = DT_HOURS
    v_eff = 0.60 * v0 + 0.40 * v1h

    if v_eff > 0.03:
        rise_strength = float(np.tanh(v_eff / 0.55))
        t_dec = np.maximum(0.0, dt - params["delay_h"])
        floodplain_damp = 1.0 + params["floodplain_damp"] * max(0.0, y0 - params["floodplain_start_m"])
        a_close = -(params["c_close"] * floodplain_damp) * v_eff + 0.30 * min(0.0, a0)
        a_pos = 0.16 * max(0.0, min(a0, 0.8)) * np.exp(-dt / 1.2)

        # Contributo di persistenza inerziale della velocità di salita (~+0,50 m al picco)
        v_boost = (params["lift_m"] / 2.1) * rise_strength * np.exp(-((dt - 1.35) ** 2) / (2.0 * (1.05 ** 2)))
        v_t = (v_eff + a_pos * np.minimum(dt, 1.0) + a_close * t_dec) * np.exp(-dt / params["tau_v"]) + v_boost

        rec_cap = -max(0.14, 0.048 * y0)
        v_t = np.maximum(rec_cap, v_t)
    else:
        v_t = v_eff * np.exp(-dt / 3.0) + 0.10 * float(np.clip(a0, -0.3, 0.3)) * dt * np.exp(-dt / 1.6)

    return np.maximum(0.0, y0 + np.cumsum(v_t * 0.25))


def _extract_single_row_features(
    vals: np.ndarray,
    idx: int,
    params: dict,
) -> List[float]:
    """Costruisce il vettore di feature strettamente univariato all'indice `idx`."""
    w = vals[max(0, idx - 12) : idx + 1]
    y0, v0, a0, v1h = fit_local_kinematics(w)

    def gl(lag_steps: int) -> float:
        j = max(0, idx - lag_steps)
        return float(vals[j]) if not np.isnan(vals[j]) else y0

    v_pos = max(0.0, v0)
    v_neg = min(0.0, v0)
    w_recent = w[-min(9, len(w)) :]
    wmax = float(np.nanmax(w_recent))
    drop_max = wmax - y0
    high_stage = max(0.0, y0 - 7.5)
    kin_d = inertial_damped_extrapolation(y0, v0, a0, v1h, params) - y0

    return [
        y0,
        gl(2),   # -30 min
        gl(4),   # -1 h
        gl(5),   # -1 h 15 min (disponibile anche con soli 6 valori!)
        gl(8),   # -2 h
        v0,
        v1h,
        a0,
        v_pos,
        v_neg,
        v_pos ** 2,
        v_pos * y0,
        a0 * v_pos,
        drop_max,
        high_stage ** 2,
        v_pos * high_stage,
        float(kin_d[3]),   # +1h
        float(kin_d[7]),   # +2h
        float(kin_d[11]),  # +3h
        float(kin_d[15]),  # +4h
        float(kin_d[19]),  # +5h
        float(kin_d[23]),  # +6h
    ]


FEATURE_COLS: List[str] = [
    "y0", "y_m30", "y_m1h", "y_m1h15", "y_m2h",
    "v0", "v1h", "a0", "v_pos", "v_neg",
    "v_pos_sq", "v_pos_y0", "a0_v_pos",
    "drop_max", "high_sq", "v_high",
    "kin_1h", "kin_2h", "kin_3h", "kin_4h", "kin_5h", "kin_6h",
]


def build_univariate_dataset(series: pd.Series, params: dict) -> pd.DataFrame:
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    rows: List[List[float]] = []
    valid_idx: List[int] = []
    for i in range(5, len(vals)):  # minimo 6 valori
        w = vals[max(0, i - 12) : i + 1]
        if np.isnan(vals[i]) or np.isnan(w[-6:]).sum() > 1:
            continue
        rows.append(_extract_single_row_features(vals, i, params))
        valid_idx.append(i)
    return pd.DataFrame(rows, index=series.index[valid_idx], columns=FEATURE_COLS)


def _smooth_deltas(deltas: np.ndarray) -> np.ndarray:
    anchored = np.concatenate([[0.0], deltas])
    sm = savgol_filter(anchored, window_length=5, polyorder=2)
    return 0.7 * sm[1:] + 0.3 * deltas


def train_and_evaluate(
    events_dfs: Optional[Dict[str, pd.DataFrame]] = None,
    base_dir: Path = BASE_DIR,
    cleaning_report: Optional[Dict[str, Dict[str, dict]]] = None,
) -> Tuple[dict, dict]:
    """
    Carica dinamicamente tutti i CSV storici Arpae-SIMC presenti nella cartella,
    aggiorna l'analisi (`analisi_risultati.json`, `dati_puliti_lamone.csv`),
    addestra i modelli univariati (Reda, Pieve Cesato e Mezzano), valuta in LOEO-CV e
    verifica la correzione di picco (+~0,50 m) e ritardo (+~1h / 4 step).
    """
    discovered_files = discover_arpae_csv_files(base_dir)
    csv_signature = get_csv_signature(base_dir)

    if events_dfs is None:
        events_dfs, cleaning_report = load_all_events(base_dir)
    analysis = analyze_events(events_dfs)
    if cleaning_report is not None or not (base_dir / "analisi_risultati.json").exists():
        try:
            save_outputs(events_dfs, cleaning_report or {}, analysis, base_dir)
        except OSError:
            pass

    bundle: dict = {
        "schema_version": 7,
        "univariate": True,
        "csv_signature": csv_signature,
        "event_files": [p.name for p in discovered_files],
        "event_names": list(events_dfs.keys()),
        "step_minutes": STEP_MINUTES,
        "horizon_hours": HORIZON_HOURS,
        "horizon_steps": HORIZON_STEPS,
        "band_halfwidth_by_h": BAND_HALFWIDTH_BY_H,
        "targets": {},
    }
    metrics_report: dict = {
        "csv_signature": csv_signature,
        "event_files": [p.name for p in discovered_files],
        "event_names": list(events_dfs.keys()),
        "n_events": len(events_dfs),
        "band_halfwidth_by_h": {str(k): v for k, v in BAND_HALFWIDTH_BY_H.items()},
    }

    for target in TARGET_STATIONS:
        params = STATION_INERTIA_PARAMS[target]
        blend_kin = params["blend_kin"]
        alpha = params["alpha"]

        ev_data = {}
        for ev_name, df_ev in events_dfs.items():
            if target not in df_ev.columns or df_ev[target].dropna().empty:
                continue
            s = df_ev[target]
            X = build_univariate_dataset(s, params)
            if X.empty:
                continue
            Y = pd.DataFrame({h: s.shift(-h) - s for h in HORIZONS}, index=s.index).loc[X.index]
            ev_data[ev_name] = (X, Y, s.loc[X.index])

        # 1. Leave-One-Event-Out Cross-Validation (solo sulla singola stazione!)
        sq_errs = {h: [] for h in HORIZONS}
        abs_errs = {h: [] for h in HORIZONS}
        for test_ev in ev_data:
            X_tr = pd.concat([ev_data[e][0] for e in ev_data if e != test_ev])
            Y_tr = pd.concat([ev_data[e][1] for e in ev_data if e != test_ev])
            X_te, Y_te, _ = ev_data[test_ev]

            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_tr)
            X_te_s = sc.transform(X_te)

            ar_mat = np.zeros((len(X_te), HORIZON_STEPS))
            for j, h in enumerate(HORIZONS):
                m = Y_tr[h].notna().to_numpy()
                reg = Ridge(alpha=alpha)
                reg.fit(X_tr_s[m], Y_tr.loc[m, h].to_numpy())
                ar_mat[:, j] = reg.predict(X_te_s)

            kin_mat = np.vstack(
                [
                    inertial_damped_extrapolation(r["y0"], r["v0"], r["a0"], r["v1h"], params) - r["y0"]
                    for _, r in X_te.iterrows()
                ]
            )
            comb = (1.0 - blend_kin) * ar_mat + blend_kin * kin_mat
            sm = np.vstack([_smooth_deltas(comb[i]) for i in range(len(X_te))])

            for j, h in enumerate(HORIZONS):
                m_te = Y_te[h].notna().to_numpy()
                if m_te.any():
                    err = sm[m_te, j] - Y_te.loc[m_te, h].to_numpy()
                    sq_errs[h].extend((err ** 2).tolist())
                    abs_errs[h].extend(np.abs(err).tolist())

        rmse_by_h = {h: round(float(np.sqrt(np.mean(sq_errs[h]))), 3) for h in HORIZONS}
        mae_by_h = {h: round(float(np.mean(abs_errs[h])), 3) for h in HORIZONS}

        # 2. Addestramento finale su tutti i CSV storici della singola stazione
        X_all = pd.concat([ev_data[e][0] for e in ev_data])
        Y_all = pd.concat([ev_data[e][1] for e in ev_data])
        sc_final = StandardScaler()
        X_all_s = sc_final.fit_transform(X_all)

        final_models: Dict[int, Ridge] = {}
        for h in HORIZONS:
            m = Y_all[h].notna().to_numpy()
            reg = Ridge(alpha=alpha)
            reg.fit(X_all_s[m], Y_all.loc[m, h].to_numpy())
            final_models[h] = reg

        bundle["targets"][target] = {
            "params": params,
            "feature_cols": FEATURE_COLS,
            "scaler": sc_final,
            "models": final_models,
            "rmse_by_h": rmse_by_h,
            "mae_by_h": mae_by_h,
        }

        # 3. Verifica calibrazione sui colmi reali dei CSV + confronto con parabola semplice
        calibration_rows = []
        for ev_name, df_ev in events_dfs.items():
            if target not in df_ev.columns or df_ev[target].dropna().empty:
                continue
            s = df_ev[target]
            pk_ts = s.idxmax()
            pk_val = float(s.max())
            for lead_h in (3, 2):
                t0 = pk_ts - pd.Timedelta(hours=lead_h)
                win = s.loc[t0 - pd.Timedelta(hours=2.5) : t0].dropna()
                if len(win) < 6 or t0 not in s.index or pd.isna(s.loc[t0]):
                    continue
                fc, sm_info = predict_univariate_6h(bundle, target, win)
                err_m = round(sm_info["forecast_peak_m"] - pk_val, 2)
                dt_min = int(round((sm_info["forecast_peak_time"] - pk_ts).total_seconds() / 60.0))
                calibration_rows.append(
                    {
                        "evento": ev_name,
                        "finestra": f"-{lead_h}h dal colmo",
                        "t0_utc": t0.strftime("%Y-%m-%d %H:%M"),
                        "picco_reale_m": round(pk_val, 2),
                        "picco_previsto_m": sm_info["forecast_peak_m"],
                        "errore_cm": int(round(err_m * 100)),
                        "orario_reale": pk_ts.strftime("%d/%m %H:%M"),
                        "orario_previsto": sm_info["forecast_peak_time"].strftime("%d/%m %H:%M"),
                        "errore_orario_min": dt_min,
                        "parabola_semplice_m": sm_info["baseline_parabola_peak_m"],
                        "delta_vs_parabola_m": sm_info["delta_peak_vs_parabola_m"],
                        "ritardo_vs_parabola_min": sm_info["delay_vs_parabola_min"],
                        "banda_min_m": sm_info["forecast_peak_min_m"],
                        "banda_max_m": sm_info["forecast_peak_max_m"],
                    }
                )

        metrics_report[target] = {
            "rmse_1h": rmse_by_h[4],
            "rmse_2h": rmse_by_h[8],
            "rmse_3h": rmse_by_h[12],
            "rmse_4h": rmse_by_h[16],
            "rmse_6h": rmse_by_h[24],
            "mae_2h": mae_by_h[8],
            "mae_6h": mae_by_h[24],
            "mean_lift_vs_parabola_m": round(float(np.mean([r["delta_vs_parabola_m"] for r in calibration_rows])), 2),
            "mean_delay_vs_parabola_min": int(round(float(np.mean([r["ritardo_vs_parabola_min"] for r in calibration_rows])))),
            "calibration_tests": calibration_rows,
        }

    bundle["metrics_report"] = metrics_report
    bundle["peaks_summary"] = analysis.get("peaks_summary", {})

    try:
        joblib.dump(bundle, base_dir / MODEL_PATH.name, compress=3)
        with open(base_dir / METRICS_PATH.name, "w", encoding="utf-8") as f:
            json.dump(metrics_report, f, indent=2, ensure_ascii=False)
    except OSError:
        pass

    return bundle, metrics_report


def load_model_bundle(
    path: Path = MODEL_PATH,
    base_dir: Path = BASE_DIR,
    events_dfs: Optional[Dict[str, pd.DataFrame]] = None,
    cleaning_report: Optional[Dict[str, Dict[str, dict]]] = None,
    csv_signature: Optional[str] = None,
) -> dict:
    """
    Carica il modello univariato; riaddestra AUTOMATICAMENTE dai CSV se:
    - il file .joblib del modello non esiste (es. su Streamlit Cloud dopo git clone)
    - il file .joblib è corrotto o incompatibile tra versioni di scikit-learn/Python
    - lo schema è obsoleto (< 7)
    - sono stati aggiunti/modificati file CSV nella cartella (controllo dinamico via glob)
    Se `events_dfs` è già stato letto e pulito in cache, lo riutilizza senza rileggere i CSV.
    """
    current_sig = csv_signature if csv_signature is not None else get_csv_signature(base_dir)
    bundle = None
    if path.exists():
        try:
            bundle = joblib.load(path)
        except Exception:
            bundle = None

    if (
        bundle is None
        or not isinstance(bundle, dict)
        or bundle.get("schema_version", 0) < 7
        or not bundle.get("univariate", False)
        or bundle.get("csv_signature") != current_sig
        or not all(t in bundle.get("targets", {}) for t in TARGET_STATIONS)
    ):
        bundle, _ = train_and_evaluate(
            events_dfs=events_dfs, base_dir=base_dir, cleaning_report=cleaning_report
        )
    return bundle


def compute_auto_upstream_weight(
    upstream_target: dict,
    n_local_obs: int = 8,
) -> Tuple[float, str]:
    """
    Calcola il peso automatico idrologico w ∈ [0.25, 0.75] (arrotondato a passi del 5%)
    da assegnare alla stima di Propagazione Monte-Valle rispetto al modello univariato locale:
    - Più la stazione guida di monte è vicina (lag ridotto), correlata (r alto) e precisa
      (MAE basso), maggiore è il peso assegnato a monte (es. Faenza -> Reda ~60-65%).
    - Se le stazioni osservate sono lontane (es. Marradi/Modigliana -> ~40-50%) o se
      l'utente ha già inserito molte misure locali recenti (10-12 punti), il peso
      si sposta verso l'idrometro locale.
    Restituisce (peso_float_0_1, motivazione_breve).
    """
    eff_lag_h = upstream_target.get("eff_lag_hours")
    eff_corr = upstream_target.get("eff_corr")
    eff_mae_m = upstream_target.get("eff_mae_m")

    lag_h = 3.5 if eff_lag_h is None else max(0.0, float(eff_lag_h))
    corr = 0.90 if eff_corr is None else float(np.clip(eff_corr, 0.40, 1.0))
    mae_m = 0.30 if eff_mae_m is None else max(0.05, float(eff_mae_m))

    s_prox = float(np.exp(-lag_h / 7.5))
    s_corr = corr ** 2
    s_mae = 1.0 / (1.0 + mae_m / 0.45)

    w_up = 0.25 + 0.45 * (0.45 * s_prox + 0.30 * s_corr + 0.25 * s_mae)

    # Aggiustamento in base alla ricchezza dei dati locali (4 punti -> +0,06; 12 punti -> -0,08)
    n_eff = max(4, int(n_local_obs))
    adj_local = 0.06 - 0.14 * float(np.clip((n_eff - 4) / 8.0, 0.0, 1.0))

    w_raw = float(np.clip(w_up + adj_local, 0.25, 0.75))
    w_rounded = round(w_raw * 20.0) / 20.0  # passo 5% (0.05)

    lag_it = f"{lag_h:.1f}".replace(".", ",")
    corr_it = f"{corr:.2f}".replace(".", ",")
    reason = f"Δt≈{lag_it}h, r={corr_it}, {n_eff} misure locali"
    return float(w_rounded), reason


def apply_upstream_peak_constraint(
    t0: pd.Timestamp,
    y0: float,
    v0: float,
    v1h: float,
    base_levels: np.ndarray,
    upstream_target: dict,
    upstream_weight: Optional[float] = None,
    n_local_obs: int = 8,
) -> Tuple[np.ndarray, dict]:
    """
    Fonde in modo fluido (C¹) la previsione univariata locale con il picco stimato
    dalla rete di monte (Propagazione Monte-Valle) tramite peso w ∈ [0, 1]:
    - w = 0,0 (0%): curva univariata autonoma invariata;
    - 0 < w < 1 (fusione pesata): calcola il colmo fuso
        H_fuso = w * H_monte + (1 - w) * H_locale
        t_fuso = w * t_monte + (1 - w) * t_locale
      e costruisce una spline cubica di Hermite vincolata C¹ dai dati locali (y0, v_eff)
      al colmo fuso (t_fuso, H_fuso) con esaurimento idrologico C¹ post-picco;
    - w = 1,0 (100%): vincolo rigido sul picco di monte (H_monte, t_monte).

    Se `upstream_weight` è None, usa automaticamente `compute_auto_upstream_weight`.
    """
    y_up = float(upstream_target["level_m"])
    raw_t_target = upstream_target.get("time")
    t_up: Optional[pd.Timestamp] = (
        pd.Timestamp(raw_t_target) if raw_t_target is not None else None
    )

    auto_w, auto_reason = compute_auto_upstream_weight(upstream_target, n_local_obs=n_local_obs)
    w = auto_w if upstream_weight is None else float(np.clip(upstream_weight, 0.0, 1.0))

    auto_pk_idx = int(np.argmax(base_levels))
    auto_T = float(DT_HOURS[auto_pk_idx])
    auto_pk_val = float(base_levels[auto_pk_idx])
    v_eff = 0.60 * v0 + 0.40 * v1h

    time_constrained = False
    target_note: Optional[str] = None
    plot_target_time: Optional[pd.Timestamp] = None

    if t_up is not None:
        dt_h = (t_up - t0).total_seconds() / 3600.0
        if 0.25 <= dt_h <= 12.0:
            T_up = float(dt_h)
            time_constrained = True
            plot_target_time = t_up
        elif 0.0 < dt_h < 0.25:
            T_up = 0.25
            time_constrained = True
            plot_target_time = t0 + pd.Timedelta(minutes=15)
        elif -2.0 <= dt_h <= 0.0:
            T_up = 0.25 if y_up > y0 + 0.05 else 0.0
            time_constrained = True
            plot_target_time = t_up
            target_note = (
                f"Orario picco stimato da monte ({t_up.strftime('%d/%m %H:%M')}) "
                f"coincidente o appena trascorso rispetto all'ultimo dato locale ({t0.strftime('%d/%m %H:%M')})."
            )
        else:
            T_up = max(1.0, auto_T) if y_up > y0 + 0.05 else max(0.5, auto_T)
            time_constrained = False
            plot_target_time = t0 + pd.Timedelta(minutes=int(round(T_up * 60)))
            y_it = f"{y_up:.2f}".replace(".", ",")
            target_note = (
                f"Orario stimato da monte ({t_up.strftime('%d/%m %H:%M')}) fuori dalla finestra locale "
                f"(rispetto a {t0.strftime('%d/%m %H:%M')}): applicata la fusione sul livello ({y_it} m) "
                f"all'orario del modello locale."
            )
    else:
        T_up = max(1.0, auto_T) if y_up > y0 + 0.05 else max(0.5, auto_T)
        time_constrained = False
        plot_target_time = t0 + pd.Timedelta(minutes=int(round(T_up * 60)))
        target_note = (
            "Orario picco non disponibile dalla propagazione monte-valle: "
            "applicata la fusione sul solo livello all'orario del modello locale."
        )

    # Caso w == 0: restituisce esattamente la curva univariata autonoma
    if w <= 1e-6:
        info = {
            "applied": True,
            "weight_used": 0.0,
            "auto_weight": auto_w,
            "auto_weight_reason": auto_reason,
            "fused_level_m": round(auto_pk_val, 2),
            "fused_time": t0 + pd.Timedelta(minutes=int(round(auto_T * 60.0))),
            "target_level_m": round(y_up, 2),
            "target_time_raw": t_up,
            "target_time_plot": plot_target_time,
            "time_constrained": bool(time_constrained),
            "beyond_6h": False,
            "target_lead_min": int(round(auto_T * 60.0)),
            "stato": upstream_target.get("stato", "Stimato"),
            "stazioni_guida": upstream_target.get("stazioni_guida", "Propagazione Monte-Valle"),
            "note": target_note,
        }
        return base_levels.copy(), info

    # Calcolo del colmo fuso (media pesata tra stima di monte e modello locale)
    y_fused = w * y_up + (1.0 - w) * auto_pk_val
    T_fused = (w * T_up + (1.0 - w) * auto_T) if time_constrained else auto_T

    # Calcolo tasso di esaurimento post-picco realistico per il Lamone
    rem_h = max(0.5, float(HORIZON_HOURS) - auto_T)
    base_drop_rate = max(0.0, float(base_levels[auto_pk_idx] - base_levels[-1])) / rem_h
    r_phys = max(0.18, 0.048 * max(y_fused, y0))
    r_max = float(np.clip(0.5 * base_drop_rate + 0.5 * r_phys, 0.16, max(0.35, 0.06 * max(y_fused, y0))))
    tau_r = 1.15

    if T_fused <= 0.0:
        s = DT_HOURS
        v_start = min(0.0, v_eff)
        y_guide = y0 + v_start * tau_r * (1.0 - np.exp(-s / tau_r)) - r_max * (s - tau_r * (1.0 - np.exp(-s / tau_r)))
    else:
        dy = y_fused - y0
        if dy >= 0.0:
            # Limite analitico anti-overshoot della cubica di Hermite con y'(T)=0: 0 <= T*v_init <= 3*dy
            v_init = float(np.clip(v_eff, 0.0, 2.4 * dy / max(T_fused, 0.25)))
        else:
            v_init = float(np.clip(v_eff, 2.4 * dy / max(T_fused, 0.25), 0.0))

        u = np.clip(DT_HOURS / T_fused, 0.0, 1.0)
        h00 = 2.0 * (u ** 3) - 3.0 * (u ** 2) + 1.0
        h10 = (u ** 3) - 2.0 * (u ** 2) + u
        h01 = -2.0 * (u ** 3) + 3.0 * (u ** 2)
        y_rise = h00 * y0 + h10 * (T_fused * v_init) + h01 * y_fused

        s = np.maximum(0.0, DT_HOURS - T_fused)
        y_rec = y_fused - r_max * (s - tau_r * (1.0 - np.exp(-s / tau_r)))

        y_guide = np.where(DT_HOURS <= T_fused, y_rise, y_rec)

    # Transizione continua verso base_levels per pesi molto bassi (w < 0.20)
    if w < 0.20:
        alpha = w / 0.20
        y_const = alpha * y_guide + (1.0 - alpha) * base_levels
    else:
        y_const = y_guide

    y_const = np.maximum(0.0, y_const)

    info = {
        "applied": True,
        "weight_used": round(w, 2),
        "auto_weight": auto_w,
        "auto_weight_reason": auto_reason,
        "fused_level_m": round(float(y_fused), 2),
        "fused_time": t0 + pd.Timedelta(minutes=int(round(T_fused * 60.0))),
        "target_level_m": round(y_up, 2),
        "target_time_raw": t_up,
        "target_time_plot": plot_target_time,
        "time_constrained": bool(time_constrained),
        "beyond_6h": bool(time_constrained and T_up > float(HORIZON_HOURS)),
        "target_lead_min": int(round(T_fused * 60.0)),
        "stato": upstream_target.get("stato", "Stimato"),
        "stazioni_guida": upstream_target.get("stazioni_guida", "Propagazione Monte-Valle"),
        "note": target_note,
    }
    return y_const, info


def predict_univariate_6h(
    bundle: dict,
    target_station: str,
    recent_series: pd.Series,
    upstream_peak_target: Optional[dict] = None,
    upstream_weight: Optional[float] = None,
) -> Tuple[pd.DataFrame, dict]:
    """
    Previsione UNIVARIATA a 6 ore (24 passi da 15 minuti) a partire dalla serie
    storica recente (minimo 4 valori, consigliati 6-12) della stazione scelta.
    Se `upstream_peak_target` è fornito (dalla Scheda 1 Propagazione Monte-Valle),
    fonde in modo fluido la previsione locale con il picco stimato da monte secondo
    `upstream_weight` (o peso automatico idrologico se None).
    """
    if target_station not in bundle["targets"]:
        raise ValueError(f"Stazione non supportata: {target_station}")

    s = pd.to_numeric(recent_series, errors="coerce").dropna().sort_index()
    if len(s) < 4:
        raise ValueError("Inserire almeno 4 valori numerici validi (consigliati 6–12 valori a passo 15 minuti).")

    # Allinea su griglia regolare 15 minuti e interpola eventuali buchi brevi
    full_idx = pd.date_range(s.index.min(), s.index.max(), freq="15min")
    s_reg = s.reindex(full_idx).interpolate(method="time", limit=3).dropna()
    if len(s_reg) < 4:
        raise ValueError("Servono almeno 4 intervalli validi a passo 15 minuti.")

    pack = bundle["targets"][target_station]
    params = pack["params"]
    blend_kin = params["blend_kin"]

    vals = s_reg.to_numpy(dtype=float)
    t0 = s_reg.index[-1]
    y0, v0, a0, v1h = fit_local_kinematics(vals)

    # 1. Componente autoregressiva non lineare (addestrata sui CSV della singola stazione)
    feat_vec = _extract_single_row_features(vals, len(vals) - 1, params)
    X_row = pd.DataFrame([feat_vec], columns=pack["feature_cols"])
    X_sc = pack["scaler"].transform(X_row)
    ar_deltas = np.array([float(pack["models"][h].predict(X_sc)[0]) for h in HORIZONS], dtype=float)

    # 2. Componente di estrapolazione polinomiale smorzata con inerzia corretta
    kin_levels = inertial_damped_extrapolation(y0, v0, a0, v1h, params)
    kin_deltas = kin_levels - y0

    # Combinazione fluida + smoothing Savitzky-Golay ancorato a t0
    comb_deltas = (1.0 - blend_kin) * ar_deltas + blend_kin * kin_deltas
    sm_deltas = _smooth_deltas(comb_deltas)
    autonomous_levels = np.maximum(0.0, y0 + sm_deltas)

    # 3. Fusione pesata opzionale con Propagazione Monte-Valle (Scheda 1)
    constraint_info: dict = {"applied": False}
    if upstream_peak_target is not None and upstream_peak_target.get("level_m") is not None:
        pred_levels, constraint_info = apply_upstream_peak_constraint(
            t0=t0,
            y0=y0,
            v0=v0,
            v1h=v1h,
            base_levels=autonomous_levels,
            upstream_target=upstream_peak_target,
            upstream_weight=upstream_weight,
            n_local_obs=int(len(s_reg)),
        )
    else:
        pred_levels = autonomous_levels

    # Curva di confronto: semplice parabola smorzata (senza correzione inerzia)
    parab_levels = simple_damped_parabola(y0, v0, a0)

    # Banda di confidenza stretta e leggibile (±0,25 m a 2h -> ±0,45 m a 6h)
    hw_arr = np.array([BAND_HALFWIDTH_BY_H[h] for h in HORIZONS], dtype=float)
    band_min = np.maximum(0.0, pred_levels - hw_arr)
    band_max = pred_levels + hw_arr

    future_times = [t0 + pd.Timedelta(minutes=h * STEP_MINUTES) for h in HORIZONS]
    forecast_df = pd.DataFrame(
        {
            "livello_previsto_m": np.round(pred_levels, 2),
            "livello_autonomo_m": np.round(autonomous_levels, 2),
            "banda_min_m": np.round(band_min, 2),
            "banda_max_m": np.round(band_max, 2),
            "semiampiezza_m": np.round(hw_arr, 2),
            "parabola_semplice_m": np.round(parab_levels, 2),
            "orizzonte_min": [h * STEP_MINUTES for h in HORIZONS],
        },
        index=pd.DatetimeIndex(future_times, name="timestamp"),
    )

    peak_idx = int(np.argmax(pred_levels))
    peak_val = float(pred_levels[peak_idx])
    peak_time = future_times[peak_idx]
    peak_hw = float(hw_arr[peak_idx])
    peak_min = float(band_min[peak_idx])
    peak_max = float(band_max[peak_idx])

    auto_pk_idx = int(np.argmax(autonomous_levels))
    auto_pk_val = float(autonomous_levels[auto_pk_idx])

    parab_pk_idx = int(np.argmax(parab_levels))
    parab_pk_val = float(parab_levels[parab_pk_idx])
    delay_vs_parab_min = (peak_idx - parab_pk_idx) * STEP_MINUTES
    delta_vs_parab_m = peak_val - parab_pk_val

    if peak_val >= y0 + 0.05:
        if peak_idx == len(pred_levels) - 1:
            phase = "In crescita continua (colmo possibile oltre +6h)"
        elif peak_idx <= 3:
            phase = "Picco imminente (entro 1 ora)"
        elif a0 > 0.08:
            phase = "Fase di salita in accelerazione"
        else:
            phase = "Onda in crescita verso il picco"
    else:
        phase = "Fase di esaurimento / picco già transitato"

    lead_min = int(round((peak_time - t0).total_seconds() / 60.0))

    summary = {
        "target_station": target_station,
        "n_obs_used": int(len(s_reg)),
        "last_obs_time": t0,
        "last_obs_level_m": round(y0, 2),
        "velocity_m_per_h": round(v0, 2),
        "acceleration_m_per_h2": round(a0, 2),
        "forecast_peak_m": round(peak_val, 2),
        "forecast_peak_min_m": round(peak_min, 2),
        "forecast_peak_max_m": round(peak_max, 2),
        "forecast_peak_hw_m": round(peak_hw, 2),
        "forecast_peak_time": peak_time,
        "forecast_peak_lead_min": lead_min,
        "delta_to_peak_m": round(peak_val - y0, 2),
        "autonomous_peak_m": round(auto_pk_val, 2),
        "delta_vs_autonomous_m": round(peak_val - auto_pk_val, 2),
        "baseline_parabola_peak_m": round(parab_pk_val, 2),
        "delta_peak_vs_parabola_m": round(delta_vs_parab_m, 2),
        "delay_vs_parabola_min": int(delay_vs_parab_min),
        "upstream_constraint": constraint_info,
        "phase": phase,
    }
    return forecast_df, summary


def main() -> None:
    files = discover_arpae_csv_files(BASE_DIR)
    print(f"CSV storici Arpae-SIMC rilevati dinamicamente ({len(files)}): {[p.name for p in files]}")
    print("Addestramento modello UNIVARIATO 6 ore (Reda e Pieve Cesato)...")
    _, metrics = train_and_evaluate(base_dir=BASE_DIR)

    print("\n" + "=" * 96)
    print(f"CALIBRAZIONE MODELLO UNIVARIATO 6 ORE SU {metrics['n_events']} EVENTI STORICI: {', '.join(metrics['event_names'])}")
    print("=" * 96)
    print(f"Banda di confidenza: +1h ±{BAND_HALFWIDTH_BY_H[4]:.2f}m | +2h ±{BAND_HALFWIDTH_BY_H[8]:.2f}m | +4h ±{BAND_HALFWIDTH_BY_H[16]:.2f}m | +6h ±{BAND_HALFWIDTH_BY_H[24]:.2f}m")

    for target in TARGET_STATIONS:
        m = metrics[target]
        print(
            f"\n>>> {target} | LOEO RMSE +1h:{m['rmse_1h']:.2f}m +2h:{m['rmse_2h']:.2f}m +4h:{m['rmse_4h']:.2f}m +6h:{m['rmse_6h']:.2f}m | "
            f"Media correzione vs parabola: {m['mean_lift_vs_parabola_m']:+.2f}m, {m['mean_delay_vs_parabola_min']:+d} min"
        )
        for r in m["calibration_tests"]:
            print(
                f"  {r['evento']:14s} ({r['finestra']:13s}) | Reale={r['picco_reale_m']:5.2f}m | "
                f"Prev={r['picco_previsto_m']:5.2f}m (err {r['errore_cm']:+4d} cm, dt {r['errore_orario_min']:+4d}m) | "
                f"vs Parabola ({r['parabola_semplice_m']:5.2f}m): {r['delta_vs_parabola_m']:+.2f}m, {r['ritardo_vs_parabola_min']:+d} min"
            )

    print(f"\nSalvato in: {MODEL_PATH.name} | Metriche: {METRICS_PATH.name}")


if __name__ == "__main__":
    main()
