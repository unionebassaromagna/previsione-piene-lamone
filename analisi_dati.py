"""
analisi_dati.py
Pulizia, validazione e analisi idrologico-idraulica delle serie storiche Arpae-SIMC
per il bacino del fiume Lamone (eventi: Settembre 2024, Marzo 2025, Dicembre 2025).

Calcola:
- Parsing multi-sezione dei CSV Arpae-SIMC con decimali a virgola
- Pulizia valori negativi, picchi isolati (spike) e gestione valori mancanti
- Tempi di propagazione (lag time) tramite cross-correlazione e differenza picco-picco
- Correlazioni tra stazioni di monte (Marradi, Modigliana, Sarna, Faenza, Rivalta RA, Strada Casale)
  e stazioni target (Pieve Cesato, Reda)
"""

from __future__ import annotations

import csv
import glob
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

ITALIAN_MONTHS: Dict[int, str] = {
    1: "Gennaio",
    2: "Febbraio",
    3: "Marzo",
    4: "Aprile",
    5: "Maggio",
    6: "Giugno",
    7: "Luglio",
    8: "Agosto",
    9: "Settembre",
    10: "Ottobre",
    11: "Novembre",
    12: "Dicembre",
}

EXCLUDED_CSV_PREFIXES: Tuple[str, ...] = (
    "dati_puliti",
    "previsione_",
)

TARGET_STATIONS: List[str] = ["Reda", "Pieve Cesato", "Mezzano"]
UPSTREAM_MAIN: List[str] = ["Marradi", "Modigliana", "Sarna", "Faenza"]
UPSTREAM_ALL: List[str] = [
    "Marradi",
    "Strada Casale",
    "Sarna",
    "Modigliana",
    "Rivalta RA",
    "Faenza",
]
ALL_STATIONS: List[str] = [
    "Marradi",
    "Strada Casale",
    "Sarna",
    "Modigliana",
    "Rivalta RA",
    "Faenza",
    "Pieve Cesato",
    "Reda",
    "Mezzano",
]


def _is_arpae_csv(filepath: Path) -> bool:
    """Verifica rapidamente se un CSV è in formato multi-sezione Arpae-SIMC."""
    name_low = filepath.name.lower()
    if any(name_low.startswith(pref) for pref in EXCLUDED_CSV_PREFIXES):
        return False
    try:
        head = filepath.read_bytes()[:2048].decode("latin-1", errors="ignore").lower()
    except OSError:
        return False
    return ("arpae-simc" in head) or ("inizio validit" in head)


def discover_arpae_csv_files(base_dir: Path = BASE_DIR) -> List[Path]:
    """
    Individua dinamicamente tutti i file CSV storici Arpae-SIMC nella cartella
    usando glob.glob('*.csv'), escludendo i file di output generati dall'app.
    """
    pattern = str(base_dir / "*.csv")
    found = [Path(p) for p in sorted(glob.glob(pattern))]
    return [p for p in found if p.is_file() and _is_arpae_csv(p)]


def get_csv_signature(base_dir: Path = BASE_DIR) -> str:
    """Restituisce una firma univoca dei CSV storici presenti (nome, dimensione, mtime)."""
    files = discover_arpae_csv_files(base_dir)
    sig_items = []
    for p in files:
        st = p.stat()
        sig_items.append([p.name, int(st.st_size), int(st.st_mtime)])
    return json.dumps(sig_items, ensure_ascii=False)


def _infer_event_label(filepath: Path, df_event: pd.DataFrame, existing_labels: set) -> str:
    """Ricava un'etichetta leggibile in italiano (es. 'Dicembre 2024') dalla data del picco."""
    ref_ts = None
    for st in ("Reda", "Pieve Cesato"):
        if st in df_event.columns and df_event[st].notna().any():
            ref_ts = df_event[st].idxmax()
            break
    if ref_ts is None and not df_event.empty:
        ref_ts = df_event.index[len(df_event) // 2]

    if ref_ts is not None:
        base_label = f"{ITALIAN_MONTHS.get(ref_ts.month, str(ref_ts.month))} {ref_ts.year}"
        if base_label not in existing_labels:
            return base_label
        day_label = f"{ref_ts.day:02d} {base_label}"
        if day_label not in existing_labels:
            return day_label

    fallback = filepath.stem.replace("_", " ").title()
    return fallback


# Retrocompatibilità: elenco dinamico dei file CSV rilevati nella cartella
EVENT_FILES: Dict[str, str] = {p.stem: p.name for p in discover_arpae_csv_files(BASE_DIR)}


def _read_csv_rows(filepath: Path) -> List[List[str]]:
    """Legge le righe CSV gestendo l'encoding Arpae-SIMC (cp850/cp1252/utf-8)."""
    raw_bytes = filepath.read_bytes()
    text = None
    for enc in ("utf-8-sig", "cp1252", "cp850", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw_bytes.decode("latin-1", errors="replace")
    return list(csv.reader(text.splitlines()))


def parse_arpae_csv(filepath: Path) -> Dict[str, pd.Series]:
    """
    Separa le serie storiche per stazione da un file CSV multi-sezione Arpae-SIMC.
    Converte i decimali con virgola in float e restituisce un dizionario {stazione: Series}.
    """
    rows = _read_csv_rows(filepath)
    stations_data: Dict[str, List[Tuple[str, float]]] = {}
    current_station: str | None = None
    in_data = False

    for i, row in enumerate(rows):
        cleaned = [c.strip() for c in row]
        non_empty = [c for c in cleaned if c != ""]
        if not non_empty:
            continue

        # Intestazione colonne di una sezione stazione
        if len(cleaned) >= 3 and cleaned[0].lower().startswith("inizio validit"):
            # Cerca il nome della stazione nelle 4 righe precedenti
            found_station = None
            for back in range(1, 6):
                if i - back < 0:
                    break
                prev_non_empty = [c.strip() for c in rows[i - back] if c.strip() != ""]
                if len(prev_non_empty) == 1 and "arpae" not in prev_non_empty[0].lower():
                    found_station = prev_non_empty[0]
                    break
            if found_station:
                current_station = found_station
                stations_data.setdefault(current_station, [])
                in_data = True
            continue

        # Nuova intestazione stazione (es. ",Marradi,")
        if len(non_empty) == 1 and "arpae" not in non_empty[0].lower():
            # Verifica se nelle prossime righe compare l'intestazione colonne
            for ahead in range(1, 5):
                if i + ahead < len(rows) and rows[i + ahead] and rows[i + ahead][0].strip().lower().startswith("inizio validit"):
                    in_data = False
                    break
            continue

        if in_data and current_station and len(cleaned) >= 2:
            ts_str = cleaned[0]
            val_str = cleaned[2] if len(cleaned) >= 3 else ""
            # Controllo formato data dd/mm/yyyy HH:MM:SS
            if len(ts_str) >= 16 and ts_str[2] == "/" and ts_str[5] == "/":
                if val_str == "":
                    val = np.nan
                else:
                    try:
                        val = float(val_str.replace(",", "."))
                    except ValueError:
                        val = np.nan
                stations_data[current_station].append((ts_str, val))

    result: Dict[str, pd.Series] = {}
    for st, records in stations_data.items():
        if not records:
            continue
        df_st = pd.DataFrame(records, columns=["timestamp", "level"])
        df_st["timestamp"] = pd.to_datetime(
            df_st["timestamp"], format="%d/%m/%Y %H:%M:%S", errors="coerce"
        )
        df_st = df_st.dropna(subset=["timestamp"]).drop_duplicates(subset=["timestamp"])
        df_st = df_st.sort_values("timestamp").set_index("timestamp")
        result[st] = df_st["level"].rename(st)

    return result


def clean_station_series(
    series: pd.Series,
    max_interp_steps: int = 8,
    spike_mad_factor: float = 4.5,
    spike_min_jump_m: float = 0.55,
) -> Tuple[pd.Series, Dict[str, int]]:
    """
    Pulisce una singola serie idrometrica (passo 15 min):
    1. Allinea su griglia regolare a 15 minuti
    2. Gestisce valori negativi (< 0 m -> NaN) e valori fisicamente impossibili (> 20 m -> NaN)
    3. Rileva e rimuove picchi isolati (spike) tramite filtro Hampel locale (anche vicino a NaN)
       preservando i fronti di piena monotoni reali
    4. Rileva segmenti di malfunzionamento sensore tramite eccesso di oscillazione ad alta frequenza
    5. Interpola linearmente brevi lacune (fino a max_interp_steps * 15 min = 2 ore)
    """
    s = series.copy()
    if s.empty:
        return s, {
            "raw_count": 0,
            "raw_missing": 0,
            "negatives_removed": 0,
            "spikes_removed": 0,
            "interpolated": 0,
            "remaining_missing": 0,
        }

    full_idx = pd.date_range(s.index.min(), s.index.max(), freq="15min")
    s = s.reindex(full_idx)
    raw_missing = int(s.isna().sum())

    # 1. Valori negativi o fisicamente assurdi
    neg_mask = (s < 0.0) | (s > 20.0)
    negatives_removed = int(neg_mask.sum())
    s[neg_mask] = np.nan

    # 2. Rilevamento picchi isolati (2 passaggi per robustezza anche vicino a NaN)
    total_spikes = 0
    for _ in range(2):
        rolling_med = s.rolling(window=7, center=True, min_periods=3).median()
        abs_dev = (s - rolling_med).abs()
        rolling_mad = abs_dev.rolling(window=11, center=True, min_periods=3).median()
        threshold = np.maximum(spike_mad_factor * 1.4826 * rolling_mad.fillna(0.05), spike_min_jump_m)

        # Confronto con il vicino valido precedente e successivo (entro 45 min)
        prev_val = s.ffill(limit=3).shift(1)
        next_val = s.bfill(limit=3).shift(-1)
        diff_prev = s - prev_val
        diff_next = next_val - s
        reverses = (diff_prev * diff_next) < 0
        # Cattura sia spike che rientrano subito, sia spike enormi (>1.2m) sul bordo di una lacuna
        isolated_spike = (
            (abs_dev > threshold)
            & (
                (reverses & (diff_prev.abs() > spike_min_jump_m * 0.65) & (diff_next.abs() > spike_min_jump_m * 0.65))
                | (abs_dev > 1.2)
            )
        )
        n_sp = int(isolated_spike.sum())
        if n_sp == 0:
            break
        s[isolated_spike] = np.nan
        total_spikes += n_sp

    # 3. Rilevamento segmenti di malfunzionamento sensore (oscillazione anomala su finestra 2h)
    # Su un fronte di piena reale monotono: sum(|diff|) - |net_change| ~ 0
    valid_series = s.dropna()
    if len(valid_series) >= 6:
        d = valid_series.diff().abs()
        win_path = d.rolling(window=6, center=True, min_periods=4).sum()
        win_net = (valid_series - valid_series.shift(5)).abs().rolling(window=6, center=True, min_periods=1).max()
        excess_osc = win_path - win_net.fillna(0.0)
        glitch_idx = valid_series.index[excess_osc > 2.2]
        if len(glitch_idx) > 0:
            s.loc[glitch_idx] = np.nan
            total_spikes += int(len(glitch_idx))

    # 4. Interpolazione lineare per lacune brevi (max 2 ore)
    missing_before_interp = int(s.isna().sum())
    s_clean = s.interpolate(method="time", limit=max_interp_steps, limit_area="inside")
    remaining_missing = int(s_clean.isna().sum())
    interpolated = missing_before_interp - remaining_missing

    stats = {
        "raw_count": len(full_idx),
        "raw_missing": raw_missing,
        "negatives_removed": negatives_removed,
        "spikes_removed": total_spikes,
        "interpolated": interpolated,
        "remaining_missing": remaining_missing,
    }
    return s_clean, stats


def load_all_events(base_dir: Path = BASE_DIR) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Dict[str, dict]]]:
    """
    Scansiona dinamicamente tutti i CSV Arpae-SIMC presenti nella cartella (`glob.glob('*.csv')`),
    li pulisce e li restituisce ordinati cronologicamente in un dizionario {nome_evento: DataFrame}.
    """
    csv_files = discover_arpae_csv_files(base_dir)
    if not csv_files:
        raise FileNotFoundError(f"Nessun file CSV Arpae-SIMC trovato in {base_dir}")

    parsed_items: List[Tuple[pd.Timestamp, Path, pd.DataFrame, Dict[str, dict]]] = []

    for path in csv_files:
        raw_dict = parse_arpae_csv(path)
        if not raw_dict:
            continue
        cleaned_series: Dict[str, pd.Series] = {}
        file_report: Dict[str, dict] = {}

        for st, ser in raw_dict.items():
            s_clean, stats = clean_station_series(ser)
            cleaned_series[st] = s_clean
            file_report[st] = stats

        df_event = pd.DataFrame(cleaned_series).sort_index()
        cols = [c for c in ALL_STATIONS if c in df_event.columns] + [
            c for c in df_event.columns if c not in ALL_STATIONS
        ]
        df_event = df_event[cols]
        sort_ts = df_event.index.min() if not df_event.empty else pd.Timestamp.min
        parsed_items.append((sort_ts, path, df_event, file_report))

    # Ordina cronologicamente gli eventi (es. Settembre 2024, Dicembre 2024, Marzo 2025, Dicembre 2025)
    parsed_items.sort(key=lambda item: item[0])

    events_dfs: Dict[str, pd.DataFrame] = {}
    cleaning_report: Dict[str, Dict[str, dict]] = {}
    used_labels: set = set()

    for _, path, df_event, file_report in parsed_items:
        ev_label = _infer_event_label(path, df_event, used_labels)
        used_labels.add(ev_label)
        events_dfs[ev_label] = df_event
        cleaning_report[ev_label] = file_report

    return events_dfs, cleaning_report


def compute_cross_correlation_lag(
    upstream: pd.Series,
    target: pd.Series,
    max_lag_hours: float = 12.0,
    step_minutes: int = 15,
    use_diff: bool = False,
) -> Tuple[float, float, Dict[float, float]]:
    """
    Calcola la cross-correlazione tra upstream(t - lag) e target(t).
    Un lag positivo significa che la stazione di monte anticipa la stazione target di `lag` ore.
    """
    max_steps = int(round(max_lag_hours * 60 / step_minutes))
    u = upstream.diff() if use_diff else upstream
    y = target.diff() if use_diff else target

    corr_by_lag: Dict[float, float] = {}
    best_lag_h = np.nan
    best_corr = -np.inf

    for lag_steps in range(-8, max_steps + 1):  # da -2h a +max_lag_hours
        shifted_u = u.shift(lag_steps)
        valid = pd.concat([shifted_u, y], axis=1).dropna()
        if len(valid) < 20 or valid.iloc[:, 0].std() < 1e-6 or valid.iloc[:, 1].std() < 1e-6:
            continue
        r = float(valid.iloc[:, 0].corr(valid.iloc[:, 1]))
        lag_h = lag_steps * step_minutes / 60.0
        corr_by_lag[lag_h] = round(r, 4)
        if r > best_corr:
            best_corr = r
            best_lag_h = lag_h

    if best_corr == -np.inf:
        best_corr = np.nan
    return best_lag_h, best_corr, corr_by_lag


def analyze_events(events_dfs: Dict[str, pd.DataFrame]) -> dict:
    """
    Esegue l'analisi completa di picchi, tempi di propagazione (lag time) e correlazioni
    tra stazioni di monte e target (Pieve Cesato, Reda).
    """
    peaks_summary: Dict[str, Dict[str, dict]] = {}
    for ev_name, df in events_dfs.items():
        peaks_summary[ev_name] = {}
        for col in df.columns:
            s = df[col].dropna()
            if s.empty:
                continue
            peak_val = float(s.max())
            peak_ts = s.idxmax()
            peaks_summary[ev_name][col] = {
                "min_m": round(float(s.min()), 2),
                "max_m": round(peak_val, 2),
                "peak_time_utc": peak_ts.strftime("%Y-%m-%d %H:%M"),
                "valid_obs": int(len(s)),
                "total_obs": int(len(df)),
                "completeness_pct": round(100.0 * len(s) / max(len(df), 1), 1),
            }

    # Analisi lag time e correlazioni per target
    lag_analysis: Dict[str, Dict[str, dict]] = {}
    for target in TARGET_STATIONS:
        lag_analysis[target] = {}
        for up in UPSTREAM_ALL:
            per_event_lags_xcorr = []
            per_event_corrs = []
            per_event_lags_peak = []
            per_event_details = {}

            # Concatena tutte le serie per cross-correlazione pooled (con gap di NaN tra eventi)
            pooled_u_list = []
            pooled_y_list = []

            for ev_name, df in events_dfs.items():
                if up not in df.columns or target not in df.columns:
                    continue
                u = df[up]
                y = df[target]

                lag_h, corr_val, _ = compute_cross_correlation_lag(u, y, max_lag_hours=12.0, use_diff=False)
                lag_diff_h, corr_diff_val, _ = compute_cross_correlation_lag(u, y, max_lag_hours=12.0, use_diff=True)

                # Differenza temporale picco-picco (solo se entrambe le serie hanno buona copertura attorno al picco)
                peak_lag_h = np.nan
                if u.notna().mean() > 0.7 and y.notna().mean() > 0.7:
                    peak_u_ts = u.idxmax()
                    peak_y_ts = y.idxmax()
                    peak_lag_h = (peak_y_ts - peak_u_ts).total_seconds() / 3600.0

                per_event_details[ev_name] = {
                    "lag_xcorr_h": None if np.isnan(lag_h) else round(lag_h, 2),
                    "corr_at_best_lag": None if np.isnan(corr_val) else round(corr_val, 4),
                    "lag_diff_h": None if np.isnan(lag_diff_h) else round(lag_diff_h, 2),
                    "corr_diff": None if np.isnan(corr_diff_val) else round(corr_diff_val, 4),
                    "lag_peak_to_peak_h": None if np.isnan(peak_lag_h) else round(peak_lag_h, 2),
                }

                if not np.isnan(lag_h) and u.notna().mean() > 0.6 and y.notna().mean() > 0.6:
                    per_event_lags_xcorr.append(lag_h)
                    per_event_corrs.append(corr_val)
                if not np.isnan(peak_lag_h):
                    per_event_lags_peak.append(peak_lag_h)

                # Aggiungi separatore NaN (60 passi = 15 ore) per evitare contaminazioni tra eventi
                sep = pd.Series([np.nan] * 60)
                pooled_u_list.extend([u.reset_index(drop=True), sep])
                pooled_y_list.extend([y.reset_index(drop=True), sep])

            pooled_u = pd.concat(pooled_u_list, ignore_index=True)
            pooled_y = pd.concat(pooled_y_list, ignore_index=True)
            pooled_lag_h, pooled_corr, corr_curve = compute_cross_correlation_lag(
                pooled_u, pooled_y, max_lag_hours=12.0, use_diff=False
            )
            pooled_lag_diff_h, pooled_corr_diff, _ = compute_cross_correlation_lag(
                pooled_u, pooled_y, max_lag_hours=12.0, use_diff=True
            )
            corr_lag0 = corr_curve.get(0.0, np.nan)

            lag_analysis[target][up] = {
                "pooled_lag_xcorr_h": None if np.isnan(pooled_lag_h) else round(pooled_lag_h, 2),
                "pooled_corr_max": None if np.isnan(pooled_corr) else round(pooled_corr, 4),
                "pooled_corr_lag0": None if np.isnan(corr_lag0) else round(float(corr_lag0), 4),
                "pooled_lag_diff_h": None if np.isnan(pooled_lag_diff_h) else round(pooled_lag_diff_h, 2),
                "pooled_corr_diff": None if np.isnan(pooled_corr_diff) else round(pooled_corr_diff, 4),
                "mean_event_lag_xcorr_h": round(float(np.mean(per_event_lags_xcorr)), 2)
                if per_event_lags_xcorr
                else None,
                "mean_peak_to_peak_h": round(float(np.mean(per_event_lags_peak)), 2)
                if per_event_lags_peak
                else None,
                "per_event": per_event_details,
                "corr_curve": {str(k): v for k, v in corr_curve.items()},
            }

    return {
        "peaks_summary": peaks_summary,
        "lag_analysis": lag_analysis,
    }


def save_outputs(
    events_dfs: Dict[str, pd.DataFrame],
    cleaning_report: Dict[str, Dict[str, dict]],
    analysis: dict,
    out_dir: Path = BASE_DIR,
) -> None:
    """Salva i dati puliti in un CSV unificato e il report JSON dell'analisi."""
    frames = []
    for ev_name, df in events_dfs.items():
        tmp = df.copy()
        tmp.insert(0, "evento", ev_name)
        tmp.index.name = "timestamp_utc"
        frames.append(tmp.reset_index())
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(out_dir / "dati_puliti_lamone.csv", index=False)

    payload = {
        "cleaning_report": cleaning_report,
        "peaks_summary": analysis["peaks_summary"],
        "lag_analysis": analysis["lag_analysis"],
    }
    with open(out_dir / "analisi_risultati.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def print_report(cleaning_report: dict, analysis: dict) -> None:
    """Stampa a console un riepilogo leggibile dell'analisi idraulica."""
    print("=" * 80)
    print("ANALISI SERIE IDROMETRICHE FIUME LAMONE (ARPAE-SIMC)")
    print("=" * 80)

    for ev_name, st_dict in cleaning_report.items():
        print(f"\n--- EVENTO: {ev_name} ---")
        rows = []
        for st, stats in st_dict.items():
            pk = analysis["peaks_summary"][ev_name].get(st, {})
            rows.append(
                {
                    "Stazione": st,
                    "Oss.": stats["raw_count"],
                    "Manc.Orig": stats["raw_missing"],
                    "Neg.Rim": stats["negatives_removed"],
                    "Spike.Rim": stats["spikes_removed"],
                    "Interp.": stats["interpolated"],
                    "Manc.Res": stats["remaining_missing"],
                    "Min(m)": pk.get("min_m"),
                    "Picco(m)": pk.get("max_m"),
                    "Ora Picco (UTC)": pk.get("peak_time_utc"),
                }
            )
        print(pd.DataFrame(rows).to_string(index=False))

    print("\n" + "=" * 80)
    print("TEMPI DI PROPAGAZIONE (LAG TIME) E CORRELAZIONI MONTE -> TARGET")
    print("=" * 80)
    for target in TARGET_STATIONS:
        print(f"\n>>> STAZIONE TARGET: {target}")
        rows = []
        for up in UPSTREAM_ALL:
            info = analysis["lag_analysis"][target][up]
            rows.append(
                {
                    "Stazione Monte": up,
                    "Lag XCorr (h)": info["pooled_lag_xcorr_h"],
                    "Corr Max": info["pooled_corr_max"],
                    "Corr Lag0": info["pooled_corr_lag0"],
                    "Lag Deriv. (h)": info["pooled_lag_diff_h"],
                    "Corr Deriv.": info["pooled_corr_diff"],
                    "Lag Picco-Picco Med (h)": info["mean_peak_to_peak_h"],
                }
            )
        print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    events_dfs, cleaning_report = load_all_events(BASE_DIR)
    analysis = analyze_events(events_dfs)
    save_outputs(events_dfs, cleaning_report, analysis, BASE_DIR)
    print_report(cleaning_report, analysis)
    print("\nFile salvati: dati_puliti_lamone.csv, analisi_risultati.json")


if __name__ == "__main__":
    main()
