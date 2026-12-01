"""
propagazione_picchi.py
Motore di analisi storica Peak-to-Peak e propagazione sequenziale dei picchi di piena
da monte a valle lungo il bacino Lamone-Marzeno.

Caratteristiche:
- Analizza dinamicamente tutti i CSV storici Arpae-SIMC nella cartella (tramite
  `analisi_dati.load_all_events`) estraendo tutte le onde di piena principali
  (inclusi i doppi picchi, associando le onde corrispondenti in finestre causali
  ed escludendo i picchi troncati da blackout sensore).
- Calibra le relazioni Peak-to-Peak (ritardo medio Δt e relazione di livello
  regressione lineare stabilizzata + rapporto mediano) tra ogni stazione di monte
  e tutte le stazioni fisicamente a valle nel grafo idrografico Lamone-Marzeno.
- Aggiorna dinamicamente le stime (livello in metri e orario di arrivo) per tutte
  le stazioni a valle non ancora osservate, dando maggior peso alle stazioni
  osservate più vicine (più a valle) e storicamente più affidabili.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.signal import find_peaks

from analisi_dati import (
    BASE_DIR,
    compute_cross_correlation_lag,
    discover_arpae_csv_files,
    get_csv_signature,
    load_all_events,
)

PROPAGATION_CACHE_PATH = BASE_DIR / "propagazione_picchi.json"

# Ordine idrografico ufficiale da monte a valle (bacino Lamone-Marzeno)
BASIN_STATIONS_META: List[Tuple[str, str, str]] = [
    ("Marradi", "Monte Lamone", "Lamone"),
    ("Strada Casale", "Alto-Medio Lamone", "Lamone"),
    ("Modigliana", "Monte Marzeno", "Marzeno"),
    ("Sarna", "Medio Lamone", "Lamone"),
    ("Rivalta RA", "Basso Marzeno", "Marzeno"),
    ("Faenza", "Nodo confluenza Lamone", "Asta Principale"),
    ("Reda", "Pianura", "Asta Principale"),
    ("Pieve Cesato", "Pianura", "Asta Principale"),
    ("Mezzano", "Valle", "Asta Principale"),
]

ORDERED_STATIONS: List[str] = [m[0] for m in BASIN_STATIONS_META]
STATION_SECTOR: Dict[str, str] = {m[0]: m[1] for m in BASIN_STATIONS_META}
STATION_BRANCH: Dict[str, str] = {m[0]: m[2] for m in BASIN_STATIONS_META}
STATION_RANK: Dict[str, int] = {m[0]: i for i, m in enumerate(BASIN_STATIONS_META)}

# Grafo idrografico causale (stazione -> stazioni fisicamente a valle)
DOWNSTREAM_MAP: Dict[str, List[str]] = {
    "Marradi": ["Strada Casale", "Sarna", "Faenza", "Reda", "Pieve Cesato", "Mezzano"],
    "Strada Casale": ["Sarna", "Faenza", "Reda", "Pieve Cesato", "Mezzano"],
    "Modigliana": ["Rivalta RA", "Faenza", "Reda", "Pieve Cesato", "Mezzano"],
    "Sarna": ["Faenza", "Reda", "Pieve Cesato", "Mezzano"],
    "Rivalta RA": ["Faenza", "Reda", "Pieve Cesato", "Mezzano"],
    "Faenza": ["Reda", "Pieve Cesato", "Mezzano"],
    "Reda": ["Pieve Cesato", "Mezzano"],
    "Pieve Cesato": ["Mezzano"],
    "Mezzano": [],
}

# Tratti elementari adiacenti dell'albero idrografico Lamone-Marzeno (per tempi di propagazione additivi)
ELEMENTARY_REACHES: List[Tuple[str, str]] = [
    ("Marradi", "Strada Casale"),
    ("Strada Casale", "Sarna"),
    ("Sarna", "Faenza"),
    ("Modigliana", "Rivalta RA"),
    ("Rivalta RA", "Faenza"),
    ("Faenza", "Reda"),
    ("Reda", "Pieve Cesato"),
    ("Pieve Cesato", "Mezzano"),
]

# Mappa padre -> figlio unico sull'albero idrografico per decomporre ogni percorso u -> d in tratti elementari
_NEXT_HOP: Dict[str, str] = {u: v for u, v in ELEMENTARY_REACHES}
_REACH_INDEX: Dict[Tuple[str, str], int] = {edge: i for i, edge in enumerate(ELEMENTARY_REACHES)}


def _path_reach_indices(u: str, d: str) -> List[int]:
    """Restituisce gli indici dei tratti elementari lungo l'unico percorso causale u -> d."""
    idxs: List[int] = []
    cur = u
    visited = {cur}
    while cur != d:
        nxt = _NEXT_HOP.get(cur)
        if nxt is None or nxt in visited:
            return []
        idxs.append(_REACH_INDEX[(cur, nxt)])
        visited.add(nxt)
        cur = nxt
    return idxs


def _fit_additive_reach_lags(relations: Dict[str, Dict[str, dict]]) -> Dict[Tuple[str, str], int]:
    """
    Rende i tempi di propagazione strettamente additivi sull'intero albero Lamone-Marzeno
    risolvendo un problema NNLS pesato sugli 8 tratti elementari e arrotondando a passi di 5 min.
    """
    n_reaches = len(ELEMENTARY_REACHES)
    rows_A: List[np.ndarray] = []
    rows_b: List[float] = []

    for u in ORDERED_STATIONS:
        for d in DOWNSTREAM_MAP.get(u, []):
            rel = relations.get(u, {}).get(d)
            if not rel:
                continue
            p_idxs = _path_reach_indices(u, d)
            if not p_idxs:
                continue
            n_w = max(1, int(rel.get("n_waves", 1)))
            n_hops = len(p_idxs)
            # Privilegia i tratti diretti e le coppie con più onde osservate
            w_row = np.sqrt(float(n_w)) / (1.0 + 0.35 * (n_hops - 1))
            vec = np.zeros(n_reaches, dtype=float)
            vec[p_idxs] = w_row
            rows_A.append(vec)
            rows_b.append(w_row * float(rel["lag_minutes"]))

    if not rows_A:
        return {edge: 60 for edge in ELEMENTARY_REACHES}

    A_mat = np.vstack(rows_A)
    b_vec = np.array(rows_b, dtype=float)
    sol, _ = nnls(A_mat, b_vec)

    reach_mins: Dict[Tuple[str, str], int] = {}
    for idx, edge in enumerate(ELEMENTARY_REACHES):
        m_val = int(round(max(15.0, float(sol[idx])) / 5.0) * 5)
        reach_mins[edge] = m_val
    return reach_mins


# Finestre causali di ricerca del picco rispetto al picco di riferimento a Reda (ore: [min_offset, max_offset])
CAUSAL_WINDOW_REL_REDA_H: Dict[str, Tuple[float, float]] = {
    "Marradi": (-10.5, -2.5),
    "Strada Casale": (-9.5, -2.0),
    "Modigliana": (-9.5, -2.5),
    "Sarna": (-7.0, -0.5),
    "Rivalta RA": (-6.5, -1.0),
    "Faenza": (-3.0, -0.25),
    "Reda": (-0.5, 0.5),
    "Pieve Cesato": (0.5, 3.0),
    "Mezzano": (2.5, 9.5),
}


def _is_truncated_by_outage(series: pd.Series, peak_ts: pd.Timestamp) -> bool:
    """
    Rileva se un picco locale è in realtà l'ultimo valore prima di un blackout sensore
    (es. Modigliana 16:30 in Set 2024 o Mezzano 20:45 in Mar 2025), per non distorcere Δt.
    """
    if peak_ts not in series.index:
        return True
    after = series.loc[peak_ts + pd.Timedelta(minutes=15) : peak_ts + pd.Timedelta(hours=2)]
    if len(after) >= 4 and after.isna().mean() >= 0.75:
        return True
    return False


def extract_matched_waves(events_dfs: Dict[str, pd.DataFrame]) -> List[dict]:
    """
    Estrae tutte le onde di piena principali (inclusi eventuali doppi picchi) dai CSV storici,
    ancorandole ai colmi di Reda e associando in finestre causali il picco corrispondente
    di ogni stazione di monte e di valle.
    """
    waves: List[dict] = []

    for ev_name, df in events_dfs.items():
        if "Reda" not in df.columns or df["Reda"].dropna().empty:
            continue

        s_reda = df["Reda"].interpolate(limit=4)
        vals = s_reda.to_numpy(dtype=float)
        # Rileva tutte le onde significative su Reda (prominenza >= 1,2 m, distanza >= 6 ore)
        pks, _ = find_peaks(np.nan_to_num(vals, nan=-1.0), distance=24, prominence=1.2)
        gmax_idx = int(np.nanargmax(vals))
        peak_indices = sorted(set(pks.tolist() + [gmax_idx]))
        # Filtra picchi troppo vicini al massimo globale (< 5 ore)
        filtered_indices: List[int] = []
        for idx in peak_indices:
            if all(abs(idx - prev) >= 20 for prev in filtered_indices):
                filtered_indices.append(idx)
            else:
                # Mantieni il più alto tra i due vicini
                last = filtered_indices[-1]
                if vals[idx] > vals[last]:
                    filtered_indices[-1] = idx

        n_waves_ev = len(filtered_indices)
        for w_i, reda_idx in enumerate(filtered_indices, start=1):
            t_reda = df.index[reda_idx]
            wave_label = ev_name if n_waves_ev == 1 else f"{ev_name} (Onda {w_i})"
            is_main = (reda_idx == gmax_idx)

            wave_peaks: Dict[str, dict] = {}
            for st in ORDERED_STATIONS:
                if st not in df.columns:
                    continue
                s_st = df[st]
                w_min_h, w_max_h = CAUSAL_WINDOW_REL_REDA_H[st]
                t_start = t_reda + pd.Timedelta(hours=w_min_h)
                t_end = t_reda + pd.Timedelta(hours=w_max_h)
                sub = s_st.loc[t_start:t_end].dropna()
                if len(sub) < 4:
                    continue
                pk_ts = sub.idxmax()
                pk_val = float(sub.max())
                truncated = _is_truncated_by_outage(s_st, pk_ts)
                # Verifica che ci sia una vera crescita rispetto al minimo nella finestra (o vicinanze)
                wave_peaks[st] = {
                    "level_m": round(pk_val, 2),
                    "time_utc": pk_ts.strftime("%Y-%m-%d %H:%M"),
                    "truncated": bool(truncated),
                }

            waves.append(
                {
                    "evento": ev_name,
                    "onda": wave_label,
                    "principale": bool(is_main),
                    "peaks": wave_peaks,
                }
            )

    return waves


def build_propagation_model(
    events_dfs: Optional[Dict[str, pd.DataFrame]] = None,
    base_dir: Path = BASE_DIR,
) -> dict:
    """
    Costruisce e salva la matrice completa delle relazioni Peak-to-Peak (ritardo medio Δt
    e relazione di livello) per tutte le coppie causali (stazione monte -> stazione valle).
    """
    discovered = discover_arpae_csv_files(base_dir)
    csv_sig = get_csv_signature(base_dir)
    if events_dfs is None:
        events_dfs, _ = load_all_events(base_dir)

    waves = extract_matched_waves(events_dfs)

    # Calcola anche i lag di cross-correlazione pooled come fallback fisico robusto
    xcorr_lags: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for u in ORDERED_STATIONS:
        xcorr_lags[u] = {}
        for d in DOWNSTREAM_MAP[u]:
            u_list, d_list = [], []
            for df in events_dfs.values():
                if u in df.columns and d in df.columns:
                    sep = pd.Series([np.nan] * 60)
                    u_list.extend([df[u].reset_index(drop=True), sep])
                    d_list.extend([df[d].reset_index(drop=True), sep])
            if u_list:
                lag_h, r_val, _ = compute_cross_correlation_lag(
                    pd.concat(u_list, ignore_index=True),
                    pd.concat(d_list, ignore_index=True),
                    max_lag_hours=14.0,
                )
                if not np.isnan(lag_h) and lag_h > 0:
                    xcorr_lags[u][d] = (float(lag_h), max(0.0, float(r_val)))

    # Calibra le relazioni Peak-to-Peak per ogni coppia causale (u -> d)
    relations: Dict[str, Dict[str, dict]] = {}
    for u in ORDERED_STATIONS:
        relations[u] = {}
        for d in DOWNSTREAM_MAP[u]:
            dts_h: List[float] = []
            xs: List[float] = []
            ys: List[float] = []

            for w in waves:
                pu = w["peaks"].get(u)
                pd_pk = w["peaks"].get(d)
                if pu is None or pd_pk is None:
                    continue
                if pu["truncated"] or pd_pk["truncated"]:
                    continue
                tu = pd.Timestamp(pu["time_utc"])
                td = pd.Timestamp(pd_pk["time_utc"])
                dt_h = (td - tu).total_seconds() / 3600.0
                # Filtra solo propagazioni fisicamente causali (Δt > 0 e <= 14h)
                if 0.25 <= dt_h <= 14.0:
                    dts_h.append(dt_h)
                    xs.append(float(pu["level_m"]))
                    ys.append(float(pd_pk["level_m"]))

            xcorr_lag_h, xcorr_r = xcorr_lags.get(u, {}).get(d, (2.0, 0.70))

            if len(dts_h) >= 2:
                # Ritardo medio robusto (blend 60% mediana + 40% media per stabilità su pochi eventi)
                lag_med = float(np.median(dts_h))
                lag_mean = float(np.mean(dts_h))
                lag_h = round(0.60 * lag_med + 0.40 * lag_mean, 2)
                lag_std_h = round(float(np.std(dts_h)), 2)
            elif len(dts_h) == 1:
                lag_h = round(0.5 * dts_h[0] + 0.5 * xcorr_lag_h, 2)
                lag_std_h = 0.75
            else:
                lag_h = round(xcorr_lag_h, 2)
                lag_std_h = 1.0

            # Relazione di livello: regressione lineare positiva stabilizzata + rapporto mediano
            if len(xs) >= 2:
                x_arr = np.array(xs, dtype=float)
                y_arr = np.array(ys, dtype=float)
                ratio_med = float(np.median(y_arr / np.maximum(x_arr, 0.1)))

                if np.std(x_arr) > 0.12:
                    # Ridge lieve centrata per evitare pendenze negative o instabili
                    xm, ym = float(np.mean(x_arr)), float(np.mean(y_arr))
                    sxx = float(np.sum((x_arr - xm) ** 2))
                    sxy = float(np.sum((x_arr - xm) * (y_arr - ym)))
                    slope_ols = sxy / (sxx + 0.15)
                    if slope_ols <= 0.15:
                        slope = ratio_med
                        intercept = 0.0
                        w_ols = 0.0
                    else:
                        slope = float(slope_ols)
                        intercept = float(ym - slope * xm)
                        # Blend con modello proporzionale: se correlazione forte e >=4 onde, privilegia regressione lineare
                        w_ols = min(0.95, 0.55 + 0.08 * len(xs))
                    corr = float(np.corrcoef(x_arr, y_arr)[0, 1]) if np.std(y_arr) > 1e-6 else xcorr_r
                    r_val = max(0.0, corr) if not np.isnan(corr) else xcorr_r
                    if r_val < 0.75:
                        w_ols = min(w_ols, 0.65)
                else:
                    slope, intercept, w_ols, r_val = ratio_med, 0.0, 0.0, xcorr_r
            elif len(xs) == 1:
                ratio_med = float(ys[0] / max(xs[0], 0.1))
                slope, intercept, w_ols, r_val = ratio_med, 0.0, 0.0, xcorr_r
            else:
                ratio_med, slope, intercept, w_ols, r_val = 1.0, 1.0, 0.0, 0.0, xcorr_r

            # Calcola errore medio storico su questa coppia
            if len(xs) >= 2:
                preds = [
                    max(0.0, w_ols * (intercept + slope * xv) + (1.0 - w_ols) * (ratio_med * xv))
                    for xv in xs
                ]
                mae_m = round(float(np.mean(np.abs(np.array(preds) - np.array(ys)))), 2)
            else:
                mae_m = 0.50

            relations[u][d] = {
                "n_waves": len(xs),
                "lag_hours": round(lag_h, 2),
                "lag_minutes": int(round(lag_h * 60)),
                "lag_std_hours": lag_std_h,
                "slope": round(slope, 4),
                "intercept": round(intercept, 4),
                "ratio_median": round(ratio_med, 4),
                "w_ols": round(w_ols, 3),
                "corr": round(max(r_val, 0.35 * xcorr_r), 3),
                "mae_m": mae_m,
            }

    # Rende tutti i tempi di propagazione strettamente additivi lungo i rami Lamone e Marzeno
    reach_lag_mins = _fit_additive_reach_lags(relations)
    for u in ORDERED_STATIONS:
        for d in DOWNSTREAM_MAP.get(u, []):
            p_idxs = _path_reach_indices(u, d)
            if p_idxs and d in relations.get(u, {}):
                total_min = sum(reach_lag_mins[ELEMENTARY_REACHES[i]] for i in p_idxs)
                relations[u][d]["lag_minutes"] = int(total_min)
                relations[u][d]["lag_hours"] = round(total_min / 60.0, 2)

    # Picchi principali storici per evento (per visualizzazione riepilogativa)
    main_peaks_by_event: Dict[str, Dict[str, dict]] = {}
    for w in waves:
        if w["principale"]:
            main_peaks_by_event[w["evento"]] = w["peaks"]

    payload = {
        "schema_version": 2,
        "csv_signature": csv_sig,
        "event_files": [p.name for p in discovered],
        "event_names": list(events_dfs.keys()),
        "n_events": len(events_dfs),
        "n_waves_matched": len(waves),
        "stations_order": ORDERED_STATIONS,
        "reach_lag_minutes": {f"{u} -> {v}": m for (u, v), m in reach_lag_mins.items()},
        "waves": waves,
        "main_peaks_by_event": main_peaks_by_event,
        "relations": relations,
    }

    try:
        with open(base_dir / PROPAGATION_CACHE_PATH.name, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
    except OSError:
        pass

    return payload


def load_propagation_model(
    base_dir: Path = BASE_DIR,
    events_dfs: Optional[Dict[str, pd.DataFrame]] = None,
    csv_signature: Optional[str] = None,
) -> dict:
    """Carica il modello di propagazione Peak-to-Peak, rigenerandolo se i CSV sono cambiati."""
    current_sig = csv_signature if csv_signature is not None else get_csv_signature(base_dir)
    cache_path = base_dir / PROPAGATION_CACHE_PATH.name
    if cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if data.get("schema_version", 0) >= 2 and data.get("csv_signature") == current_sig:
                return data
        except Exception:
            pass
    return build_propagation_model(events_dfs=events_dfs, base_dir=base_dir)


def parse_peak_time_input(raw_str: str, ref_date: Optional[pd.Timestamp] = None) -> Tuple[Optional[pd.Timestamp], bool]:
    """
    Interpreta un orario inserito dall'utente nei formati:
    - 'GG/MM HH:MM' (es. '25/12 15:15')
    - 'GG/MM/AAAA HH:MM' o 'AAAA-MM-GG HH:MM'
    - solo 'HH:MM' (es. '15:15', associato alla data odierna o di riferimento)
    Restituisce (Timestamp, is_invalid_non_empty).
    """
    if raw_str is None:
        return None, False
    s = str(raw_str).strip()
    if s == "" or s.lower() in ("none", "nan", "-", "—"):
        return None, False

    base_day = (ref_date or pd.Timestamp.now()).normalize()

    # Solo HH:MM o H:MM
    m_hm = re.fullmatch(r"(\d{1,2})[:.](\d{2})", s)
    if m_hm:
        hh, mm = int(m_hm.group(1)), int(m_hm.group(2))
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return base_day + pd.Timedelta(hours=hh, minutes=mm), False
        return None, True

    # GG/MM HH:MM (senza anno -> usa anno corrente)
    m_dm = re.fullmatch(r"(\d{1,2})[/\-](\d{1,2})\s+(\d{1,2})[:.](\d{2})", s)
    if m_dm:
        dd, mo, hh, mm = int(m_dm.group(1)), int(m_dm.group(2)), int(m_dm.group(3)), int(m_dm.group(4))
        try:
            return pd.Timestamp(year=base_day.year, month=mo, day=dd, hour=hh, minute=mm), False
        except ValueError:
            return None, True

    # Formati completi con anno
    ts = pd.to_datetime(s, dayfirst=True, errors="coerce")
    if pd.isna(ts):
        ts = pd.to_datetime(s, errors="coerce")
    if pd.isna(ts):
        return None, True
    return pd.Timestamp(ts), False


def _predict_pair_level(rel: dict, level_u: float) -> float:
    w_ols = float(rel["w_ols"])
    y_ols = float(rel["intercept"]) + float(rel["slope"]) * level_u
    y_rat = float(rel["ratio_median"]) * level_u
    return max(0.0, w_ols * y_ols + (1.0 - w_ols) * y_rat)


def propagate_peaks(
    prop_model: dict,
    observed_inputs: Dict[str, dict],
) -> List[dict]:
    """
    Propaga dinamicamente i picchi osservati (livello e/o orario) verso tutte le
    stazioni a valle non ancora compilate, dando maggior peso alle stazioni osservate
    più vicine (più a valle) e con correlazione storica più alta.

    `observed_inputs`: {stazione: {"level_m": Optional[float], "time": Optional[pd.Timestamp]}}
    """
    relations = prop_model["relations"]
    results: List[dict] = []

    for st in ORDERED_STATIONS:
        obs = observed_inputs.get(st, {})
        obs_lvl = obs.get("level_m")
        obs_time = obs.get("time")

        has_obs_lvl = obs_lvl is not None
        has_obs_time = obs_time is not None

        if has_obs_lvl or has_obs_time:
            # Se manca solo uno tra livello o orario, prova comunque a stimare il campo mancante da monte
            est_lvl, est_time, drivers, avg_dt_min, rel_meta = _estimate_station_from_upstream(
                st, observed_inputs, relations
            )
            final_lvl = float(obs_lvl) if has_obs_lvl else est_lvl
            final_time = obs_time if has_obs_time else est_time
            if has_obs_lvl and has_obs_time:
                stato = "Osservato"
                note_guida = "Dato inserito dall'utente"
                eff_meta = {"eff_lag_hours": 0.0, "eff_corr": 1.0, "eff_mae_m": 0.05}
            elif has_obs_lvl:
                stato = "Osservato (livello)"
                note_guida = f"Orario stimato da {drivers}" if drivers else "Solo livello osservato"
                eff_meta = {"eff_lag_hours": 0.0, "eff_corr": 1.0, "eff_mae_m": 0.05}
            else:
                stato = "Osservato (orario)"
                note_guida = f"Livello stimato da {drivers}" if drivers else "Solo orario osservato"
                eff_meta = rel_meta
        else:
            final_lvl, final_time, drivers, avg_dt_min, rel_meta = _estimate_station_from_upstream(
                st, observed_inputs, relations
            )
            eff_meta = rel_meta
            if final_lvl is not None or final_time is not None:
                stato = "Stimato"
                note_guida = drivers
            else:
                stato = "In attesa"
                note_guida = "Nessun picco a monte inserito"

        results.append(
            {
                "stazione": st,
                "settore": STATION_SECTOR[st],
                "ramo": STATION_BRANCH[st],
                "stato": stato,
                "livello_m": None if final_lvl is None else round(float(final_lvl), 2),
                "orario": final_time,
                "delta_t_min": avg_dt_min if stato != "Osservato" else None,
                "stazioni_guida": note_guida,
                "eff_lag_hours": eff_meta.get("eff_lag_hours"),
                "eff_corr": eff_meta.get("eff_corr"),
                "eff_mae_m": eff_meta.get("eff_mae_m"),
            }
        )

    return results


def _estimate_station_from_upstream(
    target_st: str,
    observed_inputs: Dict[str, dict],
    relations: Dict[str, Dict[str, dict]],
) -> Tuple[Optional[float], Optional[pd.Timestamp], str, Optional[int], dict]:
    """
    Calcola la stima pesata di livello e orario per `target_st` da tutte le stazioni
    osservate a monte, privilegiando le stazioni più vicine (più a valle).
    Restituisce anche i metadati di affidabilità pesata (lag medio, correlazione, MAE)
    per calcolare il peso automatico nella fusione con il modello locale.
    """
    lvl_preds: List[Tuple[float, float, str, float, float, float]] = []
    time_preds: List[Tuple[pd.Timestamp, float, str, int]] = []

    rank_d = STATION_RANK[target_st]
    for u in ORDERED_STATIONS:
        if target_st not in DOWNSTREAM_MAP.get(u, []):
            continue
        obs_u = observed_inputs.get(u)
        if not obs_u:
            continue
        rel = relations.get(u, {}).get(target_st)
        if not rel:
            continue

        rank_u = STATION_RANK[u]
        step_dist = max(1, rank_d - rank_u)
        lag_h = max(0.25, float(rel["lag_hours"]))
        corr = max(0.35, float(rel["corr"]))
        mae_m = max(0.05, float(rel.get("mae_m", 0.35)))

        # Peso fortemente decrescente con la distanza idrografica e temporale:
        # le stazioni osservate più a valle (più vicine) dominano la stima!
        w_prox = float(np.exp(-lag_h / 2.2)) * (1.0 / (step_dist ** 1.35))
        w_total = w_prox * (corr ** 2)

        if obs_u.get("level_m") is not None:
            y_hat = _predict_pair_level(rel, float(obs_u["level_m"]))
            lvl_preds.append((y_hat, w_total, u, lag_h, corr, mae_m))

        if obs_u.get("time") is not None:
            t_u: pd.Timestamp = obs_u["time"]
            t_hat = t_u + pd.Timedelta(minutes=int(rel["lag_minutes"]))
            # Usa timestamp naive in secondi (evita shift UTC/CET locale)
            time_preds.append((t_hat, w_total, u, int(rel["lag_minutes"])))

    est_lvl: Optional[float] = None
    est_time: Optional[pd.Timestamp] = None
    avg_dt_min: Optional[int] = None
    driver_weights: Dict[str, float] = {}
    rel_meta: dict = {"eff_lag_hours": None, "eff_corr": None, "eff_mae_m": None}

    if lvl_preds:
        w_sum = sum(w for _, w, _, _, _, _ in lvl_preds)
        est_lvl = sum(y * w for y, w, _, _, _, _ in lvl_preds) / w_sum
        rel_meta = {
            "eff_lag_hours": round(sum(lh * w for _, w, _, lh, _, _ in lvl_preds) / w_sum, 2),
            "eff_corr": round(sum(cr * w for _, w, _, _, cr, _ in lvl_preds) / w_sum, 3),
            "eff_mae_m": round(sum(mm * w for _, w, _, _, _, mm in lvl_preds) / w_sum, 2),
        }
        for _, w, u_name, _, _, _ in lvl_preds:
            driver_weights[u_name] = driver_weights.get(u_name, 0.0) + w / w_sum

    if time_preds:
        w_sum_t = sum(w for _, w, _, _ in time_preds)
        ref_t = time_preds[0][0]
        avg_offset_s = sum(((ts - ref_t).total_seconds()) * w for ts, w, _, _ in time_preds) / w_sum_t
        est_time = (ref_t + pd.Timedelta(seconds=avg_offset_s)).round("5min")
        avg_dt_min = int(round(sum(lm * w for _, w, _, lm in time_preds) / w_sum_t))
        if not driver_weights:
            for _, w, u_name, _ in time_preds:
                driver_weights[u_name] = driver_weights.get(u_name, 0.0) + w / w_sum_t

    if driver_weights:
        top_drivers = sorted(driver_weights.items(), key=lambda kv: kv[1], reverse=True)
        drivers_str = ", ".join(f"{name} ({int(round(100 * w))}%)" for name, w in top_drivers[:3])
    else:
        drivers_str = ""

    return est_lvl, est_time, drivers_str, avg_dt_min, rel_meta


def main() -> None:
    model = build_propagation_model(base_dir=BASE_DIR)
    print("=" * 92)
    print(f"ANALISI PEAK-TO-PEAK BACINO LAMONE-MARZENO ({model['n_events']} CSV, {model['n_waves_matched']} onde abbinate)")
    print("=" * 92)
    print("\n--- ONDE DI PIENA ABBINATE ---")
    for w in model["waves"]:
        pks_str = " | ".join(
            f"{st}:{w['peaks'][st]['level_m']:.2f}m@{w['peaks'][st]['time_utc'][11:]}"
            + ("*" if w["peaks"][st]["truncated"] else "")
            for st in ORDERED_STATIONS
            if st in w["peaks"]
        )
        print(f"  {w['onda']:28s}: {pks_str}")

    print("\n--- RELAZIONI PRINCIPALI MONTE -> VALLE (Δt medio e correlazione) ---")
    key_pairs = [
        ("Marradi", "Strada Casale"),
        ("Marradi", "Faenza"),
        ("Modigliana", "Rivalta RA"),
        ("Modigliana", "Faenza"),
        ("Modigliana", "Reda"),
        ("Sarna", "Faenza"),
        ("Rivalta RA", "Faenza"),
        ("Rivalta RA", "Reda"),
        ("Faenza", "Reda"),
        ("Faenza", "Pieve Cesato"),
        ("Reda", "Pieve Cesato"),
        ("Pieve Cesato", "Mezzano"),
    ]
    for u, d in key_pairs:
        r = model["relations"][u][d]
        print(
            f"  {u:14s} -> {d:14s} | Δt={r['lag_hours']:4.2f}h ({r['lag_minutes']:3d} min) | "
            f"r={r['corr']:.3f} | ratio={r['ratio_median']:.2f} | slope={r['slope']:.2f} (n={r['n_waves']}, MAE={r['mae_m']:.2f}m)"
        )

    # Test rapido propagazione sequenziale (simulazione Dicembre 2025)
    print("\n--- TEST PROPAGAZIONE SEQUENZIALE (Simulazione Dicembre 2025) ---")
    obs1 = {"Modigliana": {"level_m": 1.72, "time": pd.Timestamp("2025-12-25 15:15")}}
    res1 = propagate_peaks(model, obs1)
    print("  Step 1 (solo Modigliana 1.72m @ 15:15):")
    for r in res1:
        if r["stazione"] in ("Rivalta RA", "Faenza", "Reda", "Pieve Cesato", "Mezzano"):
            t_s = r["orario"].strftime("%H:%M") if r["orario"] else "--"
            print(f"    {r['stazione']:14s}: {r['livello_m']:.2f}m @ {t_s} [{r['stato']} — {r['stazioni_guida']}]")

    obs2 = dict(obs1)
    obs2["Rivalta RA"] = {"level_m": 5.19, "time": pd.Timestamp("2025-12-25 17:30")}
    obs2["Faenza"] = {"level_m": 5.18, "time": pd.Timestamp("2025-12-25 19:15")}
    res2 = propagate_peaks(model, obs2)
    print("  Step 2 (+ Rivalta RA 5.19m @ 17:30 + Faenza 5.18m @ 19:15):")
    for r in res2:
        if r["stazione"] in ("Reda", "Pieve Cesato", "Mezzano"):
            t_s = r["orario"].strftime("%H:%M") if r["orario"] else "--"
            print(f"    {r['stazione']:14s}: {r['livello_m']:.2f}m @ {t_s} [{r['stato']} — {r['stazioni_guida']}]")


if __name__ == "__main__":
    main()
