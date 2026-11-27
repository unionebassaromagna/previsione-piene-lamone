"""
app.py
Web App locale Streamlit per il monitoraggio e la previsione delle piene sul fiume Lamone:
- Layout pulito a tutta larghezza (senza barra laterale st.sidebar).
- Scheda 1 (Pagina Iniziale): '🌊 Propagazione Picchi (Monte → Valle)'
  Propagazione sequenziale dinamica dei picchi osservati da monte a valle lungo
  il bacino Lamone-Marzeno con orari precompilati (+90 min per stazione a partire
  dall'ora corrente arrotondata a :00) e attivazione del calcolo solo sulle righe
  con valore numerico di livello inserito. Salva in st.session_state i picchi
  stimati per Reda e Pieve Cesato.
- Scheda 2: '📈 Previsione Curva Singolo Idrometro'
  Previsione univariata a 6 ore (24 passi da 15 minuti) per Reda o Pieve Cesato
  con persistenza separata in st.session_state ('df_reda', 'df_pieve'), controlli
  integrati sopra la tabella, e raccordo fluido opzionale (st.toggle attivo di
  default) con il picco stimato dalla Scheda 1 (Target da Propagazione Monte-Valle).
- Scheda 3: '🧪 Calibrazione Modello (CSV Storici)'
  Diagnostica in sola lettura della calibrazione univariata e Peak-to-Peak.
"""

from __future__ import annotations

import hmac
from typing import Dict, List, Optional, Tuple

import streamlit as st

MIN_VALID_POINTS = 4
PROP_COL_TIME = "Orario Picco Osservato"
PROP_COL_LEVEL = "Valore Picco Osservato (m)"
SINGLE_STATIONS: List[str] = ["Reda", "Pieve Cesato", "Mezzano"]
STATION_STATE_SLUG: Dict[str, str] = {
    "Reda": "reda",
    "Pieve Cesato": "pieve",
    "Mezzano": "mezzano",
}

# ---------------------------------------------------------------------------
# Configurazione pagina & stile (senza Sidebar)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Previsione Piene Lamone — Propagazione & Singolo Idrometro",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.25rem; padding-bottom: 2rem; }
    section[data-testid="stSidebar"], div[data-testid="collapsedControl"] {
        display: none !important;
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
        gap: 0.75rem;
        margin-bottom: 0.85rem;
        align-items: stretch;
    }
    .kpi-grid.five-cols {
        grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    }
    .kpi-grid.two-by-two {
        grid-template-columns: repeat(2, minmax(0, 1fr));
        margin-bottom: 0.25rem;
    }
    .kpi-card {
        background: linear-gradient(135deg, #f8fafc 0%, #eef4fa 100%);
        border: 1px solid #d5e2f0;
        border-left: 5px solid #1d4ed8;
        border-radius: 10px;
        padding: 0.9rem 1.05rem;
        box-sizing: border-box;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        gap: 0.35rem;
    }
    .kpi-card.peak {
        background: linear-gradient(135deg, #fff7ed 0%, #ffedd5 100%);
        border-color: #fdba74;
        border-left-color: #dc2626;
    }
    .kpi-card.time {
        background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
        border-color: #86efac;
        border-left-color: #15803d;
    }
    .kpi-card.est {
        background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
        border-color: #fcd34d;
        border-left-color: #d97706;
    }
    .kpi-card.coupled {
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        border-color: #6ee7b7;
        border-left-color: #059669;
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #475569;
    }
    .kpi-value {
        font-size: 1.48rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.15;
        white-space: nowrap;
    }
    .kpi-sub {
        font-size: 0.81rem;
        color: #334155;
        line-height: 1.35;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Protezione con password (st.secrets con fallback locale + st.stop())
# ---------------------------------------------------------------------------
DEFAULT_LOCAL_PASSWORD = "lamone2025"


def _get_app_password() -> Tuple[str, bool]:
    """
    Recupera APP_PASSWORD da st.secrets (Streamlit Community Cloud o .streamlit/secrets.toml).
    Se secrets.toml non esiste o la chiave non è impostata, usa la password locale temporanea.
    Restituisce (password, configured_in_secrets).
    """
    try:
        secret_val = st.secrets["APP_PASSWORD"]
        if secret_val is not None and str(secret_val).strip() != "":
            return str(secret_val), True
    except Exception:
        pass
    return DEFAULT_LOCAL_PASSWORD, False


def require_authentication() -> None:
    """
    Mostra una schermata di login centrata e blocca l'esecuzione del resto dell'app
    tramite st.stop() finché la password corretta non viene inserita.
    """
    if st.session_state.get("authenticated", False):
        return

    expected_pwd, from_secrets = _get_app_password()

    st.markdown("<div style='height: 3.5rem;'></div>", unsafe_allow_html=True)
    _, col_center, _ = st.columns([1.2, 1.6, 1.2])
    with col_center:
        with st.container(border=True):
            st.markdown("### 🌊 Accesso Riservato")
            st.caption(
                "Monitoraggio e Previsione Piene — Bacino Lamone–Marzeno. "
                "Inserisci le credenziali per accedere ai modelli e ai grafici."
            )
            with st.form("login_form", clear_on_submit=False):
                pwd_input = st.text_input(
                    "Inserisci la password di accesso",
                    type="password",
                    placeholder="Password...",
                )
                submitted = st.form_submit_button(
                    "Accedi",
                    type="primary",
                    width="stretch",
                )

            if submitted:
                if hmac.compare_digest(pwd_input, expected_pwd):
                    st.session_state["authenticated"] = True
                    st.rerun()
                else:
                    st.error("Password non corretta. Riprova.")

            if not from_secrets:
                st.caption(
                    "ℹ️ Modalità test locale attiva (`st.secrets['APP_PASSWORD']` non configurata)."
                )

    st.stop()


# Verifica autenticazione PRIMA di importare librerie pesanti o caricare dati/grafici
require_authentication()

# ---------------------------------------------------------------------------
# Lazy Loading: librerie scientifiche e moduli di calcolo caricati SOLO dopo il login
# ---------------------------------------------------------------------------
import inspect
import json
import re
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from analisi_dati import (
    BASE_DIR,
    discover_arpae_csv_files,
    get_csv_signature,
    load_all_events,
)
from modello_predittivo import (
    BAND_HALFWIDTH_BY_H,
    METRICS_PATH,
    MODEL_PATH,
    compute_auto_upstream_weight,
    load_model_bundle,
    predict_univariate_6h,
)
from propagazione_picchi import (
    BASIN_STATIONS_META,
    ORDERED_STATIONS,
    PROPAGATION_CACHE_PATH,
    load_propagation_model,
    parse_peak_time_input,
    propagate_peaks,
)

TZ_UTC = ZoneInfo("UTC")
TZ_ROME = ZoneInfo("Europe/Rome")


# ---------------------------------------------------------------------------
# Utilità di formattazione italiana e parsing numerico robusto
# ---------------------------------------------------------------------------
def fmt_it(val: Optional[float], decimals: int = 2, signed: bool = False) -> str:
    """Formatta un numero in formato italiano usando la virgola come separatore decimale."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}"
    return fmt.format(float(val)).replace(".", ",")


def fmt_dt_duration(minutes: Optional[int]) -> str:
    if minutes is None:
        return "—"
    h, m = divmod(max(0, int(minutes)), 60)
    if h == 0:
        return f"+{m} min"
    if m == 0:
        return f"+{h} h"
    return f"+{h} h {m:02d} min"


def parse_single_level_value(raw_val) -> Tuple[Optional[float], bool]:
    """
    Pulisce e converte un singolo valore testuale o numerico in float:
    - Rimuove spazi superflui ed eventuale unità 'm' finale
    - Sostituisce automaticamente ',' con '.'
    - Restituisce (valore_float, is_invalid_non_empty)
    """
    if raw_val is None:
        return None, False
    if isinstance(raw_val, (int, float, np.number)):
        if np.isnan(raw_val):
            return None, False
        v = float(raw_val)
        return (v, False) if (0.0 <= v <= 20.0) else (None, True)

    s = str(raw_val).strip()
    if s == "" or s.lower() in ("none", "nan", "null", "-", "—"):
        return None, False

    s_clean = re.sub(r"\s+", "", s).rstrip("mM").replace(",", ".")
    try:
        v = float(s_clean)
        if np.isnan(v) or v < 0.0 or v > 20.0:
            return None, True
        return v, False
    except ValueError:
        return None, True


# ---------------------------------------------------------------------------
# Caching totale dei dati CSV (@st.cache_data) e dei modelli/parametri (@st.cache_resource)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_csv_catalog_cached() -> Tuple[str, List[str]]:
    """Scansiona i CSV storici Arpae-SIMC una sola volta all'avvio del server."""
    files = discover_arpae_csv_files(BASE_DIR)
    csv_sig = get_csv_signature(BASE_DIR)
    return csv_sig, [p.name for p in files]


@st.cache_data(show_spinner="Lettura e pulizia CSV storici Arpae-SIMC...")
def load_and_clean_csv_events_cached(
    csv_signature: str,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Dict[str, dict]]]:
    """
    Legge dal disco e pulisce tutti i file .csv storici UNA SOLA VOLTA
    (restano in cache tra tutti i clic/interazioni finché non si svuota la cache).
    """
    _ = csv_signature
    return load_all_events(BASE_DIR)


@st.cache_resource(show_spinner="Caricamento e calibrazione modelli sui CSV storici...")
def get_calibrated_app_resources(csv_signature: str) -> dict:
    """
    Addestra/calibra o carica in RAM condivisa tra tutti gli utenti:
    - Modelli di regressione univariati (Reda, Pieve Cesato, Mezzano)
    - Parametri storici Peak-to-Peak (lag time Δt, rapporti di picco, correlazioni)
    - Tabelle pre-formattate in sola lettura per Scheda 1 (matrice) e Scheda 3 (calibrazione)
    """
    # Controlla se occorre leggere/pulire i CSV (solo se i file di cache su disco mancano o sono cambiati)
    need_csv_load = (not MODEL_PATH.exists()) or (not PROPAGATION_CACHE_PATH.exists())
    if not need_csv_load:
        try:
            prop_disk = json.loads(PROPAGATION_CACHE_PATH.read_text(encoding="utf-8"))
            if prop_disk.get("csv_signature") != csv_signature:
                need_csv_load = True
        except Exception:
            need_csv_load = True

    events_dfs = None
    cleaning_report = None
    if need_csv_load:
        events_dfs, cleaning_report = load_and_clean_csv_events_cached(csv_signature)

    def _call_compat(fn, *args, **optional_kwargs):
        """Passa solo i keyword argument supportati dalla firma di `fn` (evita TypeError tra versioni)."""
        sig_params = inspect.signature(fn).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
        filtered_kw = (
            optional_kwargs
            if has_var_kw
            else {k: v for k, v in optional_kwargs.items() if k in sig_params}
        )
        return fn(*args, **filtered_kw)

    bundle = _call_compat(
        load_model_bundle,
        MODEL_PATH,
        BASE_DIR,
        events_dfs=events_dfs,
        cleaning_report=cleaning_report,
        csv_signature=csv_signature,
    )
    prop_model = _call_compat(
        load_propagation_model,
        BASE_DIR,
        events_dfs=events_dfs,
        csv_signature=csv_signature,
    )

    metrics_data = bundle.get("metrics_report") or (
        json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        if METRICS_PATH.exists()
        else {}
    )
    analysis_path = BASE_DIR / "analisi_risultati.json"
    peaks_summary = bundle.get("peaks_summary") or (
        json.loads(analysis_path.read_text(encoding="utf-8")).get("peaks_summary", {})
        if analysis_path.exists()
        else {}
    )

    # Pre-costruisce una sola volta i DataFrame statici di diagnostica (zero lavoro sui rerun)
    key_pairs = [
        ("Marradi", "Strada Casale"),
        ("Marradi", "Faenza"),
        ("Strada Casale", "Faenza"),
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
    rels = prop_model.get("relations", {})
    rel_rows = []
    for u, d in key_pairs:
        r_info = rels.get(u, {}).get(d)
        if r_info:
            rel_rows.append(
                {
                    "Monte": u,
                    "Valle": d,
                    "Ritardo Medio Δt": fmt_dt_duration(r_info["lag_minutes"]),
                    "Δt (ore)": fmt_it(r_info["lag_hours"]),
                    "Correlazione (r)": fmt_it(r_info["corr"], decimals=3),
                    "Rapporto Mediano": fmt_it(r_info["ratio_median"]),
                    "MAE Storico (m)": fmt_it(r_info["mae_m"]),
                    "Onde usate": r_info["n_waves"],
                }
            )
    rel_df = pd.DataFrame(rel_rows)

    wave_rows = []
    for w in prop_model.get("waves", []):
        row = {"Onda / Evento": w["onda"]}
        for st_name in ORDERED_STATIONS:
            pk = w["peaks"].get(st_name)
            if pk:
                t_hhmm = pk["time_utc"][11:]
                flag = " *" if pk.get("truncated") else ""
                row[st_name] = f"{fmt_it(pk['level_m'])} m ({t_hhmm}){flag}"
            else:
                row[st_name] = "—"
        wave_rows.append(row)
    wave_df = pd.DataFrame(wave_rows)

    calib_tables: Dict[str, pd.DataFrame] = {}
    for st_name in SINGLE_STATIONS:
        m_st = metrics_data.get(st_name)
        rows = m_st.get("calibration_tests", []) if m_st else []
        if rows:
            calib_tables[st_name] = pd.DataFrame(
                [
                    {
                        "Evento": r["evento"],
                        "Finestra": r["finestra"],
                        "Picco Reale (m)": fmt_it(r["picco_reale_m"]),
                        "Picco Previsto (m)": fmt_it(r["picco_previsto_m"]),
                        "Errore (cm)": f"{r['errore_cm']:+d} cm",
                        "Parabola Semplice (m)": fmt_it(r["parabola_semplice_m"]),
                        "Correzione Picco": f"{fmt_it(r['delta_vs_parabola_m'], signed=True)} m",
                        "Correzione Ritardo": f"{r['ritardo_vs_parabola_min']:+d} min",
                        "Banda (m)": f"{fmt_it(r['banda_min_m'])} – {fmt_it(r['banda_max_m'])}",
                    }
                    for r in rows
                ]
            )

    return {
        "bundle": bundle,
        "prop_model": prop_model,
        "metrics_data": metrics_data,
        "peaks_summary": peaks_summary,
        "loaded_event_names": bundle.get("event_names", list(peaks_summary.keys())),
        "rel_df": rel_df,
        "wave_df": wave_df,
        "calib_tables": calib_tables,
    }


def format_lead_time(minutes: int) -> str:
    h, m = divmod(max(0, int(minutes)), 60)
    if h == 0:
        return f"tra {m} min"
    if m == 0:
        return f"tra {h} h"
    return f"tra {h} h {m:02d} min"


def format_peak_time(ts: pd.Timestamp, input_is_utc: bool) -> Tuple[str, str]:
    if not input_is_utc:
        return ts.strftime("%H:%M"), f"Data: <b>{ts.strftime('%d/%m/%Y')}</b>"
    ts_utc = ts.to_pydatetime().replace(tzinfo=TZ_UTC)
    ts_loc = ts_utc.astimezone(TZ_ROME)
    tz_abbr = ts_loc.tzname() or "LOC"
    return (
        f"{ts.strftime('%H:%M')} UTC",
        f"Locale ({tz_abbr}): <b>{ts_loc.strftime('%H:%M')}</b> ({ts_loc.strftime('%d/%m/%Y')})",
    )


# ---------------------------------------------------------------------------
# Funzioni Scheda 1 — Propagazione Picchi (Monte -> Valle)
# ---------------------------------------------------------------------------
STATION_RIVER: Dict[str, str] = {
    m[0]: ("Marzeno" if m[2] == "Marzeno" else "Lamone")
    for m in BASIN_STATIONS_META
}
# Soglie idrometriche ufficiali Arpae Emilia-Romagna [Soglia 1, Soglia 2, Soglia 3] in metri
ARPAE_ALERT_THRESHOLDS: Dict[str, Tuple[float, float, float]] = {
    "Marradi": (1.00, 1.40, 2.00),
    "Strada Casale": (1.00, 1.40, 2.00),
    "Sarna": (2.00, 3.50, 4.50),
    "Modigliana": (0.70, 1.00, 2.00),
    "Rivalta RA": (2.50, 4.00, 5.00),
    "Faenza": (3.50, 4.50, 6.00),
    "Reda": (5.00, 7.00, 9.00),
    "Pieve Cesato": (4.50, 6.50, 8.00),
    "Mezzano": (4.50, 6.00, 7.50),
}
_LAMONE_UPSTREAM_CHAIN: List[str] = ["Sarna", "Strada Casale", "Marradi"]
_MARZENO_UPSTREAM_CHAIN: List[str] = ["Rivalta RA", "Modigliana"]


def format_threshold_status(station: str, level_m: Optional[float]) -> str:
    """
    Calcola stato e scarto rispetto alle soglie idrometriche ufficiali Arpae:
    - < Soglia 1: 🟢 -X,XX m da Soglia 1
    - [Soglia 1, Soglia 2): 🟡 +X,XX m (Soglia 1)
    - [Soglia 2, Soglia 3): 🟠 +X,XX m (Soglia 2)
    - >= Soglia 3: 🔴 +X,XX m (Soglia 3)
    """
    if level_m is None or station not in ARPAE_ALERT_THRESHOLDS:
        return "—"
    s1, s2, s3 = ARPAE_ALERT_THRESHOLDS[station]
    lvl = float(level_m)
    if lvl < s1:
        diff = lvl - s1
        if abs(diff) < 0.005:
            return "🟢 Sotto Soglia 1"
        return f"🟢 {fmt_it(diff, signed=True)} m da Soglia 1"
    if lvl < s2:
        return f"🟡 {fmt_it(lvl - s1, signed=True)} m (Soglia 1)"
    if lvl < s3:
        return f"🟠 {fmt_it(lvl - s2, signed=True)} m (Soglia 2)"
    return f"🔴 {fmt_it(lvl - s3, signed=True)} m (Soglia 3)"


def fmt_signed_dt_duration(minutes: Optional[int]) -> str:
    """Formatta una differenza temporale osservata in minuti con segno (+ / -)."""
    if minutes is None:
        return "—"
    m_int = int(minutes)
    if m_int == 0:
        return "0 min"
    sign = "+" if m_int > 0 else "-"
    h, m = divmod(abs(m_int), 60)
    if h == 0:
        return f"{sign}{m} min"
    if m == 0:
        return f"{sign}{h} h"
    return f"{sign}{h} h {m:02d} min"


def compute_observed_delta_t_str(
    station: str,
    observed_inputs: Dict[str, dict],
) -> str:
    """
    Calcola la differenza di tempo (Δt) osservata tra `station` e la stazione
    osservata immediatamente a monte sul proprio ramo idrografico:
    - Popolata SOLO se `station` è osservata (livello e orario inseriti).
    - Per la confluenza di Faenza (e per stazioni di valle se Faenza non è osservata),
      calcola la doppia differenza rispetto al ramo Lamone (Sarna -> Strada Casale -> Marradi)
      e al ramo Marzeno (Rivalta RA -> Modigliana).
    """
    obs_cur = observed_inputs.get(station)
    if not obs_cur or obs_cur.get("level_m") is None or obs_cur.get("time") is None:
        return "—"

    t_cur: pd.Timestamp = obs_cur["time"]

    def _first_obs(candidates: List[str]) -> Optional[str]:
        for c in candidates:
            info = observed_inputs.get(c)
            if info and info.get("level_m") is not None and info.get("time") is not None:
                return c
        return None

    def _fmt_diff(up_st: str) -> str:
        t_up: pd.Timestamp = observed_inputs[up_st]["time"]
        dt_min = int(round((t_cur - t_up).total_seconds() / 60.0))
        return f"{fmt_signed_dt_duration(dt_min)} ({up_st})"

    if station in ("Marradi", "Modigliana"):
        return "—"
    if station == "Strada Casale":
        u = _first_obs(["Marradi"])
        return _fmt_diff(u) if u else "—"
    if station == "Sarna":
        u = _first_obs(["Strada Casale", "Marradi"])
        return _fmt_diff(u) if u else "—"
    if station == "Rivalta RA":
        u = _first_obs(["Modigliana"])
        return _fmt_diff(u) if u else "—"

    # Confluenza (Faenza) o asta principale a valle
    mainstem_candidates: Dict[str, List[str]] = {
        "Faenza": [],
        "Reda": ["Faenza"],
        "Pieve Cesato": ["Reda", "Faenza"],
        "Mezzano": ["Pieve Cesato", "Reda", "Faenza"],
    }
    if station in mainstem_candidates:
        u_main = _first_obs(mainstem_candidates[station])
        if u_main:
            return _fmt_diff(u_main)
        parts: List[str] = []
        u_lam = _first_obs(_LAMONE_UPSTREAM_CHAIN)
        if u_lam:
            parts.append(_fmt_diff(u_lam))
        u_mar = _first_obs(_MARZENO_UPSTREAM_CHAIN)
        if u_mar:
            parts.append(_fmt_diff(u_mar))
        return " | ".join(parts) if parts else "—"

    return "—"


def build_empty_propagation_table() -> pd.DataFrame:
    """
    Tabella iniziale ordinata idrograficamente da monte a valle:
    - Colonna 'Fiume' visibile a destra di 'Stazione' ('Lamone' o 'Marzeno').
    - Colonna 'Settore Bacino' presente ma nascosta di default nella vista.
    - Prima riga (Marradi): data/ora corrente arrotondata per difetto al minuto :00.
    - Ogni riga successiva verso valle: +1 ora e 30 minuti (+90 min) rispetto alla precedente.
    - Colonna 'Valore Picco Osservato (m)' vuota da compilare.
    """
    t_base = pd.Timestamp.now().replace(minute=0, second=0, microsecond=0)
    prefilled_times = [
        (t_base + pd.Timedelta(minutes=90 * i)).strftime("%d/%m/%Y %H:%M")
        for i in range(len(BASIN_STATIONS_META))
    ]
    return pd.DataFrame(
        {
            "Stazione": [m[0] for m in BASIN_STATIONS_META],
            "Fiume": [STATION_RIVER[m[0]] for m in BASIN_STATIONS_META],
            "Settore Bacino": [m[1] for m in BASIN_STATIONS_META],
            PROP_COL_TIME: prefilled_times,
            PROP_COL_LEVEL: [""] * len(BASIN_STATIONS_META),
        }
    )


def parse_propagation_editor(df_edit: pd.DataFrame) -> Tuple[Dict[str, dict], List[str]]:
    """
    Converte la tabella editabile dei picchi osservati in dizionario pulito.
    NOTA LOGICA FONDAMENTALE:
    Una stazione viene considerata 'Osservata' (e quindi attiva per il calcolo)
    SOLO se l'utente ha inserito un valore numerico valido nella colonna
    'Valore Picco Osservato (m)'. Le righe con il solo orario precompilato e
    livello vuoto vengono ignorate.
    """
    observed: Dict[str, dict] = {}
    warnings_list: List[str] = []

    # Fast-path: evita qualsiasi parsing se tutte le celle dei livelli sono ancora vuote
    if df_edit.empty or PROP_COL_LEVEL not in df_edit.columns:
        return observed, warnings_list
    raw_levels = df_edit[PROP_COL_LEVEL].tolist()
    if not any(v is not None and str(v).strip() != "" for v in raw_levels):
        return observed, warnings_list

    # Determina data di riferimento dalle sole righe con livello valido
    ref_date: Optional[pd.Timestamp] = None
    for _, row in df_edit.iterrows():
        lvl_try, _ = parse_single_level_value(row.get(PROP_COL_LEVEL))
        if lvl_try is None:
            continue
        raw_t = str(row.get(PROP_COL_TIME, "") or "").strip()
        if "/" in raw_t or "-" in raw_t:
            ts_try, inv = parse_peak_time_input(raw_t)
            if ts_try is not None and not inv:
                ref_date = ts_try
                break

    for _, row in df_edit.iterrows():
        st_name = str(row.get("Stazione", "")).strip()
        if st_name not in ORDERED_STATIONS:
            continue

        raw_lvl = row.get(PROP_COL_LEVEL)
        raw_t = row.get(PROP_COL_TIME)

        lvl_val, lvl_inv = parse_single_level_value(raw_lvl)
        if lvl_inv:
            warnings_list.append(f"{st_name}: livello non valido '{str(raw_lvl).strip()}'")
            continue

        # Ignora completamente le righe senza livello numerico inserito
        if lvl_val is None:
            continue

        t_val, t_inv = parse_peak_time_input(raw_t, ref_date=ref_date)
        if t_inv:
            warnings_list.append(f"{st_name}: orario non valido '{str(raw_t).strip()}'")

        observed[st_name] = {"level_m": lvl_val, "time": t_val}

    return observed, warnings_list


def create_propagation_profile_figure(results: List[dict]) -> go.Figure:
    """
    Grafico combinato a barre + linea lungo l'asta fluviale da monte a valle:
    distingue visivamente i picchi Osservati (blu) da quelli Stimati dal modello (arancione)
    con etichette di livello (formato italiano) e orario di arrivo sopra ogni barra.
    """
    fig = go.Figure()

    stations = [r["stazione"] for r in results]
    obs_y = [r["livello_m"] if r["stato"].startswith("Osservato") else None for r in results]
    est_y = [r["livello_m"] if r["stato"] == "Stimato" else None for r in results]
    all_y = [r["livello_m"] for r in results]

    def _bar_label(r: dict) -> str:
        if r["livello_m"] is None:
            return ""
        lvl_s = f"<b>{fmt_it(r['livello_m'])} m</b>"
        if r["orario"] is not None:
            return f"{lvl_s}<br>{r['orario'].strftime('%H:%M')}"
        return lvl_s

    obs_labels = [_bar_label(r) if r["stato"].startswith("Osservato") else "" for r in results]
    est_labels = [_bar_label(r) if r["stato"] == "Stimato" else "" for r in results]

    obs_hover = [
        f"<b>{r['stazione']}</b> ({r['settore']})<br>"
        f"Stato: <b>{r['stato']}</b><br>"
        f"Picco: <b>{fmt_it(r['livello_m'])} m</b><br>"
        f"Orario: <b>{r['orario'].strftime('%d/%m %H:%M') if r['orario'] else '—'}</b>"
        for r in results
    ]
    est_hover = [
        f"<b>{r['stazione']}</b> ({r['settore']})<br>"
        f"Stato: <b>Stimato</b><br>"
        f"Picco stimato: <b>{fmt_it(r['livello_m'])} m</b><br>"
        f"Orario stimato: <b>{r['orario'].strftime('%d/%m %H:%M') if r['orario'] else '—'}</b><br>"
        f"Guida: {r['stazioni_guida']}"
        for r in results
    ]

    fig.add_trace(
        go.Bar(
            x=stations,
            y=obs_y,
            name="Picco Osservato (inserito)",
            marker=dict(color="#1d4ed8", line=dict(color="#1e3a8a", width=1.2)),
            text=obs_labels,
            textposition="outside",
            textfont=dict(size=11, color="#1e3a8a"),
            customdata=obs_hover,
            hovertemplate="%{customdata}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Bar(
            x=stations,
            y=est_y,
            name="Picco Stimato (propagato da monte)",
            marker=dict(color="#ea580c", opacity=0.88, line=dict(color="#9a3412", width=1.2)),
            text=est_labels,
            textposition="outside",
            textfont=dict(size=11, color="#9a3412"),
            customdata=est_hover,
            hovertemplate="%{customdata}<extra></extra>",
        )
    )

    valid_x = [r["stazione"] for r in results if r["livello_m"] is not None]
    valid_y = [r["livello_m"] for r in results if r["livello_m"] is not None]
    if len(valid_x) >= 2:
        fig.add_trace(
            go.Scatter(
                x=valid_x,
                y=valid_y,
                mode="lines+markers",
                name="Profilo di propagazione Monte → Valle",
                line=dict(color="#334155", width=2.4, dash="dot"),
                marker=dict(size=7, color="#0f172a"),
                hoverinfo="skip",
            )
        )

    max_y = max((v for v in all_y if v is not None), default=10.0)
    fig.update_layout(
        title=dict(
            text="Profilo di Propagazione dei Picchi lungo il Bacino Lamone–Marzeno (Monte → Valle)",
            font=dict(size=17, color="#0f172a"),
            y=0.97,
        ),
        barmode="overlay",
        xaxis_title="Stazioni idrometriche ordinate da Monte a Valle",
        yaxis_title="Livello di picco (m)",
        yaxis=dict(tickformat=".2f", range=[0, max(2.0, max_y * 1.24)]),
        separators=",.",
        template="plotly_white",
        height=490,
        margin=dict(l=55, r=25, t=80, b=95),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Funzioni Scheda 2 — Previsione Curva Singolo Idrometro + Raccordo Monte-Valle
# ---------------------------------------------------------------------------
def build_empty_input_table(n_quarters: int = 12) -> pd.DataFrame:
    now = pd.Timestamp.now().floor("15min")
    start = now - pd.Timedelta(minutes=15 * n_quarters)
    idx = pd.date_range(start, now, freq="15min")
    return pd.DataFrame(
        {
            "Data/Ora": idx.strftime("%Y-%m-%d %H:%M"),
            "Livello idrometrico (m)": [""] * len(idx),
        }
    )


def has_any_typed_level(df: Optional[pd.DataFrame]) -> bool:
    if df is None or df.empty or "Livello idrometrico (m)" not in df.columns:
        return False
    for val in df["Livello idrometrico (m)"]:
        if val is not None and str(val).strip() != "":
            return True
    return False


def editor_df_to_series(df_edit: pd.DataFrame) -> Tuple[pd.Series, List[str]]:
    if df_edit.empty or "Data/Ora" not in df_edit.columns or "Livello idrometrico (m)" not in df_edit.columns:
        return pd.Series(dtype=float), []

    # Fast-path: salta qualsiasi parsing date/livelli se la tabella è ancora vuota
    if not has_any_typed_level(df_edit):
        return pd.Series(dtype=float), []

    timestamps: List[pd.Timestamp] = []
    levels: List[float] = []
    ignored_entries: List[str] = []

    for row_idx, row in df_edit.iterrows():
        raw_ts = row.get("Data/Ora")
        raw_lvl = row.get("Livello idrometrico (m)")

        val, is_invalid = parse_single_level_value(raw_lvl)
        if is_invalid:
            ignored_entries.append(f"Riga {int(row_idx) + 1}: '{str(raw_lvl).strip()}'")
            continue
        if val is None:
            continue

        ts_str = "" if raw_ts is None else str(raw_ts).strip()
        if not ts_str:
            ignored_entries.append(f"Riga {int(row_idx) + 1}: orario mancante")
            continue

        if "/" in ts_str:
            ts_parsed = pd.to_datetime(ts_str, dayfirst=True, errors="coerce")
        else:
            ts_parsed = pd.to_datetime(ts_str, format="%Y-%m-%d %H:%M", errors="coerce")
            if pd.isna(ts_parsed):
                ts_parsed = pd.to_datetime(ts_str, dayfirst=True, errors="coerce")

        if pd.isna(ts_parsed):
            ignored_entries.append(f"Riga {int(row_idx) + 1}: orario non valido '{ts_str}'")
            continue

        timestamps.append(ts_parsed)
        levels.append(val)

    if not timestamps:
        return pd.Series(dtype=float), ignored_entries

    out = pd.Series(levels, index=pd.DatetimeIndex(timestamps), name="Livello idrometrico (m)").sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out, ignored_entries


def parse_pasted_univariate_text(raw_text: str) -> Tuple[pd.Series, List[str]]:
    lines = [ln.strip() for ln in raw_text.strip().splitlines() if ln.strip()]
    if not lines:
        return pd.Series(dtype=float), []

    ignored: List[str] = []
    first_line = lines[0]
    has_sep = ("\t" in first_line) or (";" in first_line) or (
        "," in first_line and len(first_line.split(",")) >= 2 and any(ch in first_line for ch in (":", "/", "-"))
    )

    if not has_sep:
        vals: List[float] = []
        for idx_ln, ln in enumerate(lines, start=1):
            v, is_inv = parse_single_level_value(ln)
            if v is not None:
                vals.append(v)
            elif is_inv and idx_ln > 1:
                ignored.append(f"Riga {idx_ln}: '{ln}'")
        if not vals:
            return pd.Series(dtype=float), ignored
        now = pd.Timestamp.now().floor("15min")
        idx = pd.date_range(end=now, periods=len(vals), freq="15min")
        return pd.Series(vals, index=idx, name="Livello idrometrico (m)"), ignored

    sep = "\t" if "\t" in first_line else (";" if ";" in first_line else ",")
    timestamps: List[pd.Timestamp] = []
    levels: List[float] = []

    for idx_ln, ln in enumerate(lines, start=1):
        parts = [p.strip().strip('"').strip("'") for p in ln.split(sep)]
        if len(parts) < 2:
            continue
        ts_raw = parts[0]
        lvl_raw = parts[2] if len(parts) >= 3 else parts[1]

        if idx_ln == 1 and not any(ch.isdigit() for ch in ts_raw[:4]):
            continue

        val, is_inv = parse_single_level_value(lvl_raw)
        if is_inv:
            ignored.append(f"Riga {idx_ln}: '{lvl_raw}'")
            continue
        if val is None:
            continue

        ts_parsed = pd.to_datetime(ts_raw, dayfirst=True, errors="coerce")
        if pd.isna(ts_parsed):
            ts_parsed = pd.to_datetime(ts_raw, errors="coerce")
        if pd.isna(ts_parsed):
            ignored.append(f"Riga {idx_ln}: orario '{ts_raw}'")
            continue

        timestamps.append(ts_parsed)
        levels.append(val)

    if not timestamps:
        return pd.Series(dtype=float), ignored

    out = pd.Series(levels, index=pd.DatetimeIndex(timestamps), name="Livello idrometrico (m)").sort_index()
    return out[~out.index.duplicated(keep="last")], ignored


def create_univariate_figure(
    obs_series: pd.Series,
    forecast_df: pd.DataFrame,
    summary: dict,
    target_station: str,
    input_is_utc: bool,
    show_ci: bool,
    show_parabola: bool,
    show_hist_peaks: bool = False,
    peaks_summary: Optional[dict] = None,
    show_alert_thresholds: bool = True,
) -> go.Figure:
    fig = go.Figure()

    t0 = summary["last_obs_time"]
    y0 = summary["last_obs_level_m"]
    peak_val = summary["forecast_peak_m"]
    peak_min = summary["forecast_peak_min_m"]
    peak_max = summary["forecast_peak_max_m"]
    peak_hw = summary["forecast_peak_hw_m"]
    peak_time = summary["forecast_peak_time"]
    up_info = summary.get("upstream_constraint", {})
    is_coupled = bool(up_info.get("applied", False))

    fc_x = [t0] + list(forecast_df.index)
    fc_y = [y0] + list(forecast_df["livello_previsto_m"])
    fc_min = [y0] + list(forecast_df["banda_min_m"])
    fc_max = [y0] + list(forecast_df["banda_max_m"])

    obs_it = [fmt_it(v) for v in obs_series.values]
    fc_y_it = [fmt_it(v) for v in fc_y]
    fc_min_it = [fmt_it(v) for v in fc_min]
    fc_max_it = [fmt_it(v) for v in fc_max]

    if show_ci:
        fig.add_trace(
            go.Scatter(
                x=fc_x,
                y=fc_max,
                customdata=fc_max_it,
                mode="lines",
                name="Massimo previsto (limite sup.)",
                line=dict(color="rgba(220, 38, 38, 0.48)", width=1.3, dash="dash"),
                hovertemplate="Massimo previsto: %{customdata} m<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fc_x,
                y=fc_min,
                customdata=fc_min_it,
                mode="lines",
                name="Minimo previsto (limite inf.)",
                fill="tonexty",
                fillcolor="rgba(239, 68, 68, 0.14)",
                line=dict(color="rgba(220, 38, 38, 0.42)", width=1.3, dash="dot"),
                hovertemplate="Minimo previsto: %{customdata} m<extra></extra>",
            )
        )

    # Curva autonoma di confronto quando è attivo il vincolo da Monte-Valle
    if is_coupled and "livello_autonomo_m" in forecast_df.columns:
        auto_y = [y0] + list(forecast_df["livello_autonomo_m"])
        fig.add_trace(
            go.Scatter(
                x=fc_x,
                y=auto_y,
                customdata=[fmt_it(v) for v in auto_y],
                mode="lines",
                name="Previsione univariata autonoma (senza vincolo monte)",
                line=dict(color="#6366f1", width=2.0, dash="dot"),
                hovertemplate="Univariato autonomo: %{customdata} m<extra></extra>",
            )
        )

    if show_parabola and "parabola_semplice_m" in forecast_df.columns:
        parab_y = [y0] + list(forecast_df["parabola_semplice_m"])
        fig.add_trace(
            go.Scatter(
                x=fc_x,
                y=parab_y,
                customdata=[fmt_it(v) for v in parab_y],
                mode="lines",
                name="Parabola smorzata semplice (senza inerzia)",
                line=dict(color="#64748b", width=2.0, dash="dashdot"),
                hovertemplate="Parabola semplice: %{customdata} m<extra></extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=obs_series.index,
            y=obs_series.values,
            customdata=obs_it,
            mode="lines+markers",
            name=f"Dati inseriti ({target_station})",
            line=dict(color="#1d4ed8", width=3.0),
            marker=dict(size=6.5, color="#1d4ed8"),
            hovertemplate="Osservato: %{customdata} m<extra></extra>",
        )
    )

    fc_w_pct = int(round(100.0 * float(up_info.get("weight_used", 1.0)))) if is_coupled else 0
    fc_label = (
        f"Previsione fusa (Monte {fc_w_pct}% / Locale {100 - fc_w_pct}%)"
        if is_coupled
        else "Previsione univariata (+6 ore)"
    )
    fig.add_trace(
        go.Scatter(
            x=fc_x,
            y=fc_y,
            customdata=fc_y_it,
            mode="lines+markers",
            name=fc_label,
            line=dict(color="#dc2626", width=3.5),
            marker=dict(size=5.5, color="#dc2626"),
            hovertemplate="Previsto: %{customdata} m<extra></extra>",
        )
    )

    if input_is_utc:
        pk_loc = peak_time.to_pydatetime().replace(tzinfo=TZ_UTC).astimezone(TZ_ROME)
        time_line = f"Ore {peak_time.strftime('%H:%M')} UTC / {pk_loc.strftime('%H:%M')} loc. ({peak_time.strftime('%d/%m')})"
    else:
        time_line = f"Ore {peak_time.strftime('%H:%M')} ({peak_time.strftime('%d/%m')})"

    fig.add_trace(
        go.Scatter(
            x=[peak_time],
            y=[peak_val],
            mode="markers",
            name=f"Picco previsto ({fmt_it(peak_val)} m)",
            marker=dict(
                symbol="star",
                size=19,
                color="#f59e0b",
                line=dict(color="#991b1b", width=2),
            ),
            hovertemplate=(
                f"<b>PICCO PREVISTO (6h)</b><br>"
                f"Livello: <b>{fmt_it(peak_val)} m</b> (±{fmt_it(peak_hw)} m)<br>"
                f"Intervallo: <b>{fmt_it(peak_min)} – {fmt_it(peak_max)} m</b><br>"
                f"{time_line}<extra></extra>"
            ),
        )
    )

    # Marcatore esplicito del Target da Propagazione Monte-Valle
    if is_coupled and up_info.get("target_time_plot") is not None:
        t_tgt = up_info["target_time_plot"]
        y_tgt = float(up_info["target_level_m"])
        t_tgt_str = t_tgt.strftime("%d/%m %H:%M")

        if up_info.get("beyond_6h"):
            fig.add_trace(
                go.Scatter(
                    x=[fc_x[-1], t_tgt],
                    y=[fc_y[-1], y_tgt],
                    mode="lines",
                    name="Raccordo verso Target oltre +6h",
                    line=dict(color="#059669", width=2.2, dash="dash"),
                    hoverinfo="skip",
                )
            )

        fig.add_trace(
            go.Scatter(
                x=[t_tgt],
                y=[y_tgt],
                mode="markers",
                name=f"Target da Propagazione Monte-Valle ({fmt_it(y_tgt)} m)",
                marker=dict(
                    symbol="diamond",
                    size=16,
                    color="#059669",
                    line=dict(color="#064e3b", width=2.2),
                ),
                hovertemplate=(
                    f"<b>TARGET DA PROPAGAZIONE MONTE-VALLE</b><br>"
                    f"Livello target: <b>{fmt_it(y_tgt)} m</b><br>"
                    f"Orario target: <b>{t_tgt_str}</b><br>"
                    f"Guida: {up_info.get('stazioni_guida', 'Rete di monte')}<extra></extra>"
                ),
            )
        )

        # Posiziona l'etichetta del target sotto il punto per evitare sovrapposizioni col box picco sopra
        fig.add_annotation(
            x=t_tgt,
            y=y_tgt,
            text=(
                f"<b>🎯 Target da Propagazione Monte-Valle</b><br>"
                f"<b>{fmt_it(y_tgt)} m</b> alle <b>{t_tgt.strftime('%H:%M')}</b> ({t_tgt.strftime('%d/%m')})"
            ),
            showarrow=True,
            arrowhead=2,
            arrowsize=1.0,
            arrowwidth=1.8,
            arrowcolor="#065f46",
            ax=20,
            ay=58,
            bgcolor="rgba(236, 253, 245, 0.96)",
            bordercolor="#059669",
            borderwidth=1.6,
            borderpad=6,
            font=dict(size=11, color="#064e3b"),
        )

    fig.add_vline(x=t0, line_width=1.8, line_dash="dash", line_color="#475569")
    fig.add_annotation(
        x=t0,
        y=1.06,
        yref="paper",
        text="Ultimo dato (t₀)",
        showarrow=False,
        font=dict(size=11, color="#475569"),
        xanchor="center",
    )

    fig.add_vline(x=peak_time, line_width=1.4, line_dash="dot", line_color="#dc2626")
    fig.add_annotation(
        x=peak_time,
        y=peak_val,
        text=(
            f"<b>PICCO PREVISTO: {fmt_it(peak_val)} m (±{fmt_it(peak_hw)} m)</b><br>"
            f"Min {fmt_it(peak_min)} m – Max {fmt_it(peak_max)} m<br>"
            f"{time_line}"
        ),
        showarrow=True,
        arrowhead=2,
        arrowsize=1.1,
        arrowwidth=1.8,
        arrowcolor="#991b1b",
        ax=-15 if is_coupled else 0,
        ay=-64,
        bgcolor="rgba(255, 247, 237, 0.96)",
        bordercolor="#dc2626",
        borderwidth=1.5,
        borderpad=6,
        font=dict(size=11.5, color="#7f1d1d"),
    )

    if show_hist_peaks and peaks_summary:
        palette = ["#991b1b", "#7c3aed", "#d97706", "#0284c7", "#059669", "#be185d"]
        for idx_ev, (ev_name, st_dict) in enumerate(peaks_summary.items()):
            if target_station in st_dict:
                ref_val = st_dict[target_station]["max_m"]
                c_hex = palette[idx_ev % len(palette)]
                fig.add_hline(
                    y=ref_val,
                    line_dash="longdash",
                    line_width=1.1,
                    line_color=c_hex,
                    opacity=0.60,
                    annotation_text=f"Picco {ev_name}: {fmt_it(ref_val)} m",
                    annotation_position="top left",
                    annotation_font=dict(size=10, color=c_hex),
                )

    if show_alert_thresholds and target_station in ARPAE_ALERT_THRESHOLDS:
        s1, s2, s3 = ARPAE_ALERT_THRESHOLDS[target_station]
        alert_specs = [
            ("Soglia 1", s1, "#F1C40F", "#9A7D0A", "🟡"),
            ("Soglia 2", s2, "#E67E22", "#BA4A00", "🟠"),
            ("Soglia 3", s3, "#E74C3C", "#B03A2E", "🔴"),
        ]
        for lbl, val_s, line_col, txt_col, dot in alert_specs:
            fig.add_hline(
                y=val_s,
                line_dash="dash",
                line_width=2.0,
                line_color=line_col,
                opacity=0.92,
                annotation_text=f"<b>{dot} {lbl}: {fmt_it(val_s)} m</b>",
                annotation_position="top right",
                annotation_font=dict(size=10.5, color=txt_col),
            )

    title_suffix = (
        f" (Fusione Monte {fc_w_pct}% / Locale {100 - fc_w_pct}%)"
        if is_coupled
        else " (Univariata)"
    )
    fig.update_layout(
        title=dict(
            text=f"Previsione a 6 Ore — {target_station}{title_suffix}",
            font=dict(size=18, color="#0f172a"),
            y=0.97,
        ),
        xaxis_title="Data e Ora (UTC)" if input_is_utc else "Data e Ora",
        yaxis_title="Livello idrometrico (m)",
        yaxis=dict(tickformat=".2f"),
        separators=",.",
        hovermode="x unified",
        template="plotly_white",
        height=580,
        margin=dict(l=55, r=30, t=92, b=120),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Avvio App — Risorse in RAM condivisa (zero letture disco sui clic)
# ---------------------------------------------------------------------------
csv_signature, discovered_csv_names = get_csv_catalog_cached()
_res = get_calibrated_app_resources(csv_signature)
bundle = _res["bundle"]
prop_model = _res["prop_model"]
metrics_data = _res["metrics_data"]
peaks_summary = _res["peaks_summary"]
loaded_event_names = _res["loaded_event_names"]
rel_df_cached = _res["rel_df"]
wave_df_cached = _res["wave_df"]
calib_tables_cached = _res["calib_tables"]

if "prop_estimates" not in st.session_state:
    st.session_state["prop_estimates"] = {}

# ---------------------------------------------------------------------------
# Intestazione principale a tutta larghezza (senza Sidebar)
# ---------------------------------------------------------------------------
hdr_left, hdr_right = st.columns([3.8, 1.6], vertical_alignment="center")
with hdr_left:
    st.title("🌊 Monitoraggio e Previsione Piene — Bacino Lamone–Marzeno")
    st.caption(
        f"Calibrato automaticamente sui **{len(loaded_event_names)} CSV storici Arpae-SIMC** "
        f"({', '.join(loaded_event_names)}) · Onde abbinate Peak-to-Peak: "
        f"**{prop_model.get('n_waves_matched', 0)}**."
    )
with hdr_right:
    b_reload, b_logout = st.columns([1.6, 1.0])
    with b_reload:
        if st.button("🔄 Ricarica CSV", width="stretch", help="Ricarica i CSV storici e svuota la cache"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.session_state.pop("prop_render_cache", None)
            for slug in STATION_STATE_SLUG.values():
                st.session_state.pop(f"single_fc_cache_{slug}", None)
            st.rerun()
    with b_logout:
        if st.button("🔒 Esci", width="stretch", help="Blocca la sessione e torna al login"):
            st.session_state["authenticated"] = False
            st.rerun()

tab_prop, tab_single, tab_calib = st.tabs(
    [
        "🌊 Propagazione Picchi (Monte → Valle)",
        "📈 Previsione Curva Singolo Idrometro",
        "🧪 Calibrazione Modello (CSV Storici)",
    ]
)

# ===========================================================================
# SCHEDA 1 (PAGINA INIZIALE): PROPAGAZIONE SEQUENZIALE PICCHI (MONTE -> VALLE)
# ===========================================================================
with tab_prop:
    st.subheader("Propagazione Sequenziale dei Picchi di Piena (Monte → Valle)")
    st.markdown(
        "Gli orari sono precompilati automaticamente a partire dall'ora corrente (`:00`) con passo "
        "**+1h 30m (+90 min)** verso valle. Inserisci il **Valore Picco Osservato (m)** (virgola o punto) "
        "per una o più stazioni di monte: verranno attivate **solo le stazioni con un livello numerico inserito**, "
        "e le stime per **Reda**, **Pieve Cesato** e **Mezzano** verranno trasferite automaticamente alla Scheda 2."
    )

    if "prop_table_ver" not in st.session_state:
        st.session_state["prop_table_ver"] = 0
    if "prop_input_df" not in st.session_state:
        st.session_state["prop_input_df"] = build_empty_propagation_table()
    elif "Fiume" not in st.session_state["prop_input_df"].columns:
        df_tmp = st.session_state["prop_input_df"].copy()
        df_tmp.insert(1, "Fiume", df_tmp["Stazione"].map(STATION_RIVER).fillna("Lamone"))
        st.session_state["prop_input_df"] = df_tmp

    c_p1, c_p2 = st.columns([3.7, 1.3], vertical_alignment="center")
    with c_p1:
        st.caption(
            "Ordine idrografico: **Lamone** (Marradi → Strada Casale → Sarna) + "
            "**Marzeno** (Modigliana → Rivalta RA) → **Confluenza e Pianura** "
            "(Faenza → Reda → Pieve Cesato → Mezzano)."
        )
    with c_p2:
        if st.button("🗑️ Azzera picchi e aggiorna orari", width="stretch"):
            st.session_state["prop_input_df"] = build_empty_propagation_table()
            st.session_state["prop_estimates"] = {}
            st.session_state["prop_table_ver"] += 1
            st.rerun()

    prop_col_order = ["Stazione", "Fiume", PROP_COL_TIME, PROP_COL_LEVEL]

    edited_prop_df = st.data_editor(
        st.session_state["prop_input_df"],
        column_order=prop_col_order,
        column_config={
            "Stazione": st.column_config.TextColumn("Stazione", disabled=True, width="medium"),
            "Fiume": st.column_config.TextColumn("Fiume", disabled=True, width="small"),
            "Settore Bacino": st.column_config.TextColumn("Settore Bacino", disabled=True, width="medium"),
            PROP_COL_TIME: st.column_config.TextColumn(
                PROP_COL_TIME,
                width="large",
                help="Precompilato da ora corrente :00 (+90 min per riga). Modificabile in formato 'GG/MM/AAAA HH:MM', 'GG/MM HH:MM' o 'HH:MM'.",
            ),
            PROP_COL_LEVEL: st.column_config.TextColumn(
                PROP_COL_LEVEL,
                width="medium",
                help="Inserisci il livello di picco per attivare la stazione (accetta virgola es. 1,72 o punto es. 1.72). Righe vuote ignorate.",
            ),
        },
        hide_index=True,
        width="stretch",
        height=355,
        key=f"prop_editor_{st.session_state['prop_table_ver']}",
    )

    observed_inputs, prop_warnings = parse_propagation_editor(edited_prop_df)
    if prop_warnings:
        st.warning("Alcuni campi non validi sono stati ignorati: " + "; ".join(prop_warnings[:5]))

    st.divider()

    if not observed_inputs:
        st.session_state["prop_estimates"] = {}
        st.session_state.pop("prop_render_cache", None)
        st.info(
            "Inserisci un valore numerico nella colonna **Valore Picco Osservato (m)** per almeno "
            "**una stazione di monte** (es. **Marradi**, **Modigliana**, **Rivalta RA** o **Faenza**): "
            "le righe con il solo orario precompilato restano inattive finché non inserisci il livello."
        )
    else:
        # Memoizzazione: ricalcola propagazione e grafico solo se cambiano davvero i picchi inseriti
        prop_obs_key = tuple(
            (k, v["level_m"], v["time"].value if v["time"] is not None else None)
            for k, v in sorted(observed_inputs.items())
        )
        prop_cache = st.session_state.get("prop_render_cache")
        if prop_cache is None or prop_cache.get("key") != prop_obs_key:
            prop_results = propagate_peaks(prop_model, observed_inputs)
            res_by_st = {r["stazione"]: r for r in prop_results}

            saved_estimates: Dict[str, dict] = {}
            for st_target in SINGLE_STATIONS:
                r_t = res_by_st.get(st_target)
                if r_t is not None and r_t.get("livello_m") is not None:
                    saved_estimates[st_target] = {
                        "level_m": float(r_t["livello_m"]),
                        "time": r_t["orario"],
                        "stato": r_t["stato"],
                        "stazioni_guida": r_t["stazioni_guida"],
                        "delta_t_min": r_t["delta_t_min"],
                        "eff_lag_hours": r_t.get("eff_lag_hours"),
                        "eff_corr": r_t.get("eff_corr"),
                        "eff_mae_m": r_t.get("eff_mae_m"),
                    }

            obs_names = [s for s in ORDERED_STATIONS if s in observed_inputs]
            kpi_html_cards = [
                f'<div class="kpi-card">'
                f'<div class="kpi-label">Picchi osservati inseriti</div>'
                f'<div class="kpi-value">{len(obs_names)} / {len(ORDERED_STATIONS)}</div>'
                f'<div class="kpi-sub">Stazioni: <b>{", ".join(obs_names)}</b></div>'
                f'</div>'
            ]
            for key_st in ("Faenza", "Reda", "Pieve Cesato", "Mezzano"):
                r_k = res_by_st[key_st]
                is_obs = r_k["stato"].startswith("Osservato")
                card_cls = "time" if is_obs else ("peak" if key_st in ("Reda", "Pieve Cesato", "Mezzano") else "est")
                badge = "🟢 Osservato" if is_obs else ("🔶 Stimato" if r_k["stato"] == "Stimato" else "⚪ In attesa")
                lvl_txt = f"{fmt_it(r_k['livello_m'])} m" if r_k["livello_m"] is not None else "—"
                time_txt = r_k["orario"].strftime("%d/%m %H:%M") if r_k["orario"] is not None else "—"
                kpi_html_cards.append(
                    f'<div class="kpi-card {card_cls}">'
                    f'<div class="kpi-label">{key_st} — {badge}</div>'
                    f'<div class="kpi-value">{lvl_txt}</div>'
                    f'<div class="kpi-sub">Orario picco: <b>{time_txt}</b><br>{r_k["stazioni_guida"]}</div>'
                    f'</div>'
                )
            kpi_html = f'<div class="kpi-grid five-cols">{"".join(kpi_html_cards)}</div>'

            sync_msg = ""
            if saved_estimates:
                sync_parts = [
                    f"**{st_k}**: {fmt_it(v['level_m'])} m"
                    + (f" ({v['time'].strftime('%d/%m %H:%M')})" if v.get("time") is not None else "")
                    for st_k, v in saved_estimates.items()
                ]
                sync_msg = (
                    "🔗 **Integrazione attiva con la Scheda 2**: target pronti per vincolare la curva locale → "
                    + " · ".join(sync_parts)
                )

            fig_prop = create_propagation_profile_figure(prop_results)

            summary_rows = []
            for r in prop_results:
                if r["stato"] == "Osservato":
                    badge_st = "🟢 Osservato"
                elif r["stato"].startswith("Osservato"):
                    badge_st = f"🔵 {r['stato']}"
                elif r["stato"] == "Stimato":
                    badge_st = "🔶 Stimato"
                else:
                    badge_st = "⚪ In attesa"

                obs_dt_str = (
                    compute_observed_delta_t_str(r["stazione"], observed_inputs)
                    if r["stato"] == "Osservato"
                    else "—"
                )

                s1_val, s2_val, s3_val = ARPAE_ALERT_THRESHOLDS.get(r["stazione"], (None, None, None))
                summary_rows.append(
                    {
                        "Stazione": r["stazione"],
                        "Fiume": STATION_RIVER[r["stazione"]],
                        "Settore Bacino": r["settore"],
                        "Stato": badge_st,
                        "Livello Picco (m)": fmt_it(r["livello_m"]),
                        "Stato / Scarto Soglia": format_threshold_status(r["stazione"], r["livello_m"]),
                        "🟡 Soglia 1 (m)": fmt_it(s1_val),
                        "🟠 Soglia 2 (m)": fmt_it(s2_val),
                        "🔴 Soglia 3 (m)": fmt_it(s3_val),
                        "Orario Picco": r["orario"].strftime("%d/%m/%Y %H:%M") if r["orario"] is not None else "—",
                        "Δt Osservato (da monte)": obs_dt_str,
                        "Ritardo medio stimato (Δt)": fmt_dt_duration(r["delta_t_min"]),
                        "Origine Stima / Pesi": r["stazioni_guida"],
                    }
                )
            df_prop_summary = pd.DataFrame(summary_rows)
            csv_prop = df_prop_summary.to_csv(sep=";", index=False).encode("utf-8-sig")

            prop_cache = {
                "key": prop_obs_key,
                "saved_estimates": saved_estimates,
                "kpi_html": kpi_html,
                "sync_msg": sync_msg,
                "fig_prop": fig_prop,
                "df_prop_summary": df_prop_summary,
                "csv_prop": csv_prop,
            }
            st.session_state["prop_render_cache"] = prop_cache

        st.session_state["prop_estimates"] = prop_cache["saved_estimates"]
        st.markdown(prop_cache["kpi_html"], unsafe_allow_html=True)
        if prop_cache["sync_msg"]:
            st.success(prop_cache["sync_msg"])

        # --- GRAFICO DI PROPAGAZIONE LUNGO L'ASTA FLUVIALE ---
        st.plotly_chart(prop_cache["fig_prop"], width="stretch")

        # --- TABELLA RIEPILOGATIVA OSSERVATI vs STIMATI ---
        sum_hdr_l, sum_hdr_r = st.columns([3.2, 1.3], vertical_alignment="center")
        with sum_hdr_l:
            st.markdown("#### Riepilogo Propagazione lungo il Bacino (Osservati vs Stimati)")
        with sum_hdr_r:
            show_threshold_cols = st.toggle(
                "Mostra valori Soglie 1-2-3",
                value=False,
                key="prop_show_threshold_cols",
            )

        summary_col_order = [
            "Stazione",
            "Fiume",
            "Stato",
            "Livello Picco (m)",
            "Stato / Scarto Soglia",
        ]
        if show_threshold_cols:
            summary_col_order.extend(["🟡 Soglia 1 (m)", "🟠 Soglia 2 (m)", "🔴 Soglia 3 (m)"])
        summary_col_order.extend(
            [
                "Orario Picco",
                "Δt Osservato (da monte)",
                "Ritardo medio stimato (Δt)",
                "Origine Stima / Pesi",
            ]
        )

        st.dataframe(
            prop_cache["df_prop_summary"],
            column_order=summary_col_order,
            column_config={
                "Stazione": st.column_config.TextColumn("Stazione", width="small"),
                "Fiume": st.column_config.TextColumn("Fiume", width="small"),
                "Stato": st.column_config.TextColumn("Stato", width="small"),
                "Livello Picco (m)": st.column_config.TextColumn("Livello (m)", width="small"),
                "Stato / Scarto Soglia": st.column_config.TextColumn("Stato / Scarto Soglia", width="medium"),
                "🟡 Soglia 1 (m)": st.column_config.TextColumn("🟡 Soglia 1 (m)", width="small"),
                "🟠 Soglia 2 (m)": st.column_config.TextColumn("🟠 Soglia 2 (m)", width="small"),
                "🔴 Soglia 3 (m)": st.column_config.TextColumn("🔴 Soglia 3 (m)", width="small"),
                "Orario Picco": st.column_config.TextColumn("Orario Picco", width="medium"),
                "Δt Osservato (da monte)": st.column_config.TextColumn("Δt Osservato (da monte)", width="large"),
                "Ritardo medio stimato (Δt)": st.column_config.TextColumn("Δt Stimato", width="small"),
                "Origine Stima / Pesi": st.column_config.TextColumn("Origine Stima / Pesi", width="medium"),
            },
            width="stretch",
            hide_index=True,
        )

        st.download_button(
            label="⬇️ Scarica tabella propagazione (CSV)",
            data=prop_cache["csv_prop"],
            file_name="propagazione_picchi_lamone.csv",
            mime="text/csv",
        )

    # --- MATRICE RELAZIONI STORICHE PEAK-TO-PEAK (pre-calcolata in RAM) ---
    with st.expander(
        f"📊 Relazioni Storiche Peak-to-Peak calibrate ({prop_model.get('n_events', 0)} CSV, "
        f"{prop_model.get('n_waves_matched', 0)} onde abbinate)",
        expanded=False,
    ):
        st.dataframe(rel_df_cached, width="stretch", hide_index=True)


# ===========================================================================
# SCHEDA 2: PREVISIONE CURVA SINGOLO IDROMETRO (CON CONTROLLI IN-TAB,
#           PERSISTENZA SEPARATA REDA/PIEVE E INTEGRAZIONE MONTE -> VALLE)
# ===========================================================================
with tab_single:
    # --- PANNELLO CONTROLLI INTEGRATO (ex Sidebar) ---
    with st.container(border=True):
        ctrl_c1, ctrl_c2, ctrl_c3 = st.columns([1.8, 1.4, 1.4], vertical_alignment="center")
        with ctrl_c1:
            target_station = st.radio(
                "Idrometro target",
                options=SINGLE_STATIONS,
                index=0,
                horizontal=True,
                key="single_target_station",
                help="I dati inseriti per Reda, Pieve Cesato e Mezzano vengono salvati separatamente.",
            )
        with ctrl_c2:
            input_mode = st.radio(
                "Modalità inserimento",
                options=["📝 Tabella editabile", "📋 Incolla valori"],
                index=0,
                horizontal=True,
                key="single_input_mode",
            )
        with ctrl_c3:
            n_quarters = st.selectbox(
                "Righe iniziali tabella (quarti d'ora)",
                options=[8, 12],
                index=1,
                format_func=lambda q: f"{q} quarti d'ora ({q // 4} ore — {q + 1} righe)",
                key="single_n_quarters",
            )

        opt_c1, opt_c2, opt_c3, opt_c4, opt_c5 = st.columns(5)
        with opt_c1:
            show_ci = st.checkbox(
                "Banda di confidenza (±0,25→±0,45 m)",
                value=True,
                key="opt_show_ci",
            )
        with opt_c2:
            show_parabola = st.checkbox(
                "Confronto parabola semplice",
                value=False,
                key="opt_show_parabola",
            )
        with opt_c3:
            show_hist_peaks = st.checkbox(
                f"Picchi storici ({len(loaded_event_names)} eventi)",
                value=False,
                key="opt_show_hist_peaks",
            )
        with opt_c4:
            show_alert_thresholds = st.checkbox(
                "Mostra Soglie di Allerta",
                value=True,
                key="opt_show_alert_thresholds",
            )
        with opt_c5:
            input_is_utc = st.checkbox(
                "Orari in UTC (mostra ora locale)",
                value=False,
                key="opt_input_is_utc",
            )

    # --- INIZIALIZZAZIONE & PERSISTENZA SEPARATA REDA / PIEVE CESATO / MEZZANO ---
    for slug in STATION_STATE_SLUG.values():
        if f"df_{slug}" not in st.session_state:
            st.session_state[f"df_{slug}"] = build_empty_input_table(n_quarters)
            st.session_state[f"df_{slug}_base"] = st.session_state[f"df_{slug}"].copy()
            st.session_state[f"editor_ver_{slug}"] = 0
        if f"paste_{slug}" not in st.session_state:
            st.session_state[f"paste_{slug}"] = ""

    if "prev_single_station" not in st.session_state:
        st.session_state["prev_single_station"] = target_station
    if "prev_single_mode" not in st.session_state:
        st.session_state["prev_single_mode"] = input_mode
    if "prev_single_n_quarters" not in st.session_state:
        st.session_state["prev_single_n_quarters"] = n_quarters

    active_slug = STATION_STATE_SLUG[target_station]

    # Sincronizza i DataFrame base al cambio stazione o cambio modalità così nulla vada perso
    if (
        st.session_state["prev_single_station"] != target_station
        or st.session_state["prev_single_mode"] != input_mode
    ):
        for slug in STATION_STATE_SLUG.values():
            st.session_state[f"df_{slug}_base"] = st.session_state[f"df_{slug}"].copy()
        st.session_state[f"editor_ver_{active_slug}"] += 1
        st.session_state["prev_single_station"] = target_station
        st.session_state["prev_single_mode"] = input_mode

    # Se cambia il numero di righe iniziali, aggiorna solo le tabelle ancora vuote (preserva i dati digitati)
    if st.session_state["prev_single_n_quarters"] != n_quarters:
        for slug in STATION_STATE_SLUG.values():
            if not has_any_typed_level(st.session_state[f"df_{slug}"]):
                st.session_state[f"df_{slug}"] = build_empty_input_table(n_quarters)
                st.session_state[f"df_{slug}_base"] = st.session_state[f"df_{slug}"].copy()
                st.session_state[f"editor_ver_{slug}"] += 1
        st.session_state["prev_single_n_quarters"] = n_quarters

    # --- INTEGRAZIONE CON SCHEDA 1 (TARGET DA PROPAGAZIONE MONTE -> VALLE) ---
    prop_est_for_target: Optional[dict] = st.session_state.get("prop_estimates", {}).get(target_station)

    st.subheader(f"Previsione Curva a 6 Ore — {target_station}")

    # Chiavi dedicate per stazione corrente ('df_reda', 'df_pieve', 'df_mezzano')
    df_key = f"df_{active_slug}"
    base_key = f"df_{active_slug}_base"
    ver_key = f"editor_ver_{active_slug}"
    paste_key = f"paste_{active_slug}"

    obs_series: Optional[pd.Series] = None
    ignored_cells: List[str] = []

    # Layout affiancato: tabella compatta a sinistra, riquadri integrazione + KPI a destra; grafico sotto
    col_tbl, col_cards = st.columns([1.15, 1.85], gap="large")

    with col_tbl:
        if input_mode == "📝 Tabella editabile":
            c_info, c_reset = st.columns([2.2, 1.3], vertical_alignment="center")
            with c_info:
                st.caption(
                    f"Livelli **{target_station}** (virgola `3,45` o punto `3.45`; min **{MIN_VALID_POINTS}**)."
                )
            with c_reset:
                if st.button(f"🗑️ Svuota {target_station}", width="stretch"):
                    st.session_state[df_key] = build_empty_input_table(n_quarters)
                    st.session_state[base_key] = st.session_state[df_key].copy()
                    st.session_state[ver_key] += 1
                    st.rerun()

            edited_df = st.data_editor(
                st.session_state[base_key],
                column_config={
                    "Data/Ora": st.column_config.TextColumn(
                        "Data/Ora",
                        width="medium",
                        help="Orario della misura (formato YYYY-MM-DD HH:MM oppure GG/MM/AAAA HH:MM).",
                    ),
                    "Livello idrometrico (m)": st.column_config.TextColumn(
                        "Livello idrometrico (m)",
                        width="small",
                        help="Accetta sia virgola (es. 3,45) sia punto (es. 3.45). Celle vuote ignorate.",
                    ),
                },
                num_rows="dynamic",
                width="stretch",
                height=395 if n_quarters == 12 else 335,
                key=f"single_editor_{df_key}_{st.session_state[ver_key]}",
            )
            # Persiste sempre nella chiave canonica separata ('df_reda', 'df_pieve', 'df_mezzano')
            st.session_state[df_key] = edited_df.copy()
            obs_series, ignored_cells = editor_df_to_series(edited_df)

        else:
            st.caption(
                f"Incolla i livelli recenti di **{target_station}** (1 valore per riga a 15 min oppure `Data/Ora; Livello`)."
            )
            pasted_text = st.text_area(
                f"Valori recenti — {target_station}:",
                value=st.session_state[paste_key],
                placeholder="Esempio:\n4,20\n4,35\n4,52\n4,70\n4,91\n5,10\n5,28\n5,45",
                height=300,
                key=f"paste_widget_{paste_key}",
            )
            st.session_state[paste_key] = pasted_text
            if pasted_text.strip():
                obs_series, ignored_cells = parse_pasted_univariate_text(pasted_text)

        if ignored_cells:
            st.warning(
                f"Celle non valide ignorate: {', '.join(ignored_cells[:4])}"
                + ("..." if len(ignored_cells) > 4 else "")
            )

    n_valid = 0 if obs_series is None else len(obs_series)
    forecast_df: Optional[pd.DataFrame] = None
    summary: Optional[dict] = None
    forecast_err: Optional[str] = None
    use_upstream_constraint = False
    selected_upstream_weight: Optional[float] = None

    with col_cards:
        # --- PANNELLO INTEGRAZIONE MONTE -> VALLE (PESO AUTOMATICO + SLIDER REGOLABILE) ---
        if prop_est_for_target is not None:
            t_est_lbl = (
                prop_est_for_target["time"].strftime("%d/%m/%Y %H:%M")
                if prop_est_for_target.get("time") is not None
                else "orario non specificato"
            )
            auto_w_float, auto_w_reason = compute_auto_upstream_weight(
                prop_est_for_target,
                n_local_obs=max(MIN_VALID_POINTS, n_valid),
            )
            auto_w_pct = int(round(auto_w_float * 100))

            slider_key = f"upstream_weight_pct_{target_station}"
            last_auto_key = f"last_auto_weight_pct_{target_station}"

            # Inizializza o aggiorna automaticamente lo slider finché l'utente resta in modalità Auto
            if slider_key not in st.session_state:
                st.session_state[slider_key] = auto_w_pct
                st.session_state[last_auto_key] = auto_w_pct
            elif st.session_state.get(last_auto_key) != auto_w_pct:
                if st.session_state[slider_key] == st.session_state.get(last_auto_key):
                    st.session_state[slider_key] = auto_w_pct
                st.session_state[last_auto_key] = auto_w_pct

            with st.container(border=True):
                b_left, b_right = st.columns([2.2, 1.5], vertical_alignment="center")
                with b_left:
                    st.markdown(
                        f"🔗 **Stima Monte → Valle ({target_station})**: "
                        f"**{fmt_it(prop_est_for_target['level_m'])} m** alle **{t_est_lbl}** "
                        f"_(origine: {prop_est_for_target.get('stazioni_guida', 'Rete di monte')})_"
                    )
                with b_right:
                    use_upstream_constraint = st.toggle(
                        "Integra Monte → Valle",
                        value=True,
                        key=f"toggle_upstream_constraint_{target_station}",
                        help="Se attivo, fonde la curva locale con la stima di monte secondo il peso selezionato sotto.",
                    )

                if use_upstream_constraint:
                    sl_col, mode_col = st.columns([2.1, 1.5], vertical_alignment="center")
                    with sl_col:
                        w_pct = st.slider(
                            "Influenza Monte → Valle (%) — 0% locale · 50% media · 100% monte",
                            min_value=0,
                            max_value=100,
                            step=5,
                            key=slider_key,
                            format="%d%%",
                        )
                    with mode_col:
                        is_auto_mode = (w_pct == auto_w_pct)
                        if is_auto_mode:
                            st.markdown(
                                f"✨ **Auto: {auto_w_pct}%**  \n"
                                f"<span style='font-size:0.80rem; color:#475569;'>"
                                f"Monte {w_pct}% / Locale {100 - w_pct}% ({auto_w_reason})</span>",
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                f"🎛️ **Manuale: {w_pct}%**  \n"
                                f"<span style='font-size:0.80rem; color:#475569;'>"
                                f"Monte {w_pct}% / Locale {100 - w_pct}% (Auto: {auto_w_pct}%)</span>",
                                unsafe_allow_html=True,
                            )
                            def _reset_auto_slider(s_key: str, la_key: str, val_pct: int) -> None:
                                st.session_state[s_key] = val_pct
                                st.session_state[la_key] = val_pct

                            st.button(
                                f"↺ Ripristina Auto ({auto_w_pct}%)",
                                key=f"reset_auto_w_{target_station}",
                                width="stretch",
                                on_click=_reset_auto_slider,
                                args=(slider_key, last_auto_key, auto_w_pct),
                            )

                    selected_upstream_weight = w_pct / 100.0
        else:
            st.caption(
                "ℹ️ Nessun picco inserito nella Scheda 1 (Propagazione Monte → Valle) per questa stazione: "
                "il modello opera in modalità univariata autonoma."
            )

        # --- RIQUADRI KPI AFFIANCATI ALLA TABELLA (GRIGLIA 2x2) ---
        single_fc_cache_key = f"single_fc_cache_{active_slug}"
        single_fc_bundle = None

        if obs_series is None or n_valid < MIN_VALID_POINTS:
            st.session_state.pop(single_fc_cache_key, None)
            if n_valid == 0:
                st.info(
                    f"Inserisci almeno **{MIN_VALID_POINTS} valori validi** (consigliati 6–12) nella tabella a sinistra "
                    f"per **{target_station}** (valori validi finora: **0/{MIN_VALID_POINTS}**). "
                    "Puoi digitare con la virgola (`3,45`) o con il punto (`3.45`)."
                )
            else:
                st.warning(
                    f"Servono almeno **{MIN_VALID_POINTS} punti validi** per calcolare la previsione "
                    f"(attualmente inseriti: **{n_valid}/{MIN_VALID_POINTS}**). Aggiungi ancora **{MIN_VALID_POINTS - n_valid}** misura/e."
                )
        else:
            try:
                active_upstream_target = (
                    prop_est_for_target
                    if (prop_est_for_target is not None and use_upstream_constraint)
                    else None
                )
                upstream_sig = (
                    (
                        active_upstream_target["level_m"],
                        active_upstream_target["time"].value if active_upstream_target.get("time") is not None else None,
                        active_upstream_target.get("stazioni_guida"),
                    )
                    if active_upstream_target is not None
                    else None
                )
                fc_key = (
                    target_station,
                    tuple((ts.value, float(val)) for ts, val in obs_series.items()),
                    upstream_sig,
                    selected_upstream_weight,
                    bool(input_is_utc),
                    bool(show_ci),
                    bool(show_parabola),
                    bool(show_hist_peaks),
                    bool(show_alert_thresholds),
                )
                cached_fc = st.session_state.get(single_fc_cache_key)
                if cached_fc is None or cached_fc.get("key") != fc_key:
                    forecast_df, summary = predict_univariate_6h(
                        bundle,
                        target_station,
                        obs_series,
                        upstream_peak_target=active_upstream_target,
                        upstream_weight=selected_upstream_weight,
                    )
                    fig = create_univariate_figure(
                        obs_series=obs_series,
                        forecast_df=forecast_df,
                        summary=summary,
                        target_station=target_station,
                        input_is_utc=input_is_utc,
                        show_ci=show_ci,
                        show_parabola=show_parabola,
                        show_hist_peaks=show_hist_peaks,
                        peaks_summary=peaks_summary,
                        show_alert_thresholds=show_alert_thresholds,
                    )
                    is_coupled_tmp = bool(summary.get("upstream_constraint", {}).get("applied", False))
                    tbl_dict = {
                        "Data/Ora": forecast_df.index.strftime("%d/%m/%Y %H:%M"),
                        "Orizzonte (min)": forecast_df["orizzonte_min"].values,
                        "Livello Previsto (m)": [fmt_it(v) for v in forecast_df["livello_previsto_m"]],
                        "Minimo Previsto (m)": [fmt_it(v) for v in forecast_df["banda_min_m"]],
                        "Massimo Previsto (m)": [fmt_it(v) for v in forecast_df["banda_max_m"]],
                        "Banda (±m)": [f"±{fmt_it(v)}" for v in forecast_df["semiampiezza_m"]],
                    }
                    if is_coupled_tmp and "livello_autonomo_m" in forecast_df.columns:
                        tbl_dict["Univariato Autonomo (m)"] = [fmt_it(v) for v in forecast_df["livello_autonomo_m"]]
                    tbl_dict["Parabola Semplice (m)"] = [fmt_it(v) for v in forecast_df["parabola_semplice_m"]]
                    display_tbl_df = pd.DataFrame(tbl_dict)

                    export_df = forecast_df.copy()
                    export_df.index = export_df.index.strftime("%d/%m/%Y %H:%M")
                    export_df = export_df.rename(
                        columns={
                            "livello_previsto_m": "Livello Previsto (m)",
                            "livello_autonomo_m": "Univariato Autonomo (m)",
                            "banda_min_m": "Minimo Previsto (m)",
                            "banda_max_m": "Massimo Previsto (m)",
                            "semiampiezza_m": "Banda (±m)",
                            "parabola_semplice_m": "Parabola Semplice (m)",
                            "orizzonte_min": "Orizzonte (min)",
                        }
                    )
                    csv_out = export_df.to_csv(sep=";", decimal=",").encode("utf-8-sig")

                    cached_fc = {
                        "key": fc_key,
                        "forecast_df": forecast_df,
                        "summary": summary,
                        "fig": fig,
                        "display_tbl_df": display_tbl_df,
                        "csv_out": csv_out,
                    }
                    st.session_state[single_fc_cache_key] = cached_fc

                single_fc_bundle = cached_fc
                forecast_df = cached_fc["forecast_df"]
                summary = cached_fc["summary"]

                up_info = summary.get("upstream_constraint", {})
                is_coupled = bool(up_info.get("applied", False))
                if is_coupled and up_info.get("note"):
                    st.info(f"ℹ️ {up_info['note']}")

                vel = summary["velocity_m_per_h"]
                acc = summary["acceleration_m_per_h2"]
                pk_main_t, pk_sub_t = format_peak_time(summary["forecast_peak_time"], input_is_utc)

                w_used_pct = int(round(100.0 * float(up_info.get("weight_used", 0.0)))) if is_coupled else 0
                peak_card_cls = "coupled" if is_coupled else "peak"
                peak_card_title = (
                    f"Picco previsto (Monte {w_used_pct}% / Locale {100 - w_used_pct}%)"
                    if is_coupled
                    else "Picco previsto (prossime 6h)"
                )
                peak_sub_line2 = (
                    f"Locale: <b>{fmt_it(summary['autonomous_peak_m'])} m</b> · "
                    f"Monte: <b>{fmt_it(up_info.get('target_level_m'))} m</b>"
                    if is_coupled
                    else f"Inerzia vs parabola: <b>{fmt_it(summary['delta_peak_vs_parabola_m'], signed=True)} m</b>"
                )

                single_kpis = [
                    f'<div class="kpi-card">'
                    f'<div class="kpi-label">Livello attuale ({summary["last_obs_time"].strftime("%H:%M")})</div>'
                    f'<div class="kpi-value">{fmt_it(summary["last_obs_level_m"])} m</div>'
                    f'<div class="kpi-sub">Velocità (dH/dt): <b>{fmt_it(vel, signed=True)} m/h</b><br>'
                    f'Accelerazione (d²H/dt²): <b>{fmt_it(acc, signed=True)} m/h²</b></div>'
                    f'</div>',
                    f'<div class="kpi-card {peak_card_cls}">'
                    f'<div class="kpi-label">{peak_card_title}</div>'
                    f'<div class="kpi-value">{fmt_it(summary["forecast_peak_m"])} m</div>'
                    f'<div class="kpi-sub">Banda: <b>{fmt_it(summary["forecast_peak_min_m"])} – {fmt_it(summary["forecast_peak_max_m"])} m</b> '
                    f'(±{fmt_it(summary["forecast_peak_hw_m"])} m)<br>{peak_sub_line2}</div>'
                    f'</div>',
                    f'<div class="kpi-card time">'
                    f'<div class="kpi-label">Orario stimato del picco</div>'
                    f'<div class="kpi-value" style="font-size:1.38rem;">{pk_main_t}</div>'
                    f'<div class="kpi-sub">{pk_sub_t}<br>'
                    f'Arrivo: <b>{format_lead_time(summary["forecast_peak_lead_min"])}</b></div>'
                    f'</div>',
                    f'<div class="kpi-card">'
                    f'<div class="kpi-label">Stato onda di piena</div>'
                    f'<div class="kpi-value" style="font-size:1.05rem; white-space:normal;">{summary["phase"]}</div>'
                    f'<div class="kpi-sub">Osservazioni valide: <b>{summary["n_obs_used"]} step (15 min)</b><br>'
                    f'Variazione al picco: <b>{fmt_it(summary["delta_to_peak_m"], signed=True)} m</b></div>'
                    f'</div>',
                ]
                st.markdown(f'<div class="kpi-grid two-by-two">{"".join(single_kpis)}</div>', unsafe_allow_html=True)
            except Exception as exc:
                forecast_err = str(exc)
                st.error(f"Impossibile calcolare la previsione: {forecast_err}")

    # --- GRAFICO A TUTTA LARGHEZZA SOTTO TABELLA E RIQUADRI ---
    if single_fc_bundle is not None and forecast_err is None:
        summary = single_fc_bundle["summary"]
        st.divider()
        st.plotly_chart(single_fc_bundle["fig"], width="stretch")

        with st.expander("📋 Tabella numerica della previsione a 6 ore (24 passi da 15 minuti)", expanded=False):
            st.dataframe(single_fc_bundle["display_tbl_df"], width="stretch", hide_index=True)
            st.download_button(
                label="⬇️ Scarica previsione 6h (CSV formato italiano)",
                data=single_fc_bundle["csv_out"],
                file_name=f"previsione_{target_station.lower().replace(' ', '_')}_{summary['last_obs_time'].strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
            )


# ===========================================================================
# SCHEDA 3: CALIBRAZIONE MODELLO (CSV STORICI — SOLA LETTURA, PRE-CALCOLATA IN RAM)
# ===========================================================================
with tab_calib:
    st.subheader(f"🧪 Calibrazione sui {len(loaded_event_names)} CSV Storici Arpae-SIMC")
    st.markdown(
        f"Eventi caricati automaticamente (`glob.glob('*.csv')`): "
        f"**{', '.join(loaded_event_names)}** (`{', '.join(discovered_csv_names)}`)."
    )

    st.markdown("### 1. Onde Storiche Peak-to-Peak Estratte (Scheda 1)")
    if not wave_df_cached.empty:
        st.dataframe(wave_df_cached, width="stretch", hide_index=True)
        st.caption("Nota: `*` indica misura interrotta da blackout sensore (esclusa dal calcolo di Δt e regressione).")

    st.divider()
    st.markdown("### 2. Calibrazione Modello Univariato 6h — Reda, Pieve Cesato & Mezzano (Scheda 2)")
    for st_name in SINGLE_STATIONS:
        m_st = metrics_data.get(st_name)
        if not m_st:
            continue
        st.markdown(f"#### {st_name}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Incremento picco vs parabola", f"{fmt_it(m_st['mean_lift_vs_parabola_m'], signed=True)} m", "Target: ~ +0,50 m")
        c2.metric("Ritardo picco vs parabola", f"{m_st['mean_delay_vs_parabola_min']:+d} min", "Target: ~ +60 min (4 step)")
        c3.metric("LOEO RMSE (+2h)", f"{fmt_it(m_st['rmse_2h'])} m", "Banda: ±0,25 m")
        c4.metric("LOEO RMSE (+6h)", f"{fmt_it(m_st['rmse_6h'])} m", "Banda: ±0,45 m")

        df_cal = calib_tables_cached.get(st_name)
        if df_cal is not None and not df_cal.empty:
            st.dataframe(df_cal, width="stretch", hide_index=True)
