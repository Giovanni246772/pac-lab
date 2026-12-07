#!/usr/bin/env python3
"""Dashboard locale per simulare e confrontare la strategia PAC."""
import contextlib
import io
import itertools
import json
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import finanza as engine
import pattern_learning as patterns


st.set_page_config(page_title="PAC Lab", layout="wide")
st.markdown(
    """
    <style>
    .block-container { max-width: 1440px; padding-top: 2rem; }
    [data-testid="stMetric"] { border-left: 3px solid #197a69; padding-left: 12px; }
    div[data-testid="stMetricLabel"] { color: #60716d; }
    .notice { color: #273532; border-left: 3px solid #d99035; padding: 8px 14px; background: #fff8ed; }
    </style>
    """,
    unsafe_allow_html=True,
)


def allena(mensili, cfg):
    warm = 12
    n = len(mensili) - warm
    if n < 12:
        raise ValueError("Servono almeno 24 mesi per allenare e verificare la strategia.")
    split = warm + int(0.7 * n)
    griglia = itertools.product([3, 6, 9, 12], [6, 8, 10, 12], [0.10, 0.15, 0.20, 0.30])
    risultati = []
    for momentum, media, peso in griglia:
        params = {"mesi_momentum": momentum, "mesi_media": media, "peso_satellite": peso}
        score = engine.metriche(engine.backtest(mensili, cfg, params, warm, split))["score"]
        risultati.append((score, params))

    risultati.sort(key=lambda result: -result[0])
    migliore = risultati[0][1]
    base = {**engine.DEFAULT_PARAMS, "peso_satellite": 0.0}
    test_agente = engine.backtest(mensili, cfg, migliore, split)
    test_base = engine.backtest(mensili, cfg, base, split)
    batte_base = engine.metriche(test_agente)["score"] > engine.metriche(test_base)["score"]
    salvati = migliore if batte_base else {**migliore, "peso_satellite": 0.0}
    classifica = pd.DataFrame(
        [
            {
                "Punteggio": score,
                "Momentum (mesi)": params["mesi_momentum"],
                "Media (mesi)": params["mesi_media"],
                "Peso satellite": params["peso_satellite"],
            }
            for score, params in risultati[:8]
        ]
    )
    return migliore, salvati, batte_base, test_agente, test_base, classifica


def curva_rendimento(mensili, risultato, nome, colore):
    rendimenti = np.asarray(risultato["twr"], dtype=float)
    valori = np.concatenate(([100.0], 100 * np.cumprod(1 + rendimenti)))
    date = mensili.index[: len(valori)]
    if isinstance(date, pd.PeriodIndex):
        date = date.to_timestamp()
    return go.Scatter(
        x=date,
        y=valori,
        mode="lines",
        name=nome,
        line={"color": colore, "width": 2.5},
        hovertemplate="%{x|%b %Y}<br>Indice %{y:.1f}<extra>%{fullData.name}</extra>",
    )


def euro(valore):
    return f"€{valore:,.2f}"


cfg_default = engine.carica_json(engine.CFG_FILE, engine.DEFAULT_CFG)
params_default = engine.carica_json(engine.MODEL_FILE, engine.DEFAULT_PARAMS)
st.sidebar.header("Impostazioni")
fonte = st.sidebar.radio("Dati", ["Demo", "Storici scaricati"], horizontal=True)
demo = fonte == "Demo"
core = st.sidebar.text_input("ETF principale", value=cfg_default["core"])
satelliti = st.sidebar.text_input("ETF satellite (separati da virgola)", ", ".join(cfg_default["satellite"]))
capitale = st.sidebar.number_input("Capitale iniziale (€)", min_value=0.0, value=float(cfg_default["capitale_iniziale"]), step=50.0)
pac = st.sidebar.number_input("Versamento mensile (€)", min_value=0.0, value=float(cfg_default["pac_mensile"]), step=10.0)
commissione = st.sidebar.number_input("Commissione per ordine (€)", min_value=0.0, value=float(cfg_default["commissione_ordine"]), step=0.5)
peso_pct = st.sidebar.slider("Peso satellite (%)", 0, 40, int(params_default["peso_satellite"] * 100), 5)
momentum = st.sidebar.slider("Momentum (mesi)", 3, 12, int(params_default["mesi_momentum"]))
media = st.sidebar.slider("Media mobile (mesi)", 6, 12, int(params_default["mesi_media"]))

cfg = {
    **cfg_default,
    "core": core.strip(),
    "satellite": [item.strip() for item in satelliti.split(",") if item.strip()],
    "capitale_iniziale": capitale,
    "pac_mensile": pac,
    "commissione_ordine": commissione,
}
params = {"peso_satellite": peso_pct / 100, "mesi_momentum": momentum, "mesi_media": media}

if st.sidebar.button("Salva impostazioni", width="stretch"):
    engine.CFG_FILE.write_text(json.dumps(cfg, indent=2))
    engine.MODEL_FILE.write_text(json.dumps(params, indent=2))
    st.sidebar.success("Impostazioni salvate")

if st.sidebar.button("Scarica prezzi Yahoo Finance", width="stretch"):
    log = io.StringIO()
    try:
        with st.spinner("Download dei prezzi in corso..."):
            with contextlib.redirect_stdout(log):
                engine.scarica(cfg)
        st.session_state["download_log"] = log.getvalue()
        st.session_state["download_error"] = None
    except Exception as exc:
        st.session_state["download_error"] = str(exc)

st.title("PAC Lab")
st.caption("Simulazione e verifica di una strategia quantitativa su dati storici.")
st.markdown(
    '<div class="notice">Simulazioni a scopo educativo: non sono previsioni, raccomandazioni finanziarie o ordini reali.</div>',
    unsafe_allow_html=True,
)
if st.session_state.get("download_log"):
    with st.expander("Risultato download"):
        st.code(st.session_state["download_log"])
if st.session_state.get("download_error"):
    st.error(f"Download non riuscito: {st.session_state['download_error']}")

try:
    mensili = engine.carica_mensili(cfg, demo=demo)
except (SystemExit, ValueError, KeyError) as exc:
    st.error(str(exc) if demo else "Nessun dato storico: scarica prima i prezzi dalla barra laterale.")
    st.stop()
if mensili.empty or cfg["core"] not in mensili.columns:
    st.error("I dati non contengono l'ETF principale selezionato. Controlla ticker e dati scaricati.")
    st.stop()

base_result = engine.backtest(mensili, cfg, {**params, "peso_satellite": 0.0})
agente_result = engine.backtest(mensili, cfg, params)
base_metriche = engine.metriche(base_result)
agente_metriche = engine.metriche(agente_result)
ultimo_mese = mensili.index[-1]
panoramica, allenamento, segnale_tab, visione = st.tabs(
    ["Panoramica", "Allenamento", "Segnale", "Screenshot"]
)

with panoramica:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Versato", euro(agente_result["versato"]))
    col2.metric("Valore simulato", euro(agente_result["valore"]))
    col3.metric("Rendimento annuo", f"{agente_metriche['rend_annuo']:.1%}")
    col4.metric("Massimo drawdown", f"{agente_metriche['max_drawdown']:.1%}")
    st.subheader("Confronto storico")
    st.caption(f"Dati fino a {ultimo_mese}; indice normalizzato a 100.")
    figura = go.Figure()
    figura.add_trace(curva_rendimento(mensili, base_result, "Solo ETF principale", "#d58b32"))
    figura.add_trace(curva_rendimento(mensili, agente_result, "Strategia agente", "#197a69"))
    figura.update_layout(
        height=390,
        margin={"l": 10, "r": 10, "t": 20, "b": 10},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.08, "x": 0},
        yaxis_title="Indice (inizio = 100)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(figura)
    col1, col2 = st.columns(2)
    col1.metric("Solo ETF: valore netto stimato", euro(base_result["netto"]))
    col2.metric("Agente: valore netto stimato", euro(agente_result["netto"]))

with allenamento:
    st.subheader("Ricerca dei parametri")
    st.write(
        "Confronta 64 combinazioni sul primo 70% dei dati; il restante 30% resta separato "
        "per verificare la strategia scelta. Il punteggio considera rendimento e drawdown."
    )
    st.caption("È ottimizzazione su dati passati, non apprendimento automatico né previsione del mercato.")
    if len(mensili) < 60:
        st.warning("Meno di 5 anni di dati: il confronto è particolarmente fragile.")
    if st.button("Allena e verifica", type="primary"):
        try:
            with st.spinner("Confronto delle strategie..."):
                st.session_state["training_result"] = {
                    "risultato": allena(mensili, cfg),
                    "demo": demo,
                    "cfg": dict(cfg),
                    "periodo": str(mensili.index[0]) + " - " + str(mensili.index[-1]),
                }
        except ValueError as exc:
            st.error(str(exc))
    training = st.session_state.get("training_result")
    if training is not None and not isinstance(training, dict):
        st.session_state.pop("training_result", None)
        training = None
    if training:
        migliore, salvati, batte_base, test_agente, test_base, classifica = training["risultato"]
        st.dataframe(classifica, hide_index=True, width="stretch")
        st.write(f"Parametri migliori trovati: `{migliore}`")
        if batte_base:
            st.success("Nel periodo di verifica supera il riferimento secondo il punteggio scelto.")
        else:
            st.warning("Non supera il riferimento: il peso satellite salvato è stato azzerato.")
        training_corrente = (
            training["demo"] == demo
            and training["cfg"] == cfg
            and training["periodo"] == str(mensili.index[0]) + " - " + str(mensili.index[-1])
        )
        if training["demo"] or demo:
            st.info("L'allenamento demo non viene salvato. Usa dati storici per conservare i parametri.")
        elif not training_corrente:
            st.warning("La fonte o le impostazioni sono cambiate: riallena prima di salvare questi parametri.")
        elif st.button("Salva parametri verificati", key="save_trained_params"):
            engine.MODEL_FILE.write_text(json.dumps(salvati, indent=2))
            st.success(f"Parametri salvati in {engine.MODEL_FILE.name}.")
        col1, col2 = st.columns(2)
        col1.metric("Test agente: valore netto", euro(test_agente["netto"]))
        col2.metric("Test riferimento: valore netto", euro(test_base["netto"]))

with segnale_tab:
    st.subheader("Segnale dell'ultimo mese disponibile")
    st.caption(f"Calcolato sui dati mensili fino a {ultimo_mese}.")
    segnale = engine.segnale_satellite(mensili, cfg, params) if params["peso_satellite"] > 0 else None
    st.metric("Satellite selezionato dalla regola", segnale or "Nessuno")
    if segnale:
        st.write(f"Momentum positivo sugli ultimi {momentum} mesi e prezzo sopra la media mobile di {media} mesi.")
    else:
        st.write("La regola non trova un satellite con trend positivo; la quota resta liquida nella simulazione.")
    st.info("È un indicatore storico, non una previsione né un ordine. L'app non si collega al broker.")

with visione:
    patterns.initialize()
    paper_notice = st.session_state.pop("paper_notice", None)
    if paper_notice:
        st.success(paper_notice)
    st.subheader("Archivio visivo e paper trading")
    st.caption(
        "Usa screenshot ritagliati sulla sola area del grafico e mantieni lo stesso layout. "
        "Il classificatore confronta pixel, ticker e timeframe: è un prototipo sperimentale."
    )
    with st.form("chart_example_form", clear_on_submit=True):
        upload = st.file_uploader("Screenshot del grafico", type=["png", "jpg", "jpeg"])
        ticker_img = st.text_input("Ticker dell'immagine", value=cfg["core"]).strip().upper()
        timeframe_img = st.selectbox("Timeframe", ["1m", "5m", "15m", "1h", "4h", "1d", "1w"])
        chart_date = st.date_input("Data dello screenshot", value=date.today())
        label_text = st.selectbox(
            "Esito conosciuto",
            ["Da valutare", "Profittevole", "Non profittevole"],
        )
        has_return = st.checkbox("Inserisco anche il rendimento realizzato")
        known_return = st.number_input("Rendimento realizzato (%)", value=0.0, disabled=not has_return)
        save_chart = st.form_submit_button("Archivia e analizza", type="primary")

    if save_chart:
        if upload is None:
            st.error("Seleziona prima uno screenshot.")
        elif len(upload.getvalue()) > 8 * 1024 * 1024:
            st.error("Lo screenshot supera il limite di 8 MB.")
        else:
            image_bytes = upload.getvalue()
            outcome = {"Profittevole": 1, "Non profittevole": 0}.get(label_text)
            return_pct = known_return if has_return else None
            try:
                patterns.image_features(image_bytes)
                example_id = patterns.add_example(
                    ticker_img,
                    timeframe_img,
                    chart_date.isoformat(),
                    image_bytes,
                    outcome=outcome,
                    return_pct=return_pct,
                )
                prediction = None
                if outcome is None:
                    prediction = patterns.classify(
                        image_bytes, ticker_img, timeframe_img, exclude_id=example_id
                    )
                st.session_state["latest_chart_analysis"] = {
                    "id": example_id,
                    "image": image_bytes,
                    "ticker": ticker_img,
                    "timeframe": timeframe_img,
                    "outcome": outcome,
                    "prediction": prediction,
                    "source": "manual" if outcome is not None else "pending",
                }
            except Exception as exc:
                st.error(f"Immagine non valida o archivio non disponibile: {exc}")

    example_counts = patterns.counts(ticker_img, timeframe_img)
    count_profit, count_loss = st.columns(2)
    count_profit.metric("Esempi profittevoli", example_counts[1])
    count_loss.metric("Esempi non profittevoli", example_counts[0])

    latest = st.session_state.get("latest_chart_analysis")
    if latest and latest["ticker"] == ticker_img and latest["timeframe"] == timeframe_img:
        st.image(latest["image"], caption=f"{latest['ticker']} · {latest['timeframe']}")
        if latest["outcome"] is not None:
            if latest.get("source") == "paper":
                st.success("Esito della posizione virtuale aggiunto al dataset.")
            else:
                st.success("Screenshot archiviato con l'esito che hai indicato.")
        else:
            prediction = latest["prediction"]
            if not prediction["ready"]:
                st.info(
                    "Per confrontare i pattern servono almeno 3 esempi per ciascun esito "
                    "dello stesso ticker e timeframe."
                )
            else:
                share = prediction["profitable_share"]
                st.metric("Vicini visivi con esito profittevole", f"{share:.0%}")
                st.caption(
                    f"Voto dei {prediction['neighbors']} screenshot più simili; non è una probabilità di guadagno."
                )
                if prediction["prediction"] == 1:
                    st.success("Il pattern somiglia maggiormente a esempi etichettati profittevoli.")
                    wallet = patterns.wallet_summary()
                    if latest.get("trade_id"):
                        st.info("Per questo screenshot l'operazione virtuale è già stata registrata.")
                    elif wallet["cash_eur"] > 0:
                        with st.form(f"paper_buy_{latest['id']}"):
                            amount = st.number_input(
                                "Importo virtuale (€)",
                                min_value=0.01,
                                max_value=float(wallet["cash_eur"]),
                                value=min(100.0, float(wallet["cash_eur"])),
                                step=10.0,
                            )
                            entry_price = st.number_input(
                                "Prezzo di ingresso (€)", min_value=0.0001, value=1.0, format="%.4f"
                            )
                            open_virtual = st.form_submit_button("Simula acquisto")
                        if open_virtual:
                            try:
                                trade_id = patterns.open_paper_trade(latest["id"], amount, entry_price)
                                latest["trade_id"] = trade_id
                                st.session_state["latest_chart_analysis"] = latest
                                st.session_state["paper_notice"] = "Posizione virtuale aperta."
                                st.rerun()
                            except ValueError as exc:
                                st.error(str(exc))
                    else:
                        st.warning("Il conto virtuale non ha liquidità disponibile.")
                elif prediction["prediction"] == 0:
                    st.warning("Il pattern somiglia maggiormente a esempi etichettati non profittevoli.")
                else:
                    st.warning("Gli esempi simili non danno un risultato abbastanza concorde.")

    st.divider()
    st.subheader("Conto virtuale")
    wallet = patterns.wallet_summary()
    cash_col, invested_col, initial_col = st.columns(3)
    cash_col.metric("Liquidità", euro(wallet["cash_eur"]))
    invested_col.metric("Investito (prezzo d'ingresso)", euro(wallet["invested_eur"]))
    initial_col.metric("Capitale iniziale", euro(wallet["initial_eur"]))
    st.caption("P&L virtuale lordo: commissioni, imposte e variazioni non sono conteggiate finché non inserisci un prezzo di uscita.")

    with st.form("reset_paper_wallet"):
        new_initial = st.number_input(
            "Nuovo capitale virtuale (€)", min_value=1.0, value=float(wallet["initial_eur"]), step=100.0
        )
        reset_account = st.form_submit_button("Reimposta conto virtuale")
    if reset_account:
        try:
            patterns.reset_wallet(new_initial)
            st.session_state["paper_notice"] = "Conto virtuale reimpostato."
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))

    positions = patterns.open_positions()
    if positions:
        positions_by_id = {row["id"]: row for row in positions}
        st.dataframe(pd.DataFrame([dict(row) for row in positions]), width="stretch")
        with st.form("close_paper_position"):
            selected_trade = st.selectbox(
                "Posizione da chiudere",
                list(positions_by_id),
                format_func=lambda trade_id: (
                    f"#{trade_id} {positions_by_id[trade_id]['ticker']} · "
                    f"{positions_by_id[trade_id]['timeframe']}"
                ),
            )
            exit_price = st.number_input(
                "Prezzo di uscita (€)",
                min_value=0.0001,
                value=float(positions_by_id[selected_trade]["entry_price"]),
                format="%.4f",
            )
            close_virtual = st.form_submit_button("Chiudi posizione virtuale")
        if close_virtual:
            try:
                result_pct, result_outcome = patterns.close_paper_trade(selected_trade, exit_price)
                label_result = "profittevole" if result_outcome else "non profittevole"
                latest = st.session_state.get("latest_chart_analysis")
                if latest and latest.get("trade_id") == selected_trade:
                    latest["outcome"] = result_outcome
                    latest["return_pct"] = result_pct
                    latest["source"] = "paper"
                    latest["prediction"] = None
                    st.session_state["latest_chart_analysis"] = latest
                st.session_state["paper_notice"] = (
                    f"Posizione chiusa: {result_pct:+.2f}%, etichetta {label_result}."
                )
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    else:
        st.caption("Nessuna posizione virtuale aperta.")

    recent = patterns.recent_examples()
    if recent:
        tabella = pd.DataFrame([dict(row) for row in recent])
        tabella["Esito"] = tabella["outcome"].map({1: "Profittevole", 0: "Non profittevole"}).fillna("Da valutare")
        st.subheader("Screenshot archiviati")
        st.dataframe(
            tabella[["id", "ticker", "timeframe", "chart_date", "Esito", "return_pct"]],
            hide_index=True,
            width="stretch",
        )