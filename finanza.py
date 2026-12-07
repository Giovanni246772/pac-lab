#!/usr/bin/env python3
"""
AGENTE PAC - assistente di investimento (a scopo educativo)

Cosa fa:
  - scarica i prezzi degli ETF (Yahoo Finance)
  - simula (backtest) la strategia con PAC, commissioni, tasse italiane (26%) e bollo (0,2%)
  - si "allena": cerca i parametri migliori su dati passati e li verifica su dati MAI visti
  - ogni mese ti dice quali ordini fare (non esegue nulla da solo)

Comandi:  init | scarica | backtest | allena | consiglia | stato
Aggiungi --demo per provare tutto con dati finti, senza internet.
"""
import argparse
import copy
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).parent
CFG_FILE = BASE / "config.json"
MODEL_FILE = BASE / "modello.json"
STATE_FILE = BASE / "portafoglio.json"
DATA_DIR = BASE / "dati"

# Verifica sempre i ticker su Yahoo Finance prima di usarli.
DEFAULT_CFG = {
    "core": "EUNL.DE",                                  # ETF azionario globale (motore del piano)
    "satellite": ["IS3N.DE", "4GLD.DE", "IUSN.DE"],     # candidati per la parte "tattica"
    "capitale_iniziale": 200.0,
    "pac_mensile": 25.0,
    "commissione_ordine": 0.0,       # euro per ordine (metti quella del tuo broker)
    "tassa_plusvalenze": 0.26,
    "bollo_annuo": 0.002,
    "interesse_liquidita_annuo": 0.0,
    "ordine_minimo": 10.0,           # ordini sotto questa cifra vengono rimandati
}
DEFAULT_PARAMS = {"peso_satellite": 0.15, "mesi_momentum": 6, "mesi_media": 10}


# ----------------------------------------------------------------- utilita'
def carica_json(path, default):
    if path.exists():
        d = json.loads(path.read_text())
        return {**default, **d}
    return dict(default)


def euro(x):
    return f"{x:,.2f} EUR"


def tutti_ticker(cfg):
    return [cfg["core"]] + list(cfg["satellite"])


# ----------------------------------------------------------------- dati
def scarica(cfg):
    import yfinance as yf  # pip install yfinance
    DATA_DIR.mkdir(exist_ok=True)
    for t in tutti_ticker(cfg):
        h = yf.Ticker(t).history(period="max", auto_adjust=True)
        if h.empty:
            print(f"! Nessun dato per {t}: controlla il ticker su Yahoo Finance")
            continue
        s = h["Close"].copy()
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
        s.to_csv(DATA_DIR / f"{t}.csv", header=["Close"])
        print(f"{t}: {len(s)} giorni, dal {s.index[0].date()} al {s.index[-1].date()}")


def dati_demo(cfg, n=180):
    rng = np.random.default_rng(42)
    idx = pd.period_range("2011-01", periods=n, freq="M")
    mercato = rng.normal(0.006, 0.04, n)
    cols = {}
    for i, t in enumerate(tutti_ticker(cfg)):
        r = 0.8 * mercato + rng.normal(0.001 * (i == 0), 0.03, n)
        cols[t] = 100 * np.cumprod(1 + r)
    return pd.DataFrame(cols, index=idx)


def carica_mensili(cfg, demo=False):
    if demo:
        df = dati_demo(cfg)
    else:
        serie = {}
        for t in tutti_ticker(cfg):
            f = DATA_DIR / f"{t}.csv"
            if not f.exists():
                if t == cfg["core"]:
                    raise SystemExit("Dati mancanti: esegui prima  python agente.py scarica")
                continue
            s = pd.read_csv(f, index_col=0, parse_dates=True)["Close"]
            serie[t] = s.groupby(s.index.to_period("M")).last()
        df = pd.concat(serie, axis=1).sort_index()
    df = df.ffill()
    df = df.loc[df[cfg["core"]].first_valid_index():]
    return df


# ----------------------------------------------------------------- portafoglio
class Portafoglio:
    def __init__(self, cash=0.0, pos=None):
        self.cash = cash
        self.pos = pos or {}          # ticker -> {"q": quote, "cost": costo fiscale}
        self.tasse = 0.0
        self.commissioni = 0.0
        self.bollo = 0.0

    def valore(self, prezzi):
        return self.cash + sum(p["q"] * prezzi[t] for t, p in self.pos.items())

    def compra(self, t, eur, prezzo, fee, log):
        eur = min(eur, self.cash - fee)
        if eur <= 0:
            return
        p = self.pos.setdefault(t, {"q": 0.0, "cost": 0.0})
        p["q"] += eur / prezzo
        p["cost"] += eur
        self.cash -= eur + fee
        self.commissioni += fee
        log.append({"op": "COMPRA", "ticker": t, "eur": eur, "quote": eur / prezzo})

    def vendi(self, t, eur, prezzo, fee, aliquota, log):
        p = self.pos.get(t)
        if not p:
            return
        q = min(p["q"], eur / prezzo)
        incasso = q * prezzo
        base = p["cost"] * q / p["q"]
        tassa = max(0.0, incasso - base) * aliquota
        p["q"] -= q
        p["cost"] -= base
        self.cash += incasso - fee - tassa
        self.tasse += tassa
        self.commissioni += fee
        if p["q"] < 1e-9:
            del self.pos[t]
        log.append({"op": "VENDI", "ticker": t, "eur": incasso, "quote": q, "tassa": tassa})

    def netto_liquidazione(self, prezzi, aliquota):
        v = self.cash
        for t, p in self.pos.items():
            val = p["q"] * prezzi[t]
            v += val - max(0.0, val - p["cost"]) * aliquota
        return v

    def to_dict(self):
        return {"cash": self.cash, "pos": self.pos, "tasse": self.tasse,
                "commissioni": self.commissioni, "bollo": self.bollo}

    @staticmethod
    def from_dict(d):
        pf = Portafoglio(d["cash"], d["pos"])
        pf.tasse, pf.commissioni, pf.bollo = d.get("tasse", 0), d.get("commissioni", 0), d.get("bollo", 0)
        return pf


# ----------------------------------------------------------------- strategia (il "cervello")
def segnale_satellite(hist, cfg, p):
    """Sceglie il satellite col momentum migliore, solo se sopra la sua media mobile.
    Se nessuno e' in trend positivo restituisce None (la quota resta in liquidita')."""
    L, M = int(p["mesi_momentum"]), int(p["mesi_media"])
    migliore, mom_migliore = None, -9
    for t in cfg["satellite"]:
        if t not in hist.columns:
            continue
        s = hist[t].dropna()
        if len(s) < max(L, M) + 1:
            continue
        mom = s.iloc[-1] / s.iloc[-1 - L] - 1
        media = s.iloc[-M:].mean()
        if s.iloc[-1] > media and mom > 0 and mom > mom_migliore:
            migliore, mom_migliore = t, mom
    return migliore


def ribilancia(pf, prezzi, hist, cfg, p):
    """Decide e applica gli ordini del mese al portafoglio pf. Restituisce (segnale, log)."""
    log = []
    core, fee, aliq = cfg["core"], cfg["commissione_ordine"], cfg["tassa_plusvalenze"]
    w = p["peso_satellite"]
    sel = segnale_satellite(hist, cfg, p) if w > 0 else None

    for t in list(pf.pos):                      # esce dai satelliti non piu' scelti
        if t != core and t != sel:
            pf.vendi(t, pf.pos[t]["q"] * prezzi[t], prezzi[t], fee, aliq, log)

    totale = pf.valore(prezzi)
    target = {core: (1 - w) * totale}
    if sel:
        target[sel] = w * totale

    for t in ([sel] if sel else []) + [core]:   # compra solo cio' che e' sotto target
        attuale = pf.pos.get(t, {"q": 0.0})["q"] * prezzi[t]
        da_comprare = min(max(0.0, target[t] - attuale), pf.cash)
        if da_comprare >= cfg["ordine_minimo"] and da_comprare > fee:
            pf.compra(t, da_comprare, prezzi[t], fee, log)
    return sel, log


# ----------------------------------------------------------------- backtest
def prezzi_riga(row):
    return {t: v for t, v in row.items() if not pd.isna(v)}


def backtest(mensili, cfg, p, i0=0, i1=None):
    i1 = i1 or len(mensili)
    pf, versamenti, twr, ultimo = Portafoglio(), [], [], None
    for k in range(i0, i1):
        prezzi = prezzi_riga(mensili.iloc[k])
        pf.cash *= (1 + cfg["interesse_liquidita_annuo"]) ** (1 / 12)
        for t, pos in pf.pos.items():           # bollo mensilizzato (approssimazione)
            pf.bollo += pos["q"] * prezzi[t] * cfg["bollo_annuo"] / 12
            pos["q"] *= 1 - cfg["bollo_annuo"] / 12
        if ultimo:
            twr.append(pf.valore(prezzi) / ultimo - 1)
        v = cfg["pac_mensile"] + (cfg["capitale_iniziale"] if k == i0 else 0)
        pf.cash += v
        versamenti.append(v)
        ribilancia(pf, prezzi, mensili.iloc[: k + 1], cfg, p)
        ultimo = pf.valore(prezzi)
    prezzi = prezzi_riga(mensili.iloc[i1 - 1])
    return {
        "versato": sum(versamenti),
        "valore": pf.valore(prezzi),
        "netto": pf.netto_liquidazione(prezzi, cfg["tassa_plusvalenze"]),
        "twr": twr, "versamenti": versamenti, "pf": pf,
    }


def metriche(r):
    idx = np.cumprod(1 + np.array(r["twr"])) if r["twr"] else np.array([1.0])
    ann = idx[-1] ** (12 / max(len(r["twr"]), 1)) - 1
    dd = (idx / np.maximum.accumulate(idx) - 1).min()
    return {"rend_annuo": ann, "max_drawdown": dd, "score": ann - 0.25 * abs(dd)}


def stampa_risultato(nome, r):
    m = metriche(r)
    print(f"{nome:<22} versato {euro(r['versato']):>14} | valore {euro(r['valore']):>14} | "
          f"netto tasse {euro(r['netto']):>14} | rend.annuo {m['rend_annuo']*100:5.1f}% | "
          f"max calo {m['max_drawdown']*100:6.1f}%")


# ----------------------------------------------------------------- comandi
def cmd_backtest(cfg, params, demo):
    m = carica_mensili(cfg, demo)
    print(f"Periodo: {m.index[0]} -> {m.index[-1]} ({len(m)} mesi)\n")
    stampa_risultato("Solo core (ETF)", backtest(m, cfg, {**params, "peso_satellite": 0.0}))
    stampa_risultato("Agente (parametri)", backtest(m, cfg, params))
    print(f"\nParametri agente: {params}")
    print("Nota: risultati passati non garantiscono nulla; vedi 'allena' per la verifica fuori campione.")


def cmd_allena(cfg, demo, forza):
    m = carica_mensili(cfg, demo)
    warm = 12
    n = len(m) - warm
    if n < 48:
        print("ATTENZIONE: meno di 4 anni di dati, l'allenamento non e' affidabile.")
    split = warm + int(0.7 * n)
    print(f"Dati: {len(m)} mesi | allenamento: mesi {warm}-{split} | test (mai visto): {split}-{len(m)}\n")

    griglia = itertools.product([3, 6, 9, 12], [6, 8, 10, 12], [0.10, 0.15, 0.20, 0.30])
    risultati = []
    for L, M, w in griglia:
        p = {"mesi_momentum": L, "mesi_media": M, "peso_satellite": w}
        risultati.append((metriche(backtest(m, cfg, p, warm, split))["score"], p))
    risultati.sort(key=lambda x: -x[0])

    print("Migliori 5 combinazioni sull'allenamento:")
    for s, p in risultati[:5]:
        print(f"  score {s:+.3f}  {p}")

    migliore = risultati[0][1]
    base = {**DEFAULT_PARAMS, "peso_satellite": 0.0}
    r_test, r_base = backtest(m, cfg, migliore, split), backtest(m, cfg, base, split)
    print("\nVERIFICA SU DATI MAI VISTI:")
    stampa_risultato("Solo core", r_base)
    stampa_risultato("Agente allenato", r_test)

    batte = metriche(r_test)["score"] > metriche(r_base)["score"]
    if batte or forza:
        scelto = migliore
        print("\n-> L'agente allenato batte il solo ETF fuori campione." if batte
              else "\n-> NON batte il solo ETF, ma salvo comunque (--forza).")
    else:
        scelto = {**migliore, "peso_satellite": 0.0}
        print("\n-> L'agente NON batte il semplice ETF su dati nuovi: imposto peso_satellite = 0 "
              "(solo core). E' un risultato normale e onesto. Usa --forza per salvare comunque i parametri.")
    MODEL_FILE.write_text(json.dumps(scelto, indent=2))
    print(f"Salvato in {MODEL_FILE.name}: {scelto}")


def prezzi_attuali(m):
    return prezzi_riga(m.iloc[-1])


def cmd_consiglia(cfg, params, demo, versamento, registra):
    m = carica_mensili(cfg, demo)
    prezzi = prezzi_attuali(m)
    esiste = STATE_FILE.exists()
    pf = Portafoglio.from_dict(json.loads(STATE_FILE.read_text())) if esiste else Portafoglio()
    if versamento is None:
        versamento = cfg["pac_mensile"] if esiste else cfg["capitale_iniziale"]
    copia = copy.deepcopy(pf)
    copia.cash += versamento
    sel, log = ribilancia(copia, prezzi, m, cfg, params)

    print(f"Dati aggiornati a: {m.index[-1]} | versamento del mese: {euro(versamento)}")
    print(f"Segnale satellite: {sel if sel else 'nessun trend positivo -> quota in liquidita'}\n")
    if not log:
        print("Nessun ordine questo mese (importi sotto il minimo): la liquidita' resta in attesa.")
    for o in log:
        extra = f" (tassa stimata {euro(o['tassa'])})" if o["op"] == "VENDI" else ""
        print(f"  {o['op']:<6} {o['ticker']:<9} {euro(o['eur']):>12}  ~{o['quote']:.4f} quote{extra}")
    print(f"\nLiquidita' residua dopo gli ordini: {euro(copia.cash)}")
    if registra:
        STATE_FILE.write_text(json.dumps(copia.to_dict(), indent=2))
        print("Ordini registrati nel portafoglio (esegui anche sul broker!).")
    else:
        print("Anteprima: per registrare gli ordini rilancia con --registra dopo averli eseguiti.")


def cmd_stato(cfg, demo):
    if not STATE_FILE.exists():
        raise SystemExit("Nessun portafoglio: usa  consiglia --registra")
    m = carica_mensili(cfg, demo)
    prezzi = prezzi_attuali(m)
    pf = Portafoglio.from_dict(json.loads(STATE_FILE.read_text()))
    for t, p in pf.pos.items():
        print(f"{t:<9} {p['q']:.4f} quote = {euro(p['q'] * prezzi[t])}  (costo {euro(p['cost'])})")
    print(f"Liquidita': {euro(pf.cash)}")
    print(f"Valore totale: {euro(pf.valore(prezzi))} | netto tasse: {euro(pf.netto_liquidazione(prezzi, cfg['tassa_plusvalenze']))}")


def main():
    ap = argparse.ArgumentParser(description="Agente PAC (educativo)")
    ap.add_argument("comando", choices=["init", "scarica", "backtest", "allena", "consiglia", "stato"])
    ap.add_argument("--demo", action="store_true", help="usa dati finti, senza internet")
    ap.add_argument("--versamento", type=float, help="importo da investire questo mese")
    ap.add_argument("--registra", action="store_true", help="salva gli ordini nel portafoglio")
    ap.add_argument("--forza", action="store_true", help="salva i parametri allenati anche se non battono l'ETF")
    a = ap.parse_args()

    cfg = carica_json(CFG_FILE, DEFAULT_CFG)
    params = carica_json(MODEL_FILE, DEFAULT_PARAMS)

    if a.comando == "init":
        CFG_FILE.write_text(json.dumps(cfg, indent=2))
        print(f"Creato {CFG_FILE.name}: modificalo con i tuoi dati (ticker, PAC, commissioni).")
    elif a.comando == "scarica":
        scarica(cfg)
    elif a.comando == "backtest":
        cmd_backtest(cfg, params, a.demo)
    elif a.comando == "allena":
        cmd_allena(cfg, a.demo, a.forza)
    elif a.comando == "consiglia":
        cmd_consiglia(cfg, params, a.demo, a.versamento, a.registra)
    elif a.comando == "stato":
        cmd_stato(cfg, a.demo)


if __name__ == "__main__":
    main()