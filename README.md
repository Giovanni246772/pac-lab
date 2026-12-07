# PAC Lab

Dashboard web locale per esplorare backtest PAC, confrontare una regola quantitativa e sperimentare con screenshot di grafici. Il progetto è didattico: non fornisce consulenza finanziaria e non invia ordini reali.

## Avvio locale

Da Terminale, nella cartella del progetto:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run dashboard.py
```

Apri l'indirizzo mostrato da Streamlit, normalmente `http://localhost:8501`. Per fermare il server premi `Ctrl+C` nel Terminale.

## Screenshot e paper trading

La scheda **Screenshot** archivia immagini con ticker, timeframe ed esito. Il classificatore confronta una versione ridotta in scala di grigi con i cinque esempi più simili dello stesso ticker e timeframe. Richiede almeno tre esempi per ciascun esito per produrre un confronto; il voto dei vicini non è una probabilità di profitto.

Le operazioni sono esclusivamente virtuali. Dopo l'apertura l'utente inserisce manualmente il prezzo di uscita; l'esito chiuso viene aggiunto agli esempi. Commissioni, imposte e slippage non sono inclusi nel conto virtuale.

## Pubblicazione

GitHub conserva il codice, ma GitHub Pages non esegue app Python/Streamlit. Per pubblicare la dashboard puoi collegare il repository a Streamlit Community Cloud e impostare `dashboard.py` come file principale.

Prima di pubblicare: il database locale `pattern_data.sqlite3`, le configurazioni personali, i dati scaricati e gli ambienti Python sono esclusi da Git. In un'istanza cloud, gli screenshot caricati raggiungono il server di hosting e il filesystem locale non è un archivio persistente garantito; non caricare immagini riservate e usa un database esterno se devi conservare dati in modo affidabile.

## File principali

- `dashboard.py`: interfaccia Streamlit.
- `finanza.py`: simulazione PAC, backtest e strategia.
- `pattern_learning.py`: archivio screenshot, confronto visivo e registro paper trading.
- `requirements.txt`: dipendenze Python.