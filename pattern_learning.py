"""Archivio locale, confronto immagini e registro paper-trading."""
import io
import os
import sqlite3
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.neighbors import NearestNeighbors


DB_PATH = Path(os.environ.get("PAC_LAB_DB", Path(__file__).parent / "pattern_data.sqlite3"))


def connect():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize():
    with connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS chart_examples (
                id INTEGER PRIMARY KEY,
                ticker TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                chart_date TEXT NOT NULL,
                outcome INTEGER CHECK (outcome IN (0, 1) OR outcome IS NULL),
                return_pct REAL,
                image BLOB NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS chart_examples_lookup
                ON chart_examples (ticker, timeframe, outcome);
            CREATE TABLE IF NOT EXISTS paper_trades (
                id INTEGER PRIMARY KEY,
                example_id INTEGER NOT NULL UNIQUE REFERENCES chart_examples(id),
                amount_eur REAL NOT NULL,
                entry_price REAL NOT NULL,
                quantity REAL NOT NULL,
                exit_price REAL,
                return_pct REAL,
                outcome INTEGER CHECK (outcome IN (0, 1) OR outcome IS NULL),
                opened_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                closed_at TEXT
            );
            CREATE TABLE IF NOT EXISTS paper_wallet (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                initial_eur REAL NOT NULL,
                cash_eur REAL NOT NULL
            );
            INSERT OR IGNORE INTO paper_wallet (id, initial_eur, cash_eur)
                VALUES (1, 1000.0, 1000.0);
            """
        )


def image_features(image_bytes):
    with Image.open(io.BytesIO(image_bytes)) as source:
        image = ImageOps.fit(source.convert("L"), (32, 32), method=Image.Resampling.LANCZOS)
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    pixels = (pixels - pixels.mean()) / max(float(pixels.std()), 1e-6)
    return pixels.reshape(-1)


def add_example(ticker, timeframe, chart_date, image_bytes, outcome=None, return_pct=None):
    initialize()
    with connect() as connection:
        cursor = connection.execute(
            """INSERT INTO chart_examples
               (ticker, timeframe, chart_date, outcome, return_pct, image)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (ticker.upper().strip(), timeframe, chart_date, outcome, return_pct, image_bytes),
        )
        return cursor.lastrowid


def counts(ticker=None, timeframe=None):
    initialize()
    query = "SELECT outcome, COUNT(*) AS n FROM chart_examples WHERE outcome IS NOT NULL"
    values = []
    if ticker:
        query += " AND ticker = ?"
        values.append(ticker.upper().strip())
    if timeframe:
        query += " AND timeframe = ?"
        values.append(timeframe)
    query += " GROUP BY outcome"
    with connect() as connection:
        rows = connection.execute(query, values).fetchall()
    result = {0: 0, 1: 0}
    result.update({row["outcome"]: row["n"] for row in rows})
    return result


def classify(image_bytes, ticker, timeframe, exclude_id=None):
    initialize()
    query = """SELECT id, outcome, image FROM chart_examples
               WHERE ticker = ? AND timeframe = ? AND outcome IS NOT NULL"""
    values = [ticker.upper().strip(), timeframe]
    if exclude_id is not None:
        query += " AND id != ?"
        values.append(exclude_id)
    with connect() as connection:
        rows = connection.execute(query, values).fetchall()

    labels = np.asarray([row["outcome"] for row in rows], dtype=np.int64)
    class_counts = {0: int(np.sum(labels == 0)), 1: int(np.sum(labels == 1))}
    if min(class_counts.values()) < 3:
        return {"ready": False, "counts": class_counts}

    features = np.vstack([image_features(row["image"]) for row in rows])
    neighbors_count = min(5, len(rows))
    model = NearestNeighbors(n_neighbors=neighbors_count, metric="euclidean")
    model.fit(features)
    distances, indices = model.kneighbors(image_features(image_bytes).reshape(1, -1))
    neighbor_labels = labels[indices[0]]
    profitable_share = float(np.mean(neighbor_labels == 1))
    if profitable_share >= 0.6:
        prediction = 1
    elif profitable_share <= 0.4:
        prediction = 0
    else:
        prediction = None
    return {
        "ready": True,
        "prediction": prediction,
        "profitable_share": profitable_share,
        "neighbors": neighbors_count,
        "mean_distance": float(np.mean(distances[0])),
        "counts": class_counts,
    }


def open_paper_trade(example_id, amount_eur, entry_price):
    if amount_eur <= 0 or entry_price <= 0:
        raise ValueError("Importo e prezzo devono essere maggiori di zero.")
    initialize()
    with connect() as connection:
        already_traded = connection.execute(
            "SELECT 1 FROM paper_trades WHERE example_id = ?", (example_id,)
        ).fetchone()
        if already_traded:
            raise ValueError("Per questo screenshot esiste già un'operazione virtuale.")
        wallet = connection.execute("SELECT cash_eur FROM paper_wallet WHERE id = 1").fetchone()
        if amount_eur > wallet["cash_eur"]:
            raise ValueError("Liquidità virtuale insufficiente.")
        cursor = connection.execute(
            """INSERT INTO paper_trades (example_id, amount_eur, entry_price, quantity)
               VALUES (?, ?, ?, ?)""",
            (example_id, amount_eur, entry_price, amount_eur / entry_price),
        )
        connection.execute(
            "UPDATE paper_wallet SET cash_eur = cash_eur - ? WHERE id = 1", (amount_eur,)
        )
        return cursor.lastrowid


def open_positions():
    initialize()
    with connect() as connection:
        return connection.execute(
            """SELECT t.id, e.ticker, e.timeframe, t.amount_eur, t.entry_price,
                      t.quantity, t.opened_at
               FROM paper_trades AS t JOIN chart_examples AS e ON e.id = t.example_id
               WHERE t.closed_at IS NULL ORDER BY t.id DESC"""
        ).fetchall()


def close_paper_trade(trade_id, exit_price):
    if exit_price <= 0:
        raise ValueError("Il prezzo di uscita deve essere maggiore di zero.")
    initialize()
    with connect() as connection:
        trade = connection.execute(
            "SELECT example_id, entry_price, quantity FROM paper_trades WHERE id = ? AND closed_at IS NULL",
            (trade_id,),
        ).fetchone()
        if trade is None:
            raise ValueError("Posizione virtuale non trovata o già chiusa.")
        return_pct = (exit_price / trade["entry_price"] - 1) * 100
        outcome = int(return_pct > 0)
        connection.execute(
            """UPDATE paper_trades SET exit_price = ?, return_pct = ?, outcome = ?,
               closed_at = CURRENT_TIMESTAMP WHERE id = ?""",
            (exit_price, return_pct, outcome, trade_id),
        )
        connection.execute(
            "UPDATE chart_examples SET outcome = ?, return_pct = ? WHERE id = ?",
            (outcome, return_pct, trade["example_id"]),
        )
        connection.execute(
            "UPDATE paper_wallet SET cash_eur = cash_eur + ? WHERE id = 1",
            (trade["quantity"] * exit_price,),
        )
        return return_pct, outcome


def wallet_summary():
    initialize()
    with connect() as connection:
        wallet = connection.execute(
            "SELECT initial_eur, cash_eur FROM paper_wallet WHERE id = 1"
        ).fetchone()
        invested = connection.execute(
            "SELECT COALESCE(SUM(amount_eur), 0) FROM paper_trades WHERE closed_at IS NULL"
        ).fetchone()[0]
    return {"initial_eur": wallet["initial_eur"], "cash_eur": wallet["cash_eur"], "invested_eur": invested}


def reset_wallet(initial_eur):
    if initial_eur <= 0:
        raise ValueError("Il capitale iniziale deve essere maggiore di zero.")
    initialize()
    with connect() as connection:
        open_trade = connection.execute(
            "SELECT 1 FROM paper_trades WHERE closed_at IS NULL LIMIT 1"
        ).fetchone()
        if open_trade:
            raise ValueError("Chiudi tutte le posizioni virtuali prima di reimpostare il conto.")
        connection.execute(
            "UPDATE paper_wallet SET initial_eur = ?, cash_eur = ? WHERE id = 1",
            (initial_eur, initial_eur),
        )


def recent_examples(limit=20):
    initialize()
    with connect() as connection:
        return connection.execute(
            """SELECT id, ticker, timeframe, chart_date, outcome, return_pct, created_at
               FROM chart_examples ORDER BY id DESC LIMIT ?""",
            (limit,),
        ).fetchall()