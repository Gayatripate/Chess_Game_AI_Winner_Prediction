import sqlite3
import pandas as pd

DB_NAME = "chess_prediction.db"


def get_connection():
    return sqlite3.connect(DB_NAME)


def create_table():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS predictions (

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        rated TEXT,

        turns INTEGER,

        victory_status TEXT,

        increment_code TEXT,

        white_rating INTEGER,

        black_rating INTEGER,

        opening_eco TEXT,

        opening_name TEXT,

        opening_ply INTEGER,

        predicted_winner TEXT,

        confidence REAL,

        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP

    )
    """)

    conn.commit()
    conn.close()


def save_prediction(
        rated,
        turns,
        victory_status,
        increment_code,
        white_rating,
        black_rating,
        opening_eco,
        opening_name,
        opening_ply,
        winner,
        confidence):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO predictions(

        rated,
        turns,
        victory_status,
        increment_code,
        white_rating,
        black_rating,
        opening_eco,
        opening_name,
        opening_ply,
        predicted_winner,
        confidence

    )

    VALUES(?,?,?,?,?,?,?,?,?,?,?)

    """,(

        str(rated),
        turns,
        victory_status,
        increment_code,
        white_rating,
        black_rating,
        opening_eco,
        opening_name,
        opening_ply,
        winner,
        confidence

    ))

    conn.commit()
    conn.close()


def load_predictions():

    conn = get_connection()

    df = pd.read_sql(
        "SELECT * FROM predictions ORDER BY id DESC",
        conn
    )

    conn.close()

    return df