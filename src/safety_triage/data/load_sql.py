import pandas as pd
import pyodbc

from safety_triage.config import Settings


def load_incidents(settings: Settings | None = None) -> pd.DataFrame:
    settings = settings or Settings()
    authentication = (
        "Trusted_Connection=yes" if settings.sql_trusted_connection else "Integrated Security=no"
    )
    connection_string = (
        f"DRIVER={{ODBC Driver 17 for SQL Server}};"
        f"SERVER={settings.sql_server};"
        f"DATABASE={settings.sql_database};"
        f"{authentication};"
    )
    with pyodbc.connect(connection_string) as connection:
        cursor = connection.cursor()
        cursor.execute(
            f"""
            SELECT
                ID,
                FinalNarrative,
                Event,
                EventTitle,
                Part_of_Body,
                Part_of_Body_Title,
                Nature,
                NatureTitle
            FROM {settings.sql_table}
            """
        )
        columns = [column[0] for column in cursor.description]
        rows = cursor.fetchall()
    return pd.DataFrame.from_records(rows, columns=columns)
