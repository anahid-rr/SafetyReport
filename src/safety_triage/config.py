from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str = ""
    openai_model: str = "gpt-5.4-mini"
    sql_server: str = "LAPTOP-SKN3DED8"
    sql_database: str = "WorkplaceIncidentDB"
    sql_table: str = "dbo.SafetyIncident"
    sql_trusted_connection: bool = True


PROJECT_ROOT = Path(__file__).resolve().parents[2]
