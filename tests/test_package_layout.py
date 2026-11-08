from safety_triage.config import Settings


def test_default_model_and_database():
    settings = Settings()
    assert settings.openai_model == "gpt-5.4-mini"
    assert settings.sql_database == "WorkplaceIncidentDB"
    assert settings.sql_table == "dbo.SafetyIncident"
