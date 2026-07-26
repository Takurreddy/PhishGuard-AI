"""Service package with lazy public exports.

Keeping imports lazy allows decision and explanation helpers to be used in
unit tests without initializing database, cache, or external-service clients.
"""
from importlib import import_module

_EXPORTS = {
    "analyze_url": ("url_analyzer", "analyze_url"),
    "analyze_email": ("email_analyzer", "analyze_email"),
    "compute_url_decision": ("decision_engine", "compute_url_decision"),
    "compute_email_decision": ("decision_engine", "compute_email_decision"),
    "explain_url_prediction": ("explainability", "explain_url_prediction"),
    "explain_email_prediction": ("explainability", "explain_email_prediction"),
    "query_threat_intelligence": ("threat_intel", "query_threat_intelligence"),
    "create_access_token": ("auth_service", "create_access_token"),
    "authenticate_user": ("auth_service", "authenticate_user"),
    "create_user": ("auth_service", "create_user"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error

    module = import_module(f"{__name__}.{module_name}")
    value = getattr(module, attribute_name)
    globals()[name] = value
    return value
