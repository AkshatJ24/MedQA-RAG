"""Shared configuration helpers for secrets and runtime settings."""

import os


def get_groq_api_key() -> str:
    """Return the Groq API key from the environment.

    Previously this also fell back to Streamlit secrets, for the Hugging Face
    Space. The Space is retired, so the environment is the only source: a .env
    file locally, or the host's secret store when deployed.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found. Set it in .env for local runs, "
            "or as an environment variable on the host."
        )
    return api_key
