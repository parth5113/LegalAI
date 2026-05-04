"""Configuration loader."""

import os
import yaml
from typing import Dict, Any


def load_config(config_path: str = "config/app_config.yaml") -> Dict[str, Any]:
    """Load YAML configuration with environment variable overrides."""
    config = {}

    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f) or {}

    # Environment variable overrides
    env_overrides = {
        "PORT": ("port", int),
        "HOST": ("host", str),
        "DEBUG": ("debug", lambda x: x.lower() == "true"),
        "LOG_LEVEL": ("log_level", str),
        "CLASSIFIER_MODEL": ("classifier_model", str),
        "CLASSIFIER_CHECKPOINT": ("classifier_checkpoint", str),
        "EMBEDDING_MODEL": ("embedding_model", str),
        "CHROMA_DIR": ("chroma_dir", str),
        "NUM_LABELS": ("num_labels", int),
    }

    for env_key, (config_key, converter) in env_overrides.items():
        value = os.environ.get(env_key)
        if value is not None:
            config[config_key] = converter(value)

    return config
