"""Paths outside the repo: environment variable if set, else config/paths.env. REPO_ROOT is this repo."""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CFG = os.path.join(REPO_ROOT, "config", "paths.env")


def _read_cfg():
    out = {}
    with open(_CFG) as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
    return out


_DEFAULTS = _read_cfg()


def get(key):
    """Value of a paths.env key, with the environment taking precedence."""
    return os.environ.get(key) or _DEFAULTS[key]
