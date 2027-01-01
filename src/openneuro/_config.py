import getpass
import json
import os
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, TypedDict, get_args

import platformdirs

from openneuro._console import cprint
from openneuro._errors import UserInputError

CONFIG_DIR = Path(
    platformdirs.user_config_dir(appname="openneuro-py", appauthor=False, roaming=True)
)
CONFIG_PATH = CONFIG_DIR / "config.json"
BASE_URL = "https://openneuro.org/"

#: Where to fetch dataset files from. See `openneuro.download`.
Source = Literal["openneuro", "nemar"]
SOURCES: tuple[Source, ...] = get_args(Source)
DEFAULT_SOURCE: Source = "openneuro"
#: Environment variable that supplies the default when `source` is not passed.
SOURCE_ENV_VAR = "OPENNEURO_SOURCE"


def get_source(source: Source | None = None) -> Source:
    """Resolve which source to download from.

    An explicit `source` argument wins; otherwise the `OPENNEURO_SOURCE`
    environment variable is consulted, falling back to `"openneuro"`.

    Parameters
    ----------
    source
        The explicitly requested source, or `None` to consult the environment.

    Returns
    -------
    The resolved source name.

    Raises
    ------
    ValueError
        When `source` (or the environment variable) is not a known source.

    """
    if source is None:
        candidate = os.getenv(SOURCE_ENV_VAR, "").strip()
        if not candidate:
            return DEFAULT_SOURCE
        origin = f"The {SOURCE_ENV_VAR} environment variable"
    else:
        candidate = source
        origin = "The requested source"

    for known in SOURCES:
        if candidate == known:
            return known
    raise UserInputError(
        f"{origin} must be one of {', '.join(SOURCES)}, but got: {candidate!r}"
    )


class Config(TypedDict):
    """Configuration container."""

    endpoint: str
    apikey: str


def init_config() -> None:
    """Initialize a new OpenNeuro configuration file."""
    cprint(
        "🙏 Please login to your OpenNeuro account and go to: "
        "My Account → Obtain an API Key"
    )
    api_key = getpass.getpass("OpenNeuro API key (input hidden): ")

    config: Config = {
        "endpoint": BASE_URL,
        "apikey": api_key,
    }

    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Keep the old credentials until the new file is complete and closed.
    temp = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=CONFIG_PATH.parent, delete=False
    )
    try:
        with temp:
            Path(temp.name).chmod(stat.S_IRUSR | stat.S_IWUSR)
            json.dump(config, temp, indent=2)
        os.replace(temp.name, CONFIG_PATH)
    except BaseException:
        Path(temp.name).unlink(missing_ok=True)
        raise


def load_config() -> dict[str, str]:
    """Load an OpenNeuro configuration file, and return its contents.

    Returns
    -------
    dict
        The configuration options.

    """
    with open(CONFIG_PATH, encoding="utf-8") as f:
        config = json.load(f)
    assert isinstance(config, dict)
    return config


def get_token() -> str:
    """Prefer OPENNEURO_API_KEY over the token saved by interactive login.

    Returns
    -------
    The API token if configured.

    Raises
    ------
    UserInputError
        When the environment key contains non-ASCII or non-printable characters.
    ValueError
        When no token has been configured yet.

    """
    if token := os.getenv("OPENNEURO_API_KEY", "").strip():
        # HTTP header errors can include the entire cookie value.
        if not (token.isascii() and token.isprintable()):
            raise UserInputError(
                "OPENNEURO_API_KEY must contain only printable ASCII characters."
            )
        return token
    if not CONFIG_PATH.exists():
        raise ValueError(
            'No configuration file found. Run "openneuro-py login" to create it.'
        )
    config = load_config()
    if "apikey" not in config:
        raise ValueError(
            'No "apikey" in the configuration. Run "openneuro-py login" to set it.'
        )
    return config["apikey"]
