"""Prompt files, and the one template every user turn is rendered through.

A live turn fills the template with that turn's retrieved context. History
fills the same template with none, so both must read it from here.
"""

import logging
import re
from functools import lru_cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent / "prompts"
USER_PROMPT_FILE = PROMPTS_DIR / "user_prompt.md"

_DEFAULT_USER_PROMPT = """
--- SITUATIONAL CONTEXT ---
{context}
--- END CONTEXT ---

Based on the instructions, documents, and context above, answer the following query.

Query: {query}
"""


def load_prompt_file(filepath: Path, fallback: str = "") -> str:
    """Load a prompt from file with fallback to embedded default."""
    try:
        if filepath.exists():
            return filepath.read_text(encoding="utf-8").strip()
        logging.warning(f"Prompt file not found: {filepath}, using fallback")
        return fallback
    except (OSError, UnicodeDecodeError) as e:
        logging.error(f"Error loading prompt file {filepath}: {e}")
        return fallback
    except Exception as e:
        logging.error(f"Error loading prompt file {filepath}: {e}", exc_info=True)
        return fallback


@lru_cache(maxsize=1)
def user_prompt_template() -> str:
    """The ``{context}`` / ``{query}`` template from ``user_prompt.md``.

    Read once per process: replayed turns must keep the same bytes from one
    turn to the next, even if the file is edited while the host runs.
    """
    text = load_prompt_file(USER_PROMPT_FILE, fallback=_DEFAULT_USER_PROMPT)
    fenced = re.search(r"```\s*(.*?)\s*```", text, re.DOTALL)
    return fenced.group(1).strip() if fenced else text
