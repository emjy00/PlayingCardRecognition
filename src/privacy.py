"""Remove local account and device names from messages before display or logging."""
import os
import platform
import re
from pathlib import Path


def redact(message):
    text = str(message)
    names = {Path.home().name, platform.node(), os.getenv("USERNAME"), os.getenv("COMPUTERNAME")}
    for name in sorted(filter(None, names), key=len, reverse=True):
        text = re.sub(re.escape(name), "[private]", text, flags=re.IGNORECASE)
    return text
