"""Keeps the results of slow calculations on disk, in .cache, until the code they come from changes."""
import hashlib
import os
import pickle
from functools import cache, wraps
from pathlib import Path

HERE = Path(__file__).parent


def kept(*sources):
    """For functions whose result depends only on their arguments and on these source files."""
    def around(function):
        @cache
        @wraps(function)
        def get(*args):
            text = b"".join((HERE / f"{name}.py").read_bytes() for name in sources) + repr(args).encode()
            name = f"{function.__name__}{''.join(f'-{a}' for a in args)}"
            file = HERE / ".cache" / f"{name}.{hashlib.sha256(text).hexdigest()[:16]}"
            if file.exists():
                return pickle.loads(file.read_bytes())
            result = function(*args)
            file.parent.mkdir(exist_ok=True)
            part = file.with_name(f"{file.name}.{os.getpid()}")  # several processes may do this at the same time
            part.write_bytes(pickle.dumps(result))
            part.replace(file)
            for old in file.parent.glob(f"{name}.*"):
                if old != file and old.stat().st_mtime < file.stat().st_mtime - 3600:
                    old.unlink(missing_ok=True)
            return result
        return get
    return around
