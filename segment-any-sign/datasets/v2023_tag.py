"""The files of the tag `v2023` that the 2023 scripts read, from the git history.

`git_show` reads a file of a ref of the repository. `v2023_file` gives a file of the tag
`v2023`, kept in `V2023_CACHE`, in the `.cache` of the repository, which git ignores, and
written there from the tag on first use; `v2023_model` gives the weights of a 2023 model of
`V2023_MODELS` that way. `../benchmark/predict_2023.py`,
`signsuisse/run_2023_segmentation.py` and the Public DGS Corpus loader, which vendors the
2023 source with `git_show`, read them. The module imports only the standard library and
`paths`, so that the environment of the 2023 model imports it.
"""

from __future__ import annotations

import os
import subprocess
import uuid
from pathlib import Path

from paths import REPO_CACHE, REPO_ROOT


def git_show(ref: str, path: str) -> bytes:
    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), "show", f"{ref}:{path}"])
    except subprocess.CalledProcessError as error:
        raise SystemExit(
            f"cannot read {path} from {ref}. Fetch the tag with\n"
            f"  git fetch https://github.com/sign-language-processing/segmentation "
            f"'+refs/tags/v2023:refs/tags/v2023'") from error


#: The 2023 models of the tag `v2023`, by file name: whether each was trained with optical
#: flow and 3D hand normalisation, as v2023's job scripts trained the E4 models.
V2023_MODELS = {"model_E1s-1.pth": False, "model_E4s-1.pth": True, "model.pth": False}

#: where the files of the tag `v2023` that the 2023 scripts read are kept, outside version
#: control: the weights of its models, and its decoder
V2023_CACHE = REPO_CACHE / "v2023"


def v2023_file(blob: str) -> Path:
    """The file `blob` of the tag `v2023`, kept in `V2023_CACHE` under its own name.

    A fresh clone has none: on first use the file is read from the tag with `git_show`,
    written to a temporary file of a name of its own in that folder, and renamed over the
    name. So a write that is killed, or two jobs that start together, leave under the name
    the whole file or nothing; a temporary file a kill leaves is never read. A file
    already there is left as it is.
    """
    path = V2023_CACHE / Path(blob).name
    if not path.exists():
        data = git_show("v2023", blob)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.part")
        temporary.write_bytes(data)
        os.replace(temporary, path)
    return path


def v2023_model(name: str) -> Path:
    """The weights of the 2023 model `name`, from the tag `v2023` (`v2023_file`)."""
    if name not in V2023_MODELS:
        raise ValueError(f"no 2023 model {name!r}: {', '.join(V2023_MODELS)}")
    return v2023_file(f"sign_language_segmentation/dist/{name}")
