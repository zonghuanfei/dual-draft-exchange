"""Delegate network and CUDA loading to the v2 backend, with isolated generated files."""

import sys, shutil
from pathlib import Path

here = Path(__file__).resolve().parent
v2 = here.parent / "v2"
sys.path.insert(0, str(v2))
import engine

engine.out = engine.root / "results" / "v3"
engine.out.mkdir(parents=True, exist_ok=True)
engine.code = engine.tmp / "v3"
engine.code.mkdir(parents=True, exist_ok=True)
for name in ("frozen_control.cu", "fuse.cu", "certificate.cuh"):
    shutil.copyfile(v2 / name, engine.code / name)
for name in ("solve_kernel.cuh", "paths_smol.cu"):
    shutil.copyfile(here / name, engine.code / name)
import router


def generate(code, modes):
    name = base_generate(code, modes)
    file = code / name
    body = file.read_text("utf8")
    assert (
        "if(route>=14 || (route==13 && c>=B))" in body
        and "pa,pb,res,route!=15);" in body
    )
    body = body.replace(
        "if(route>=14 || (route==13 && c>=B))",
        "if(route==14 || route==15 || ((route==13 || route==16) && c>=B))",
    )
    body = body.replace("pa,pb,res,route!=15);", "pa,pb,res,route!=15 && route!=16);")
    file.write_text(body, "utf8")
    assert len(modes) == 16
    modes.append("last_ratio")
    return name


base_generate = router.generate
router.generate = generate
