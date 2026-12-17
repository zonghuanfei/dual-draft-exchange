import ctypes as c, sys, time, json, math, os, random
from pathlib import Path
import torch, numpy as np

code = Path(__file__).resolve().parent
root = code.parent / "work"
out = root / "results" / "v2"
tmp = root / "temp"

_nv = None


def readtemp():
    global _nv
    if _nv is None:
        dll = c.WinDLL("nvml.dll")
        h = c.c_void_p()
        if dll.nvmlInit_v2() or dll.nvmlDeviceGetHandleByIndex_v2(0, c.byref(h)):
            raise RuntimeError("NVML init")
        _nv = dll, h
    v = c.c_uint()
    if _nv[0].nvmlDeviceGetTemperature(_nv[1], 0, c.byref(v)):
        raise RuntimeError("NVML read")
    return int(v.value)


def cool():
    torch.cuda.synchronize()
    for _ in range(60):
        try:
            t = readtemp()
        except Exception:
            time.sleep(2)
            continue
        if t < 80:
            return
        time.sleep(5 if t >= 84 else 2)
    raise RuntimeError("temperature or sensor unavailable")


tmp.mkdir(parents=True, exist_ok=True)
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)


def dump(key, m):
    p = out / (key + ".json")
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(m, allow_nan=False, indent=1, default=lambda x: x.tolist()), "utf8")
    t.replace(p)


def check(v):
    if v:
        raise RuntimeError(v)


class Engine:
    def __init__(self, name="rank.cu", extra=()):
        torch.cuda.init()
        torch.zeros(1, device="cuda")
        nv = c.CDLL(str(Path(torch.__file__).parent / "lib/nvrtc64_112_0.dll"))
        self.nv = nv
        dr = c.WinDLL("nvcuda.dll")
        self.dr = dr
        prog = c.c_void_p()
        check(
            nv.nvrtcCreateProgram(
                c.byref(prog), (code / name).read_bytes(), b"rank.cu", 0, None, None
            )
        )
        opts = [b"--std=c++17", b"--gpu-architecture=compute_89"]
        err = nv.nvrtcCompileProgram(prog, len(opts), (c.c_char_p * len(opts))(*opts))
        size = c.c_size_t()
        if err:
            nv.nvrtcGetProgramLogSize(prog, c.byref(size))
            msg = c.create_string_buffer(size.value)
            nv.nvrtcGetProgramLog(prog, msg)
            raise RuntimeError(msg.value)
        check(nv.nvrtcGetPTXSize(prog, c.byref(size)))
        ptx = c.create_string_buffer(size.value)
        check(nv.nvrtcGetPTX(prog, ptx))
        check(nv.nvrtcDestroyProgram(c.byref(prog)))
        self.mod = c.c_void_p()
        check(dr.cuModuleLoadData(c.byref(self.mod), ptx))
        self.func = {}
        for key in [*extra]:
            ptr = c.c_void_p()
            check(dr.cuModuleGetFunction(c.byref(ptr), self.mod, key.encode()))
            self.func[key] = ptr

    def launch(self, key, args, g, b=128):
        keep = [c.c_void_p(x.data_ptr()) if torch.is_tensor(x) else c.c_int(x) for x in args]
        ptr = (c.c_void_p * len(keep))(*[c.addressof(x) for x in keep])
        check(
            self.dr.cuLaunchKernel(
                self.func[key],
                g,
                1,
                1,
                b,
                1,
                1,
                0,
                c.c_void_p(torch.cuda.current_stream().cuda_stream),
                ptr,
                None,
            )
        )
