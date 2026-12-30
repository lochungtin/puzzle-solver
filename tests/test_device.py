"""Who does the work: the GPU if there is a usable one, else the CPU."""

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from synthetic import cut, photograph

from solver import device
from solver.__main__ import main
from solver.png import write_png
from solver.settings import Settings

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def gpu():
    try:
        return device.start("gpu", Settings())[0]
    except device.NoGPU as reason:
        pytest.skip(f"the GPU cannot be used: {reason}")


@pytest.fixture(scope="module")
def photos(tmp_path_factory):
    folder = tmp_path_factory.mktemp("photos")
    for i, outline in enumerate(cut(3, 4, seed=1)[0]):
        write_png(folder / f"{i:02d}.png", photograph(outline, 576, i))
    return folder


def solve_apart(photos, out, *options, before="", **env):
    """Solve in a process of its own. Returns (exit code, what it said, what it loaded)."""
    code = f"{before}\nimport sys\nfrom solver.__main__ import main\ncode = main(sys.argv[1:])\n"
    code += "print('loaded:', *(m for m in ('cupy', 'numba') if sys.modules.get(m)))\nsys.exit(code)"
    command = [sys.executable, "-c", code, str(photos), "--out", str(out), *options]
    done = subprocess.run(command, cwd=ROOT, env=os.environ | env, capture_output=True, text=True, check=False)
    said, _, loaded = done.stdout.partition("loaded:")
    return done.returncode, said + done.stderr, loaded.split()


def device_used(out):
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["complete"]
    return report["device"][:3]


def test_a_usable_gpu_is_taken(gpu, photos, tmp_path):
    code, said, loaded = solve_apart(photos, tmp_path)
    assert (code, device_used(tmp_path)) == (0, "GPU")
    assert "on the GPU" in said
    assert loaded == ["cupy"]  # Numba is slow to load, and only repair needs it


def test_the_cpu_can_be_asked_for(photos, tmp_path):
    code, said, loaded = solve_apart(photos, tmp_path, "--device", "cpu")
    assert (code, device_used(tmp_path)) == (0, "CPU")
    assert "on the CPU" in said and "cannot be used" not in said
    assert loaded == ["numba"]


NO_CARD = {"CUDA_VISIBLE_DEVICES": "-1"}  # hides every card from CUDA
NO_CUPY = {"before": "import sys\nsys.modules['cupy'] = None"}  # makes `import cupy` fail


@pytest.mark.parametrize("lacking", [NO_CARD, NO_CUPY], ids=["card", "cupy"])
def test_without_a_usable_gpu_the_cpu_takes_over(photos, tmp_path, lacking):
    code, said, _ = solve_apart(photos, tmp_path, **lacking)
    assert (code, device_used(tmp_path)) == (0, "CPU")
    assert "Using the CPU, because the GPU cannot be used: " in said

    code, said, _ = solve_apart(photos, tmp_path / "gpu", "--device", "gpu", **lacking)
    assert code == 1 and said.startswith("The GPU cannot be used: ")
    assert not (tmp_path / "gpu").exists()


def test_without_a_driver_cupy_is_not_even_tried(monkeypatch):
    def missing(name):
        raise OSError(f"cannot load {name}")

    monkeypatch.setattr(device.ctypes, "CDLL", missing)
    monkeypatch.setattr(device.importlib, "import_module", None)
    with pytest.raises(device.NoGPU, match="there is no NVIDIA driver"):
        device.start("gpu", Settings())


@pytest.mark.parametrize(
    "error, reason",
    [
        (RuntimeError("out of luck\n  a long\n  list"), "RuntimeError: out of luck"),
        (RuntimeError('Failure finding "nvrtc":\n  a long\n  list'), "the CUDA 12 toolkit is not installed"),
        (ImportError("DLL load failed\nsee the manual"), "CuPy cannot be loaded. ImportError: DLL load failed"),
        (RuntimeError(), "RuntimeError: "),
    ],
)
def test_the_reason_fits_on_one_line(monkeypatch, error, reason):
    def fail(*args):
        raise error

    monkeypatch.setattr(device.ctypes, "CDLL", lambda name: None)
    monkeypatch.setattr(device.importlib, "import_module", fail)
    with pytest.raises(device.NoGPU) as found:
        device.start("gpu", Settings())
    assert str(found.value) == reason


@pytest.mark.parametrize("step", ["trace", "Scores", "beam"])
def test_the_cpu_starts_again_if_the_gpu_fails_halfway(gpu, photos, tmp_path, monkeypatch, capsys, step):
    def fail(*args):
        raise gpu.Trouble[-1](999)

    monkeypatch.setattr(gpu, step, fail)
    if step == "beam":  # make sure that it gets there
        monkeypatch.setattr("solver.assemble.grow", lambda board: None)
        monkeypatch.setattr("solver.assemble.Filler.run", lambda self: None)
    with pytest.raises(gpu.Trouble):
        main([str(photos), "--out", str(tmp_path), "--device", "gpu"])
    assert main([str(photos), "--out", str(tmp_path)]) == 0
    assert device_used(tmp_path) == "CPU"
    assert "starting again on the CPU" in capsys.readouterr().out


def test_photos_too_large_for_the_gpu_go_to_the_cpu(gpu, photos, tmp_path, capsys):
    folder = tmp_path / "wide"
    folder.mkdir()
    for path in photos.glob("*.png"):
        photo = cv2.imread(str(path))
        write_png(folder / path.name, cv2.copyMakeBorder(photo, 0, 0, 0, 4100 - 576, cv2.BORDER_CONSTANT, value=(20, 20, 20)))
    assert main([str(folder), "--out", str(tmp_path)]) == 0
    assert device_used(tmp_path) == "CPU"
    assert "at most 4096 pixels across, not 4100" in capsys.readouterr().out


def test_an_unreadable_photo_is_not_blamed_on_the_gpu(gpu, tmp_path, capsys):
    write_png(tmp_path / "blank.png", np.full((64, 64, 3), 20, np.uint8))
    with pytest.raises(ValueError, match="blank: no outline found"):
        main([str(tmp_path), "--out", str(tmp_path / "out")])
    assert "CPU" not in capsys.readouterr().out
