"""Exercise both standalone build paths without a checkout on the import path."""
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def run(folder, code):
    subprocess.run([sys.executable, "-c", code], cwd=folder, check=True, stdout=subprocess.DEVNULL)


def test_standalone():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "sage_assist"
        ignore = shutil.ignore_patterns("build", "*.egg-info", "__pycache__")
        shutil.copytree(ROOT / "sage_assist", source, ignore=ignore)
        shutil.copytree(ROOT / "sage_protocol", root / "sage_protocol", ignore=ignore)
        run(source, "from setuptools.build_meta import build_sdist; build_sdist('dist')")
        with tarfile.open(next((source / "dist").glob("*.tar.gz"))) as archive:
            assert not any("sage_protocol" in Path(name).parts for name in archive.getnames())
            archive.extractall(root / "unpacked", filter="data")
        unpacked, = (root / "unpacked").iterdir()
        for folder in (source, unpacked):
            run(folder, "from setuptools.build_meta import build_wheel; build_wheel('dist')")
            wheel = next((folder / "dist").glob("*.whl"))
            with ZipFile(wheel) as archive:
                assert all(name.startswith("sage_assist/") or ".dist-info/" in name for name in archive.namelist())
                for module in (ROOT / "sage_protocol").glob("*.py"):
                    assert archive.read("sage_assist/_protocol/" + module.name) == module.read_bytes()
                archive.extractall(folder / "installed")
            installed = folder / "installed"
            run(installed, "import sys; sys.modules['sage_protocol'] = None; "
                           "import sage_assist; from sage_assist._protocol import Profile; "
                           "assert sage_assist.Profile is Profile")
            shutil.copytree(root / "sage_protocol", installed / "sage_protocol")
            run(installed, "import sage_assist, sage_protocol; assert sage_assist.Profile is sage_protocol.Profile")


if __name__ == "__main__":
    test_standalone()
    print("PASS")
