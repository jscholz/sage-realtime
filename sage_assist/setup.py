"""Bundle the shared contract without writing generated files into the checkout."""
from pathlib import Path
from shutil import copyfile

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist


def bundle_protocol(destination):
    # A standalone sdist already contains the private package.
    root = Path(__file__).resolve().parent
    source = root / "_protocol" if (root / "PKG-INFO").is_file() else root.parent / "sage_protocol"
    if not all((source / name).is_file() for name in ("__init__.py", "events.py", "profile.py", "schema.py")):
        raise FileNotFoundError(f"Missing Sage protocol at {source}. Build from the full repository or sdist.")
    target = Path(destination) / "_protocol"
    target.mkdir(parents=True, exist_ok=True)
    for module in source.glob("*.py"):
        copyfile(module, target / module.name)


class BuildPy(build_py):
    def find_package_modules(self, package, package_dir):
        modules = super().find_package_modules(package, package_dir)
        return [module for module in modules if module[1] != "setup"]

    def run(self):
        super().run()
        bundle_protocol(Path(self.build_lib) / "sage_assist")


class Sdist(sdist):
    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        bundle_protocol(base_dir)


setup(cmdclass={"build_py": BuildPy, "sdist": Sdist})
