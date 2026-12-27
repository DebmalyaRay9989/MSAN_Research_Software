"""Validate GH-08 source parity, distribution contents and isolated installations."""
import hashlib
import json
import re
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "package"
DIST = PROJECT / "dist"
NAME = "msan_research-0.1.0.dev0"
MODULES = ("__init__", "__main__", "adaptive", "acpo", "hapo")


def check(ok, item):
    if not ok:
        raise ValueError(str(item))


# These distributions contain Python source and text metadata only.
PRIVATE_MARKERS = {
    "Windows absolute path": rb"(?i)(?<![a-z0-9])[a-z]:[\\/]",
    "user home directory": rb"/(?:Users|home)/[^/\s]+/",
    "private replay archive": rb"(?i)PRIVATE_MS_[a-z0-9_]+\.zip",
    "private key header": rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
}


def check_distribution_text(member, content):
    for category, pattern in PRIVATE_MARKERS.items():
        if re.search(pattern, content):
            raise ValueError(f"{member} contains a {category}")


def validate():
    sources = {}
    for name in MODULES:
        rel = f"msan_research/{name}.py"
        src = PROJECT / "src" / rel
        sources[rel] = src.read_bytes()
        if name.startswith("__"):
            continue
        original = (ROOT / "src" / "6F.6B" / src.name).read_text(encoding="utf8")
        core, sep, _ = original.partition("def run(data,root,inputs):")
        core = core.replace("import adaptive,acpo", "from . import adaptive,acpo")
        core = core.replace("import pandas as pd\n", "").replace("import hashlib,json,datetime,zipfile\n", "")
        check(sep and core.rstrip() == src.read_text(encoding="utf8").rstrip(), name)
    wheel = DIST / (NAME + "-py3-none-any.whl")
    source = DIST / (NAME + ".tar.gz")
    check({p.name for p in DIST.iterdir()} - {"SHA256SUMS.txt"} == {wheel.name, source.name}, "inventory")
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        check(z.testzip() is None and len(names) == len(set(names)), "wheel integrity")
        metadata = {NAME + ".dist-info/" + n for n in
                    ("METADATA", "WHEEL", "RECORD", "entry_points.txt", "top_level.txt")}
        check(set(names) == set(sources) | metadata, names)
        for member in names:
            check_distribution_text(member, z.read(member))
        for path, content in sources.items():
            check(z.read(path) == content, path)
    with tarfile.open(source) as archive:
        files = {}
        for item in archive:
            if item.isdir():
                continue
            check(item.isfile() and item.name.startswith(NAME + "/"), item.name)
            key = item.name[len(NAME)+1:]
            check(key not in files, key)
            files[key] = item
        expected = {"src/" + k: v for k, v in sources.items()}
        for n in ("README.md", "pyproject.toml", "test_package.py", "MANIFEST.in"):
            expected[n] = (PROJECT / n).read_bytes()
        meta = {"PKG-INFO", "setup.cfg"} | {"src/msan_research.egg-info/" + key for key in
                ("PKG-INFO", "SOURCES.txt", "dependency_links.txt", "entry_points.txt",
                 "requires.txt", "top_level.txt")}
        check(set(files) == set(expected) | meta, sorted(files))
        for member, item in files.items():
            check_distribution_text(member, archive.extractfile(item).read())
        for path, content in expected.items():
            check(archive.extractfile(files[path]).read() == content, path)
    return wheel, source


def test_install(artifact):
    with tempfile.TemporaryDirectory() as temp:
        venv.EnvBuilder(with_pip=True).create(temp)
        windows = sys.platform == "win32"
        bin_dir = Path(temp) / ("Scripts" if windows else "bin")
        python = bin_dir / ("python.exe" if windows else "python")
        cli = bin_dir / ("msan-research.exe" if windows else "msan-research")
        def run(*args):
            subprocess.run([python, "-I", *args], cwd=temp, check=True)
        run("-m", "pip", "install", "--no-cache-dir", str(artifact))
        run("-m", "pip", "check")
        run("-m", "unittest", "discover", "-s", str(PROJECT), "-p", "test_package.py", "-v")
        result = json.loads(subprocess.check_output([cli, "demo"], cwd=temp))
        check(result == {"correct": 5, "above": [4,3,2,1], "synthetic": True}, result)
        print("Verified installation", artifact.name, flush=True)


if __name__ == "__main__":
    artifacts = validate()
    manifest = DIST / "SHA256SUMS.txt"
    hashes = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in artifacts)
    if sys.argv[1:] == ["build"]:
        manifest.write_text(hashes, encoding="ascii", newline="\n")
    elif sys.argv[1:] == ["test"]:
        check(manifest.read_text(encoding="ascii") == hashes, "distribution hashes")
        for artifact in artifacts:
            test_install(artifact)
    else:
        raise SystemExit("Use build or test")
    print(hashes)
