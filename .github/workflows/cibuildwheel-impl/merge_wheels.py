#!/usr/bin/env python3
"""Merge the ROOT wheels of all Python versions of one platform into one wheel.

usage: merge_wheels.py <directory with the wheels>

The wheels only differ by the libraries that have the Python version in their
file name (see _wheel_build in the CMake build). The input wheels are removed.
"""

import base64
import hashlib
import pathlib
import re
import sys
import zipfile

wheel_dir = pathlib.Path(sys.argv[1])
wheels, releases = {}, set()  # Python minor version -> wheel
for wheel in wheel_dir.glob("root-*.whl"):
    _, version, python, _, platform = wheel.stem.split("-")  # root-<version>-cp3XY-cp3XY-<platform>
    wheels[int(python[3:])] = wheel
    releases.add((version, platform))
if len(wheels) < 2 or len(releases) != 1:
    sys.exit(f"Need several wheels of one version and platform in {wheel_dir}: {[w.name for w in wheels.values()]}")
minors = sorted(wheels)
pythons = ".".join(f"cp3{m}" for m in minors)
wheel_file, record_file = f"root-{version}.dist-info/WHEEL", f"root-{version}.dist-info/RECORD"

infos, files, tags, common = {}, {}, [], None  # infos, files: file name in the wheel -> ZipInfo, content
for minor in minors:
    with zipfile.ZipFile(wheels[minor]) as z:
        names = {n for n in z.namelist() if f".cpython-3{minor}" not in n}
        common = common or names
        if names != common:
            sys.exit(f"{wheels[minor].name} differs from {wheels[minors[0]].name}: {sorted(names ^ common)}")
        for info in z.infolist():
            if info.filename not in files:
                infos[info.filename], files[info.filename] = info, z.read(info)
        tags += [line for line in z.read(wheel_file).splitlines() if line.startswith(b"Tag: ")]
other = [line for line in files[wheel_file].splitlines() if not line.startswith(b"Tag: ")]
files[wheel_file] = b"\n".join(other + tags) + b"\n"

# ROOT/__init__.py compares _root_python_version with the running Python version
versions = [f"3.{m}" for m in minors]
files["ROOT/_python_version.py"] = f"""\
import sys

_root_python_version = f"{{sys.version_info.major}}.{{sys.version_info.minor}}"
if _root_python_version not in {versions}:
    _root_python_version = "{versions[0]}"
""".encode()


def sub(name, old, new):
    files[name], count = re.subn(old.encode(), new.encode(), files[name])
    if not count:
        sys.exit(f"{name}: nothing matches {old}")


# The files that start python3 or print its version must not use the Python version of the first wheel
sub("ROOT/etc/notebook/kernels/root/kernel.json", r'"python3\.\d+"', '"python3"')
python_version = "$(python3 -c 'import platform; print(platform.python_version())')"
sub("ROOT/bin/root-config", rf'out="\$out 3\.{minors[0]}\.\d+"', f'out="$out {python_version}"')

del files[record_file]
record = "".join(
    f"{n},sha256={base64.urlsafe_b64encode(hashlib.sha256(c).digest()).rstrip(b'=').decode()},{len(c)}\n"
    for n, c in files.items()
)
merged_wheel = wheel_dir / f"root-{version}-{pythons}-{pythons}-{platform}.whl"
with zipfile.ZipFile(merged_wheel, "w") as z:
    for name, content in files.items():
        z.writestr(infos[name], content)
    z.writestr(record_file, record + f"{record_file},,\n")

for wheel in wheels.values():
    wheel.unlink()
print(f"{merged_wheel.name}: {merged_wheel.stat().st_size / 1e6:.1f} MB, merged from {len(wheels)} wheels")
