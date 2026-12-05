import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = re.compile(r"\.(c|h|cpp|mm|metal|py)$")
LOCAL_DIRS = {"models", "third_party", ".venv", ".tmp", "build"}
FRAMEWORKS = {"Metal", "Foundation", "Accelerate", "IOKit"}
errors = []


def fail(where, msg):
    errors.append(f"{where}: {msg}")


files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True,
                       check=True).stdout.split()
files = [f for f in files if (ROOT / f).is_file()]
for f in files:
    if f.split("/")[0] in LOCAL_DIRS:
        fail(f, "models, third-party sources, the venv, build output and temporary files are never committed")

for f in (f for f in files if CODE.search(f)):
    lines = (ROOT / f).read_text(errors="replace").split("\n")
    if len(lines) - 1 > 1000:
        fail(f, f"{len(lines) - 1} lines, the limit is 1000")
    mark = "#" if f.endswith(".py") else "//"
    for i in range(1, len(lines)):
        a, b = lines[i - 1].strip(), lines[i].strip()
        if a.startswith(mark) and b.startswith(mark) and not a.startswith("#!"):
            fail(f"{f}:{i}", "comments are at most one line")
    if mark == "//":
        for i, line in enumerate(lines):
            if "/*" in line and "*/" not in line:
                fail(f"{f}:{i + 1}", "comments are at most one line")

for f in (f for f in files if f.startswith("src/") and CODE.search(f) and f != "src/log.h"):
    text = (ROOT / f).read_text()
    for i, line in enumerate(text.split("\n")):
        where = f"{f}:{i + 1}"
        if re.search(r"\b(abort|_exit|quick_exit)\s*\(", line) or (re.search(r"\bexit\s*\(", line) and f != "src/main.cpp"):
            fail(where, "fatal errors go through MINF_FAIL")
        if re.search(r"catch\s*\([^)]*\)\s*\{\s*\}", line):
            fail(where, "never swallow errors")
        m = re.search(r'fprintf\s*\(\s*stderr\s*,\s*"([^"]*)', line)
        if m and not m.group(1).startswith(("[minf]", "usage:")):
            fail(where, "stderr logs start with [minf] (use MINF_LOG)")
    if f.endswith(".h") and re.search(r"#import|@interface|@protocol|\bid\s*<|\bMTL[A-Z]\w*|\bNS[A-Z]\w*\s*\*", text):
        fail(f, "headers expose only C++ types (hold Metal objects as void *)")
    if f.endswith(".mm") and "__has_feature(objc_arc)" not in text:
        fail(f, "Objective-C++ sources check for ARC with __has_feature(objc_arc)")

cmake = (ROOT / "CMakeLists.txt").read_text()
m = re.search(r"target_link_libraries\(minf ([^)]*)\)", cmake)
linked = set(re.findall(r"-framework (\w+)", m.group(1))) if m else set()
if not m or re.sub(r'"-framework \w+"', "", m.group(1)).strip() or not linked <= FRAMEWORKS:
    fail("CMakeLists.txt", f"minf links only system frameworks {sorted(FRAMEWORKS)}")

for f in (f for f in files if f.endswith(".md") and not f.startswith("bench/")):
    for i, line in enumerate((ROOT / f).read_text().split("\n")):
        if re.search(r"[　-鿿＀-￯]", line):
            fail(f"{f}:{i + 1}", "documentation is in English")

for e in errors:
    print(f"[conventions] {e}")
sys.exit(1 if errors else 0)
