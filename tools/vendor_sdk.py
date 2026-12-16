"""Bundles the Anthropic TypeScript SDK into one file the web app serves itself, so the page
loads no code from a CDN.

    python tools/vendor_sdk.py

Needs Node.js and npm. Packages come from the npm registry with exact versions and npm's integrity
checks; install scripts are disabled. The SDK tarball is also checked against the SHA-512 below,
copied from the registry. The output is kernelagent/web/vendor/anthropic-sdk-<version>.mjs plus a
VENDOR.txt that records what went into it and the bundle's SHA-256.
"""
from __future__ import annotations

import base64
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SDK_VERSION = "1.16.0"
SDK_INTEGRITY = "sha512-cznGnPGLEixzaTsH7h06/k2Bq3ZwE8KqP5j/bZrQ4fYv13SQUqu/dAEuGaK233sW1JPIzmWLr7zE51U0WNhIHQ=="
ESBUILD_VERSION = "0.28.2"

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "kernelagent" / "web" / "vendor"
OUT_NAME = f"anthropic-sdk-{SDK_VERSION}.mjs"


def run(cmd: list[str], cwd: Path) -> None:
    exe = shutil.which(cmd[0]) or cmd[0]  # npm/npx are .cmd files on Windows
    subprocess.run([exe, *cmd[1:]], cwd=cwd, check=True)


def main() -> None:
    if not shutil.which("npm"):
        sys.exit("npm not found. Install Node.js first.")
    with tempfile.TemporaryDirectory(prefix="ka-vendor-") as tmp:
        work = Path(tmp)
        (work / "package.json").write_text(json.dumps({
            "name": "ka-vendor", "private": True,
            "dependencies": {"@anthropic-ai/sdk": SDK_VERSION, "esbuild": ESBUILD_VERSION},
        }), encoding="utf-8")
        run(["npm", "install", "--ignore-scripts", "--no-audit", "--no-fund", "--save-exact"], work)

        lock = json.loads((work / "package-lock.json").read_text(encoding="utf-8"))
        sdk = lock["packages"]["node_modules/@anthropic-ai/sdk"]
        if sdk["version"] != SDK_VERSION or sdk["integrity"] != SDK_INTEGRITY:
            sys.exit(f"SDK integrity mismatch: got {sdk['version']} {sdk['integrity']}")

        (work / "entry.mjs").write_text('export { default } from "@anthropic-ai/sdk";\n', encoding="utf-8")
        esbuild = work / "node_modules" / ".bin" / ("esbuild.cmd" if sys.platform == "win32" else "esbuild")
        out = work / OUT_NAME
        subprocess.run([str(esbuild), "entry.mjs", "--bundle", "--format=esm", "--platform=browser",
                        "--target=es2020", "--minify", "--legal-comments=eof", f"--outfile={out.name}"],
                       cwd=work, check=True)

        VENDOR.mkdir(parents=True, exist_ok=True)
        for old in VENDOR.glob("anthropic-sdk-*.mjs"):
            old.unlink()
        shutil.copy(out, VENDOR / OUT_NAME)
        digest = hashlib.sha256((VENDOR / OUT_NAME).read_bytes()).digest()
        deps = {k.removeprefix("node_modules/"): v["version"] for k, v in lock["packages"].items()
                if k.startswith("node_modules/") and not v.get("dev") and "esbuild" not in k}

        # Every package inside the bundle keeps its license and notice files next to it.
        licenses = VENDOR / "licenses"
        shutil.rmtree(licenses, ignore_errors=True)
        licenses.mkdir()
        for name in deps:
            pkg_dir = work / "node_modules" / name
            spdx = json.loads((pkg_dir / "package.json").read_text(encoding="utf-8")).get("license", "?")
            found = [f for f in pkg_dir.iterdir() if f.is_file()
                     and f.name.upper().startswith(("LICENSE", "LICENCE", "NOTICE", "COPYING"))]
            if not found:
                sys.exit(f"{name} ({spdx}) ships no license file; add its license text by hand.")
            for f in found:
                shutil.copy(f, licenses / f"{name.replace('/', '__')}--{f.name}")
            deps[name] = f"{deps[name]} ({spdx})"
        (VENDOR / "VENDOR.txt").write_text(
            f"{OUT_NAME}\n"
            f"  Anthropic TypeScript SDK {SDK_VERSION} (npm, {SDK_INTEGRITY})\n"
            f"  bundled with esbuild {ESBUILD_VERSION} by tools/vendor_sdk.py\n"
            f"  packages inside: {', '.join(f'{k}@{v}' for k, v in sorted(deps.items()))}\n"
            f"  sha256-{base64.b64encode(digest).decode()}\n",
            encoding="utf-8")
    print(f"Wrote {VENDOR / OUT_NAME} ({(VENDOR / OUT_NAME).stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
