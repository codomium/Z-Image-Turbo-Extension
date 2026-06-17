"""
install.py for Z-Image Turbo GGUF Extension
Runs automatically when the extension is installed or updated via the WebUI Extensions tab.
Installs/upgrades pip dependencies to the minimum required versions.
"""
import pkg_resources
import os
from pathlib import Path
from typing import Tuple, Optional


repo_root = Path(__file__).parent
main_req_file = repo_root / "requirements.txt"


def comparable_version(version: str) -> Tuple:
    """Convert version string to comparable tuple, ignoring non-numeric suffixes."""
    parts = []
    for part in version.split("."):
        # Strip pre-release suffixes like "rc1", "a0", etc.
        numeric = ""
        for ch in part:
            if ch.isdigit():
                numeric += ch
            else:
                break
        parts.append(int(numeric) if numeric else 0)
    return tuple(parts)


def get_installed_version(package: str) -> Optional[str]:
    try:
        return pkg_resources.get_distribution(package).version
    except Exception:
        return None


def extract_base_package(package_string: str) -> str:
    return package_string.split("@git")[0].split("[")[0]


try:
    import launch
except ImportError:
    # Not running inside WebUI launch context — skip silently
    launch = None


def install_requirements(req_file: Path):
    if launch is None:
        print("[Z-Image-Turbo-Extension] launch module not available, skipping pip installs.")
        return

    if not req_file.is_file():
        print(f"[Z-Image-Turbo-Extension] requirements file not found: {req_file}")
        return

    with open(req_file, encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            try:
                if ">=" in line:
                    package_name, package_version = line.split(">=", 1)
                    package_name = package_name.strip()
                    package_version = package_version.strip()

                    installed_version = get_installed_version(package_name)
                    if installed_version:
                        if comparable_version(installed_version) >= comparable_version(package_version):
                            # Already at required version or newer
                            continue
                        launch.run_pip(
                            f"install -U {line}",
                            f"z-image-turbo requirement: upgrading {package_name} "
                            f"from {installed_version} to >={package_version}",
                        )
                    else:
                        launch.run_pip(
                            f"install {line}",
                            f"z-image-turbo requirement: installing {package_name}>={package_version}",
                        )

                elif "==" in line:
                    package_name, package_version = line.split("==", 1)
                    package_name = package_name.strip()
                    package_version = package_version.strip()

                    installed_version = get_installed_version(package_name)
                    if installed_version == package_version:
                        continue
                    launch.run_pip(
                        f"install -U {line}",
                        f"z-image-turbo requirement: changing {package_name} version "
                        f"from {installed_version} to {package_version}",
                    )

                else:
                    # No version specifier — just ensure installed
                    package_name = extract_base_package(line).strip()
                    if not launch.is_installed(package_name):
                        launch.run_pip(
                            f"install {line}",
                            f"z-image-turbo requirement: {package_name}",
                        )

            except Exception as e:
                print(f"[Z-Image-Turbo-Extension] Warning: failed to install '{line}': {e}")


install_requirements(main_req_file)
