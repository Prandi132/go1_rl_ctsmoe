"""Fetch Go1 runtime assets. Run `./go1_rl_moects.sh --fetch-go1-assets`."""

import argparse
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import urlopen


DEFAULT_ASSET_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2"
DESTINATION = Path(__file__).resolve().parents[2] / "source/go1_rl_moects/go1_rl_moects/assets"
ASSETS = (
    ("Robots/Unitree/Go1/Props/instanceable_meshes.usd", "usd/Props/instanceable_meshes.usd"),
    ("Robots/Unitree/Go1/go1.usd", "usd/go1.usd"),
    ("ActuatorNets/Unitree/unitree_go1.pt", "actuators/unitree_go1.pt"),
)


def install_asset(root: str, source: str, destination: Path) -> None:
    """Store one asset atomically so interrupted downloads can be retried."""
    if destination.is_file() and destination.stat().st_size:
        return
    suffix = f"Isaac/IsaacLab/{source}"
    if urlsplit(root).scheme in {"http", "https", "file"}:
        origin = f"{root.rstrip('/')}/{suffix}"
    else:
        origin = (Path(root).expanduser().resolve() / suffix).as_uri()

    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        temporary_path = Path(temp.name)
        try:
            with urlopen(origin, timeout=120) as response:
                expected_size = response.headers.get("Content-Length")
                copyfileobj(response, temp)
            temp.flush()
            size = temporary_path.stat().st_size
            if not size or (expected_size is not None and size != int(expected_size)):
                raise OSError(f"received {size} bytes (expected {expected_size or 'a non-empty file'})")
            temp.close()
            temporary_path.replace(destination)
        except OSError as exc:
            raise RuntimeError(f"Could not install {destination.name} from {origin}: {exc}") from exc
        finally:
            temporary_path.unlink(missing_ok=True)
    print(f"Installed {destination.relative_to(DESTINATION)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", default=os.environ.get("ISAACSIM_ASSET_ROOT") or DEFAULT_ASSET_ROOT)
    args = parser.parse_args()
    for source, destination in ASSETS:
        install_asset(args.asset_root, source, DESTINATION / destination)


if __name__ == "__main__":
    main()
