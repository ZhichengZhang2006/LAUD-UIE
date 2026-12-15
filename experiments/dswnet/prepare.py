"""Build the author modules from a verified checkout, without MMagic runtime."""
import hashlib
import sys
from pathlib import Path

REVISION = "5b1116a46ba836f051e91296bb3026e82212b6af"
MODULES = {
    "editors/SFW/sfw.py": "ba85999ca9f539727e7eed63daf6876e6eec91be27d02b9379b0d5c63c868633",
    "losses/ssim_loss.py": "e7cc022fd77534f19c6876da7548ad8b2c5f777e7ae9c98490ed2968bd440c07",
}


def build(checkout, destination):
    destination.mkdir(exist_ok=True, parents=True)
    for name, expected in MODULES.items():
        source = (checkout / "mmagic/models" / name).read_text(encoding="utf8")
        if hashlib.sha256(source.encode()).hexdigest() != expected:
            raise ValueError(f"Expected ssssh-cv/DSWNet@{REVISION} for {name}")
        lines = source.split("def measure_inference_time(")[0].splitlines()
        code = [s for s in lines if not s.startswith(
            ("from mmcv.", "from mmengine.", "from mmagic.", "from einops ", "@MODELS."))]
        header = f"# Generated from https://github.com/ssssh-cv/DSWNet/blob/{REVISION}/mmagic/models/{name}\n"
        (destination / Path(name).name).write_bytes((header + "\n".join(code) + "\n").encode())


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
