import urllib.request
from pathlib import Path

from tqdm import tqdm


def download_file(url: str, path: Path) -> None:
    """Download `url` to `path` with a progress bar.

    The data goes to a temporary `<path>.part` file, renamed to `path` only once the download is complete:
    an interrupted download never leaves a truncated file at `path`.
    """
    path = Path(path)
    tmp_path = path.with_name(path.name + ".part")
    with tqdm(unit="B", unit_scale=True, unit_divisor=1024, desc=path.name[:20]) as bar:
        def update(block_num: int, block_size: int, total_size: int) -> None:
            done = block_num * block_size
            if total_size > 0:
                bar.total, done = total_size, min(done, total_size)
            bar.update(done - bar.n)

        urllib.request.urlretrieve(url, tmp_path, reporthook=update)
    tmp_path.rename(path)
