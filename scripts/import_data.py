"""Import only root-level CSVs from the course archive; never commit them."""
import argparse
import shutil
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def import_archive(archive, destination):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        entries=[x for x in z.infolist() if not x.is_dir() and x.filename.lower().endswith(".csv")]
        if not entries:
            raise ValueError("no CSV files in archive")
        for entry in entries:
            if Path(entry.filename).name != entry.filename or "\\" in entry.filename:
                raise ValueError("expected root-level CSV files only")
            if (destination/entry.filename).exists():
                raise FileExistsError(f"will not overwrite {entry.filename}")
        for entry in entries:
            with z.open(entry) as source, (destination/entry.filename).open("wb") as target:
                shutil.copyfileobj(source,target)
    return len(entries)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--destination",type=Path,default=ROOT/"data/raw")
    args=parser.parse_args()
    print(f"Imported {import_archive(args.archive,args.destination)} CSV files to {args.destination}")
