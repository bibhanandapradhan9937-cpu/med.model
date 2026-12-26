import sys
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent / "raw"
TDC_DATASETS = {
    "dili": "DILI",
    "herg": "hERG_Karim",
    "ames": "AMES",
}


def download(target=RAW_DIR):
    from tdc.single_pred import Tox

    folder = Path(target)
    folder.mkdir(parents=True, exist_ok=True)
    for endpoint, dataset in TDC_DATASETS.items():
        frame = Tox(name=dataset).get_data().rename(columns={"Drug": "smiles", "Y": "label"})
        frame = frame[["smiles", "label"]].dropna()
        path = folder / f"{endpoint}.csv"
        frame.to_csv(path, index=False)
        print(f"[{endpoint.upper()}] downloaded {len(frame)} rows ({dataset}) -> {path}")


def main():
    try:
        download()
    except ModuleNotFoundError as error:
        print(
            f"Error: {error}. Install PyTDC (Python 3.11-3.12: pip install -r requirements.txt) "
            "or prepare from seed via: python -m data.prepare --seed",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
