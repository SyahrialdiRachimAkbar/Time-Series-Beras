"""Build and test the Streamlit release before replacing its ZIP."""

from hashlib import file_digest
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = (
    ".gitattributes",
    ".streamlit/config.toml",
    "dashboard/Catatan_Harga.pdf",
    "dashboard/DESAIN.md",
    "dashboard/README.md",
    "dashboard/build_release.py",
    "dashboard/editorial.css",
    "dashboard/requirements.txt",
    "dashboard/smoke_test.py",
    "dashboard/streamlit_app.py",
    "kajian/data/processed/harga_medium_i.csv",
    "kajian/laporan/laporan_akhir.pdf",
    "kajian/results/ramalan_historis_2026.csv",
    "kajian/results/uji_akhir/metrik.csv",
    "kajian/results/uji_akhir/metrik_interval.csv",
    "kajian/results/uji_akhir/prediksi.csv",
    "kajian/results/uji_akhir/selesai.json",
    "kajian/results/validasi/metrik.csv",
    "kajian/results/validasi/prediksi.csv",
    "kajian/results/validasi/seleksi.json",
)


def main():
    output = ROOT / "rilis_streamlit.zip"
    with TemporaryDirectory(dir=ROOT) as directory:
        scratch = Path(directory)
        candidate = scratch / output.name
        with ZipFile(candidate, "x", compression=ZIP_DEFLATED) as archive:
            for relative in MANIFEST:
                entry = ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, (ROOT / relative).read_bytes(), compress_type=ZIP_DEFLATED)
        extracted = scratch / "release"
        with ZipFile(candidate) as archive:
            bad_file = archive.testzip()
            if bad_file:
                raise ValueError(f"ZIP rusak pada berkas {bad_file}")
            archive.extractall(extracted)
        run([sys.executable, "-B", "dashboard/smoke_test.py"], cwd=extracted, check=True)
        candidate.replace(output)
    with output.open("rb") as release:
        digest = file_digest(release, "sha256").hexdigest()
    output.with_suffix(".zip.sha256").write_bytes(f"{digest}  {output.name}\n".encode("ascii"))
    print(f"{output} · {len(MANIFEST)} berkas · smoke test lulus")


if __name__ == "__main__":
    main()
