"""Periksa angka dan interaksi utama dari salinan rilis."""

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

import streamlit_app as app


def page(name, expected_error=None):
    test = AppTest.from_string(
        f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
        f"from streamlit_app import render_page, {name}\nrender_page({name})",
        default_timeout=25,
    ).run()
    assert not test.exception
    if expected_error:
        assert len(test.error) == 1
        assert any(expected_error in detail.value for detail in test.text)
        assert not test.metric
    else:
        assert not test.error
    return test


def check_pages():
    summary = page("summary")
    assert "Rp15.300/kg" in [metric.value for metric in summary.metric]
    assert len(summary.get("download_button")) == 1
    history = page("history")
    history.radio[0].set_value("Rata-rata bulanan").run()
    assert len(history.dataframe[0].value) == 96
    day = date(2018, 1, 1)
    history.date_input[0].set_value((day, day)).run()
    assert history.info[0].value.startswith("Tidak ada harga")
    assert len(history.get("download_button")) == 1
    evaluation = page("evaluation")
    assert evaluation.metric[0].value == "Rp129,75/kg"
    assert "MAE pembanding" in evaluation.dataframe[1].value
    predictions = pd.read_csv(app.RESULTS / "uji_akhir/prediksi.csv")
    scored = predictions.query("model == 'naive' and horizon == 20")
    by_month = scored.error.abs().groupby(scored.tanggal_target.str[:7]).agg(["mean", "size"])
    assert round((by_month["mean"] * by_month["size"]).sum() / by_month["size"].sum(), 2) == 129.75
    shown = evaluation.dataframe[0].value.set_index("Bulan target")
    pd.testing.assert_series_equal(shown.MAE, by_month["mean"], check_names=False)
    evaluation.radio[1].set_value(10).run()
    metrics = evaluation.dataframe[1].value
    assert pd.api.types.is_numeric_dtype(metrics.MAE)
    assert pd.api.types.is_numeric_dtype(metrics.RMSE)
    assert round(metrics.MAE.min(), 2) == 80.99
    assert round(metrics.MAE.max(), 2) == 100.74
    simulation = page("simulation")
    assert simulation.metric[1].value == "Rp14.650\u201315.950/kg"
    assert simulation.dataframe[0].value.iloc[-1].cakupan_persen == 100
    simulation.radio[0].set_value(80).run()
    assert "langkah 1, 2" in simulation.info[0].value
    assert round(simulation.dataframe[0].value.iloc[-1].cakupan_persen, 2) == 89.67


def check_release_edge_cases():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "harga.csv"
        with patch.object(app, "STUDY", root):
            for content, reason in (("tanggal\n2025-12-31\n", "kolom wajib hilang"),
                                    ("tanggal,harga\n", "tabel kosong"),
                                    ("tanggal,harga\n2025-12-31,abc\n", "abc")):
                path.write_text(content, encoding="utf-8")
                try:
                    app.read_csv("harga.csv", dates=("tanggal",), numeric=("harga",))
                except app.StudyDataError as error:
                    assert "harga.csv" in str(error) and reason in str(error)
                else:
                    raise AssertionError(reason)
    original = app.read_csv

    def reversed_forecast(path, **kwargs):
        data = original(path, **kwargs)
        return data.iloc[::-1] if path.endswith("ramalan_historis_2026.csv") else data

    with patch.object(app, "read_csv", reversed_forecast):
        simulation = page("simulation")
        assert simulation.metric[1].value == "Rp14.650\u201315.950/kg"
        assert list(simulation.dataframe[1].value.Langkah) == list(range(1, 21))

    def check_modified_csv(filename, transform, page_name, message):
        def read_modified(path, **kwargs):
            data = original(path, **kwargs)
            return transform(data) if path == filename else data

        with patch.object(app, "read_csv", read_modified):
            page(page_name, expected_error=message)

    def wrong_mae(data):
        mask = ((data.model == "naive") & (data.horizon == 20)
                & (data.periode == "semua") & (data.masker == "per_horizon"))
        return data.assign(MAE=data.MAE.mask(mask, 1))

    check_modified_csv("results/uji_akhir/metrik.csv", wrong_mae, "evaluation",
                       "tidak cocok dengan results/uji_akhir/prediksi.csv")
    for field, value, message in (
        ("cakupan_persen", 150, "cakupan harus"),
        ("lebar_rata_rata", -1, "lebar rentang minimal nol"),
        ("n", 241, "jumlah target tidak cocok"),
    ):
        check_modified_csv("results/uji_akhir/metrik_interval.csv",
                           lambda data: data.assign(**{field: value}), "simulation", message)
    check_modified_csv("results/ramalan_historis_2026.csv",
                       lambda data: data.assign(tanggal_target=data.tanggal_target + pd.Timedelta(days=2)),
                       "simulation", "tanggal target harus mengikuti 20 langkah")


def check_interval_integrity():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for relative in (app.INTERVAL_SUMMARY, "results/ramalan_historis_2026.csv"):
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            (root / relative).write_bytes((app.STUDY / relative).read_bytes())

        manifest = root / app.FINAL_MANIFEST
        original_manifest = (app.STUDY / app.FINAL_MANIFEST).read_bytes()
        coverage = root / app.INTERVAL_SUMMARY
        original = coverage.read_bytes()
        wrong = original.replace(b"naive,20,95,242,100.0,", b"naive,20,95,242,95.0,")
        assert wrong != original
        with patch.object(app, "STUDY", root):
            page("simulation", expected_error=app.FINAL_MANIFEST)
            manifest.write_text("{", encoding="utf-8")
            page("simulation", expected_error=app.FINAL_MANIFEST)
            manifest.write_bytes(original_manifest)
            coverage.write_bytes(wrong)
            test = page("simulation", expected_error="tidak cocok dengan hasil uji beku")
            assert not test.dataframe


if __name__ == "__main__":
    check_pages()
    check_release_edge_cases()
    check_interval_integrity()
    print("Lulus: empat halaman, metrik, interval, data kosong, skema, dan urutan horizon.")
