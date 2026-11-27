from hashlib import sha256
from io import BytesIO
import json
from math import isclose, isfinite, sqrt
from os import sep
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


STUDY = Path(__file__).resolve().parents[1] / "kajian"
RESULTS = STUDY / "results"
PRICE = "harga_rp_per_kg"
GREEN = "#17634D"
ORANGE = "#A34524"
MONTHS = "Januari Februari Maret April Mei Juni Juli Agustus September Oktober November Desember".split()
MODELS = {
    "naive": "Naif", "musiman5": "Naif musiman (5)",
    "drift60": "Drift (60)", "drift260": "Drift (260)",
    "ses02": "Pemulusan eksponensial (α = 0,2)", "ses05": "Pemulusan eksponensial (α = 0,5)",
    "ridge1": "Ridge (α = 1)", "ridge10": "Ridge (α = 10)",
}
CALENDAR = "Satu langkah mengikuti satu posisi Senin–Jumat dalam kalender studi, termasuk hari libur."
HORIZONS = (5, 10, 20)
PARTITIONS = {"Uji 2025": "uji_akhir", "Validasi 2023–2024": "validasi"}
ATTRIBUTION = "Wilayah dan jenis pasar mengikuti keterangan pengunduh ekspor PIHPS."
INTERVAL_SUMMARY = "results/uji_akhir/metrik_interval.csv"
FINAL_MANIFEST = "results/uji_akhir/selesai.json"


class StudyDataError(ValueError):
    pass


def number(value, digits=0):
    return f"{value:,.{digits}f}".translate(str.maketrans(",.", ".,"))


def date_label(value):
    return f"{value.day} {MONTHS[value.month - 1]} {value.year}"


def interval_summary_bytes(study):
    try:
        manifest = json.loads((study / FINAL_MANIFEST).read_text(encoding="utf-8"))
        expected = manifest["file_sha256"]["metrik_interval.csv"]
        if (not isinstance(expected, str) or len(expected) != 64
                or any(char not in "0123456789abcdef" for char in expected)):
            raise ValueError("SHA-256 metrik_interval.csv tidak valid")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise StudyDataError(f"{FINAL_MANIFEST} — {error}") from error

    try:
        content = (study / INTERVAL_SUMMARY).read_bytes()
    except OSError as error:
        raise StudyDataError(f"{INTERVAL_SUMMARY} — {error}") from error
    if sha256(content).hexdigest() != expected:
        raise StudyDataError(f"{INTERVAL_SUMMARY} — tidak cocok dengan hasil uji beku di {FINAL_MANIFEST}.")
    return content


def read_csv(path, *, dates=(), numeric=(), text=(), nullable=()):
    source = BytesIO(interval_summary_bytes(STUDY)) if path == INTERVAL_SUMMARY else STUDY / path
    try:
        data = pd.read_csv(source)
        required = set(dates + numeric + text)
        missing = required.difference(data.columns)
        if missing:
            raise ValueError(f"kolom wajib hilang ({', '.join(sorted(missing))})")
        if data.empty:
            raise ValueError("tabel kosong")
        for column in dates:
            data[column] = pd.to_datetime(data[column], format="%Y-%m-%d", errors="raise")
        for column in numeric:
            data[column] = pd.to_numeric(data[column], errors="raise")
            if not data[column].dropna().map(isfinite).all():
                raise ValueError(f"nilai nonfinit pada kolom {column}")
        if data[list(required.difference(nullable))].isna().any().any():
            raise ValueError("ada nilai kosong pada kolom wajib")
        return data
    except (OSError, ValueError) as error:
        raise StudyDataError(f"{path} — {error}") from error


def prices():
    path = "data/processed/harga_medium_i.csv"
    data = read_csv(path, dates=("tanggal",), numeric=(PRICE,),
                    text=("status_observasi",), nullable=(PRICE,))
    if not data[PRICE].notna().any() or data.tanggal.duplicated().any():
        raise StudyDataError(f"{path} — perlu harga tercatat dan tanggal unik.")
    return data[["tanggal", PRICE, "status_observasi"]].sort_values("tanggal")


def model_metrics(partition, horizon):
    path = f"results/{partition}/metrik.csv"
    data = read_csv(path, numeric=("horizon", "MAE", "RMSE", "n_prediksi_dinilai"),
                    text=("model", "periode", "masker"))
    rows = data.loc[
        (data.horizon == horizon) & (data.periode == "semua") & (data.masker == "per_horizon")
    ]
    if set(rows.model) != set(MODELS) or rows.model.duplicated().any():
        raise StudyDataError(f"{path} — konfigurasi model untuk h{horizon} tidak lengkap atau ganda.")
    return rows.sort_values("MAE")


def evaluation_data(partition, horizon):
    metrics = model_metrics(partition, horizon)
    path = f"results/{partition}/prediksi.csv"
    predictions = read_csv(path, dates=("tanggal_target",), numeric=("horizon", "aktual", "prediksi"),
                           text=("model",), nullable=("aktual", "prediksi"))
    predictions = predictions.loc[predictions.horizon == horizon]
    scored = predictions.dropna(subset=["aktual", "prediksi"])
    if scored.duplicated(["model", "tanggal_target"]).any():
        raise StudyDataError(f"{path} — ada tanggal target ganda untuk model pada h{horizon}.")
    for score in metrics.itertuples(index=False):
        rows = scored.loc[scored.model == score.model]
        errors = rows.prediksi - rows.aktual
        if (errors.empty or len(errors) != score.n_prediksi_dinilai
                or not isclose(errors.abs().mean(), score.MAE, rel_tol=1e-9, abs_tol=1e-9)
                or not isclose(sqrt(errors.pow(2).mean()), score.RMSE, rel_tol=1e-9, abs_tol=1e-9)):
            raise StudyDataError(
                f"results/{partition}/metrik.csv — MAE, RMSE, atau jumlah target untuk "
                f"{MODELS[score.model]} pada h{horizon} tidak cocok dengan {path}."
            )
    return metrics, predictions


def base(data, date="tanggal", *, tick_format="%m/%Y", ticks=alt.Undefined):
    return alt.Chart(data).encode(
        x=alt.X(f"{date}:T", title=None,
                axis=alt.Axis(format=tick_format, values=ticks, tickCount=5,
                              labelOverlap="greedy", labelFlush=True))
    )


def y(field):
    return alt.Y(f"{field}:Q", title="Harga (Rp/kg)", scale=alt.Scale(zero=False), axis=alt.Axis(format=",.0f"))


def draw(chart, description):
    chart = chart.properties(height=275, description=description).configure(
        locale=alt.Locale(number=alt.NumberLocale(decimal=",", thousands=".", grouping=[3], currency=["Rp", ""]))
    ).configure_view(stroke=None).configure_axis(
        gridColor="#DFE4DB", gridDash=[2, 4], domain=False, tickSize=0,
        labelColor="#465C50", labelFontSize=12, labelPadding=8, titlePadding=12,
    )
    st.altair_chart(chart, width="stretch", theme=None)


def price_legend(*labels, range_label=None):
    kinds = ("observed", "predicted")
    items = [
        f'<li><span class="{kind}" aria-hidden="true"></span>{label}</li>'
        for kind, label in zip(kinds, labels)
    ]
    if range_label:
        items.append(f'<li><span class="range" aria-hidden="true"></span>{range_label}</li>')
    st.html(f'<ul lang="id" aria-label="Legenda grafik" class="price-legend">{"".join(items)}</ul>')


def price_line(chart, field, date="tanggal", label="Harga tercatat", dashed=False):
    return chart.mark_line(
        color=ORANGE if dashed else GREEN, strokeWidth=2,
        strokeDash=[6, 4] if dashed else [1, 0],
        invalid="break-paths-filter-domains", point=alt.OverlayMarkDef(color=ORANGE, size=20) if dashed else False,
    ).encode(y=y(field), tooltip=[
        alt.Tooltip(f"{date}:T", title="Tanggal", format="%d/%m/%Y"),
        alt.Tooltip(f"{field}:Q", title=f"{label} (Rp/kg)", format=",.2f"),
    ])


def summary():
    data = prices()
    observed = data[PRICE].notna()
    latest = data.loc[observed].iloc[-1]
    st.html("""
        <section class="market-cover" lang="id">
          <p>Catatan Harga &nbsp; / &nbsp; Bandar Lampung</p>
          <h1>Harga beras Medium I</h1>
          <div>Pasar tradisional Kota Bandar Lampung · Januari 2018–Desember 2025</div>
        </section>
    """)
    st.caption(ATTRIBUTION)
    last, count, missing = st.columns(3)
    last.metric("Harga terakhir dalam studi", f"Rp{number(latest[PRICE])}/kg")
    last.caption(date_label(latest.tanggal))
    count.metric("Harga tercatat", number(observed.sum()))
    missing.metric("Tanggal tanpa harga", number((~observed).sum()))
    missing.caption(f"Dari {number(len(data))} posisi tanggal")
    st.subheader("Pergerakan harga 2018–2025")
    draw(price_line(base(data, tick_format="%Y"), PRICE),
         "Grafik harga tercatat dari 2018 sampai 2025 dalam rupiah per kilogram. "
         "Buka Riwayat harga untuk membaca tabel atau mengunduh datanya.")
    st.download_button(
        "Unduh laporan penelitian (PDF)", (STUDY / "laporan/laporan_akhir.pdf").read_bytes(),
        "laporan_harga_beras_bandar_lampung.pdf", "application/pdf", on_click="ignore",
    )
    with st.expander("Tentang data"):
        st.markdown(
            "Sumber harga adalah [PIHPS Bank Indonesia](https://www.bi.go.id/Hargapangan/Informasi/FAQ). "
            "Berkas ekspor memuat tanggal dan kualitas beras.\n\n"
            "Cakupan wilayah, satuan, dan definisi komoditas pada berkas produksi belum terkonfirmasi. "
            "Model dalam studi ini menggunakan riwayat harga."
        )


def history():
    data = prices()
    first, last = data.tanggal.min().date(), data.tanggal.max().date()
    st.title("Riwayat harga")
    st.caption("Beras Medium I · Pasar tradisional Kota Bandar Lampung · Rp/kg")
    date_col, view_col = st.columns([2, 1])
    with date_col:
        bounds = st.date_input("Rentang tanggal", (first, last), min_value=first, max_value=last, format="DD/MM/YYYY")
    with view_col:
        view = st.radio("Tampilan", ("Harian", "Rata-rata bulanan"), horizontal=True)
    if len(bounds) != 2:
        st.info("Pilih tanggal awal dan akhir.")
        return
    subset = data.loc[data.tanggal.between(*map(pd.Timestamp, bounds))]
    has_prices = subset[PRICE].notna().any()
    if not has_prices:
        st.info("Tidak ada harga tercatat pada periode ini. Ubah rentang tanggal untuk melihat harga.")
    if view == "Harian":
        tick_format = "%d/%m" if (bounds[1] - bounds[0]).days <= 90 else "%m/%Y"
        chart = base(subset, tick_format=tick_format)
        gaps = chart.transform_filter(f"!isValid(datum.{PRICE})").mark_tick(
            color=ORANGE, thickness=2, size=12
        ).encode(y=alt.value(268), tooltip=alt.Tooltip("tanggal:T", title="Tanggal tanpa harga", format="%d/%m/%Y"))
        if has_prices:
            daily = price_line(chart, PRICE)
            if subset[PRICE].isna().any():
                daily = daily + gaps
            if subset[PRICE].count() == 1:
                daily = daily + chart.mark_point(filled=True, color=GREEN, size=55).encode(y=y(PRICE))
            draw(daily, "Harga harian dalam rupiah per kilogram. Tanda di dasar grafik menandai tanggal tanpa harga. Data tersedia pada tabel.")
        if has_prices and subset[PRICE].isna().any():
            st.caption("Tanda di dasar grafik menunjukkan tanggal tanpa harga.")
        exported = subset
        table = subset.rename(columns={"tanggal": "Tanggal", PRICE: "Harga (Rp/kg)", "status_observasi": "Status"})
    else:
        exported = subset.groupby(subset.tanggal.dt.to_period("M").rename("bulan"))[PRICE].agg(
            rata_rata_rp_per_kg="mean", jumlah_pengamatan="count", jumlah_posisi="size"
        ).reset_index()
        exported["bulan"] = exported["bulan"].astype(str)
        if has_prices:
            plot = exported.assign(tanggal=pd.to_datetime(exported.bulan, format="%Y-%m"))
            draw(base(plot).mark_line(color=GREEN, point=True).encode(
                y=y("rata_rata_rp_per_kg"), tooltip=[
                    alt.Tooltip("bulan:N", title="Bulan"),
                    alt.Tooltip("rata_rata_rp_per_kg:Q", title="Rata-rata (Rp/kg)", format=",.2f"),
                    alt.Tooltip("jumlah_pengamatan:Q", title="Pengamatan"),
                ]
            ), "Rata-rata bulanan dalam rupiah per kilogram. Tabel memuat rata-rata dan jumlah pengamatan tiap bulan.")
        st.caption("Rata-rata memakai harga tercatat dalam rentang pilihan. Bulan pertama dan terakhir dapat tercakup sebagian.")
        table = exported.rename(columns={
            "bulan": "Bulan", "rata_rata_rp_per_kg": "Rata-rata (Rp/kg)",
            "jumlah_pengamatan": "Pengamatan", "jumlah_posisi": "Posisi tanggal",
        })
    st.dataframe(table, hide_index=True, width="stretch", placeholder="—", column_config={
        "Tanggal": st.column_config.DatetimeColumn(format="DD/MM/YYYY"),
        "Harga (Rp/kg)": st.column_config.NumberColumn(format="localized"),
        "Rata-rata (Rp/kg)": st.column_config.NumberColumn(format="%.2f"),
    })
    st.download_button(
        "Unduh CSV", exported.to_csv(index=False).encode("utf-8-sig"),
        "riwayat_harga_beras.csv", "text/csv", on_click="ignore",
    )


def evaluation():
    st.title("Evaluasi model")
    st.write("Model naif meneruskan harga terakhir. Model ini dipilih berdasarkan validasi 2023–2024 sebelum uji 2025.")
    period_col, horizon_col = st.columns(2)
    with period_col:
        period = st.radio("Periode evaluasi", tuple(PARTITIONS), horizontal=True)
    with horizon_col:
        horizon = st.radio("Horizon", HORIZONS, index=2, horizontal=True, format_func=lambda h: f"{h} langkah")
    st.caption(CALENDAR)
    partition = PARTITIONS[period]
    metrics, predictions = evaluation_data(partition, horizon)
    other_period = next(label for label in PARTITIONS if label != period) if horizon == 20 else None
    if other_period:
        other_metrics, _ = evaluation_data(PARTITIONS[other_period], horizon)
    selection = RESULTS / "validasi/seleksi.json"
    try:
        model = json.loads(selection.read_text(encoding="utf-8"))["model_terpilih"]
        if model not in MODELS:
            raise ValueError("model terpilih tidak dikenal")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise StudyDataError(f"results/validasi/seleksi.json — {error}") from error
    score = metrics.loc[metrics.model == model].iloc[0]
    mae, rmse, total = st.columns(3)
    mae.metric("MAE model terpilih", f"Rp{number(score.MAE, 2)}/kg")
    rmse.metric("RMSE model terpilih", f"Rp{number(score.RMSE, 2)}/kg")
    total.metric("Prediksi dinilai", number(score.n_prediksi_dinilai))
    st.caption("MAE adalah rata-rata selisih absolut. RMSE memberi bobot lebih besar pada kesalahan besar.")
    selected = predictions.loc[predictions.model == model]
    scored = selected.dropna(subset=["aktual", "prediksi"])
    first, last = scored.tanggal_target.agg(["min", "max"])
    st.caption(f"Tanggal target dinilai {date_label(first)} hingga {date_label(last)}. "
               "Tanggal asal sama untuk ketiga horizon.")
    chart = base(selected, "tanggal_target")
    st.subheader("Harga tercatat dan prediksi model terpilih")
    price_legend("Harga tercatat", "Prediksi")
    draw(price_line(chart, "aktual", "tanggal_target", "Harga tercatat") +
         price_line(chart, "prediksi", "tanggal_target", "Prediksi", dashed=True),
         f"Harga tercatat dan prediksi model {MODELS[model]} pada horizon {horizon} langkah. "
         "Garis utuh menunjukkan harga tercatat. Garis putus-putus menunjukkan prediksi.")
    absolute = scored.assign(galat=(scored.prediksi - scored.aktual).abs(),
                             bulan=scored.tanggal_target.dt.to_period("M").astype(str))
    monthly = absolute.groupby("bulan", as_index=False).galat.agg(MAE="mean", n="size")
    st.subheader("Galat menurut bulan target")
    monthly_chart = monthly.assign(tanggal=pd.to_datetime(monthly.bulan, format="%Y-%m"))
    draw(alt.Chart(monthly_chart).mark_bar(color=GREEN).encode(
        x=alt.X("tanggal:T", timeUnit="yearmonth", title="Bulan target",
                axis=alt.Axis(format="%m/%y", tickCount=5, labelOverlap="greedy")),
        y=alt.Y("MAE:Q", title="MAE (Rp/kg)"),
        tooltip=[alt.Tooltip("bulan:O", title="Bulan"), alt.Tooltip("MAE:Q", title="MAE (Rp/kg)", format=".2f"),
                 alt.Tooltip("n:Q", title="Target dinilai")],
    ), "Rata-rata galat absolut per bulan target dalam rupiah per kilogram. "
       "Buka Lihat angka per bulan untuk membaca nilai dan jumlah target.")
    with st.expander("Lihat angka per bulan"):
        st.dataframe(monthly.rename(columns={"bulan": "Bulan target", "n": "Target dinilai"}),
                     hide_index=True, width="stretch", column_config={
                         "MAE": st.column_config.NumberColumn("MAE (Rp/kg)", format="%.2f")
                     })
    if partition == "uji_akhir" and horizon == 20 and model == "naive":
        changed = absolute.loc[absolute.galat > 0, "galat"]
        if not changed.empty:
            st.caption(f"Pada {len(changed)} target yang harganya berbeda dari harga acuan, "
                       f"MAE mencapai Rp{number(changed.mean(), 2)}/kg. Kelompok ini diketahui setelah harga target tercatat.")
    st.subheader("Perbandingan konfigurasi model")
    st.caption("Naif musiman lima langkah menghasilkan prediksi yang sama dengan naif pada horizon 5, 10, dan 20.")
    table = metrics.assign(Model=metrics.model.map(MODELS))
    table["Terpilih pada validasi"] = metrics.model == model
    table = table[["Model", "Terpilih pada validasi", "MAE", "RMSE", "n_prediksi_dinilai"]].rename(
        columns={"n_prediksi_dinilai": "Prediksi dinilai"}
    )
    if other_period:
        table["MAE pembanding"] = metrics.model.map(other_metrics.set_index("model").MAE)
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "MAE": st.column_config.NumberColumn(f"MAE {period} (Rp/kg)", format="%.2f"),
        "RMSE": st.column_config.NumberColumn("RMSE (Rp/kg)", format="%.2f"),
        **({"MAE pembanding": st.column_config.NumberColumn(f"MAE {other_period} (Rp/kg)", format="%.2f")}
           if other_period else {}),
    })
    with st.expander("Lihat harga dan prediksi per tanggal"):
        comparison = selected[["tanggal_target", "aktual", "prediksi"]].rename(columns={
            "tanggal_target": "Tanggal target", "aktual": "Harga tercatat (Rp/kg)", "prediksi": "Prediksi (Rp/kg)",
        })
        st.dataframe(comparison, hide_index=True, width="stretch", placeholder="—", column_config={
            "Tanggal target": st.column_config.DatetimeColumn(format="DD/MM/YYYY"),
            "Harga tercatat (Rp/kg)": st.column_config.NumberColumn(format="localized"),
            "Prediksi (Rp/kg)": st.column_config.NumberColumn(format="%.2f"),
        })


def simulation():
    path = "results/ramalan_historis_2026.csv"
    forecast = read_csv(path, dates=("asal", "tanggal_target"), text=("model",),
                        numeric=("horizon", "prediksi", "bawah80", "atas80", "bawah95", "atas95"))
    if (len(forecast) != 20 or set(forecast.horizon) != set(range(1, 21))
            or forecast.asal.nunique() != 1 or set(forecast.model) != {"naive"}):
        raise StudyDataError(f"{path} — perlu satu asal, model naif, dan horizon unik 1–20.")
    forecast = forecast.sort_values("horizon")
    origin = forecast.asal.iloc[0]
    expected = pd.bdate_range(origin + pd.offsets.BDay(), periods=len(forecast))
    if not pd.DatetimeIndex(forecast.tanggal_target).equals(expected):
        raise StudyDataError(f"{path} — tanggal target harus mengikuti 20 langkah Senin–Jumat setelah tanggal asal.")
    if not ((forecast.bawah95 <= forecast.bawah80) & (forecast.bawah80 <= forecast.prediksi)
            & (forecast.prediksi <= forecast.atas80) & (forecast.atas80 <= forecast.atas95)).all():
        raise StudyDataError(f"{path} — batas interval tidak konsisten.")
    last = forecast.set_index("horizon").loc[20]
    st.title("Simulasi ramalan")
    st.write(f"Asal ramalan **{date_label(origin)}** · 20 langkah hingga {date_label(last.tanggal_target)}")
    st.caption(f"Simulasi memakai informasi yang tersedia pada akhir 2025. {CALENDAR}")
    level = st.radio("Rentang prediksi empiris", (80, 95), index=1, horizontal=True, format_func=lambda v: f"{v}%")
    low, high = f"bawah{level}", f"atas{level}"
    path = INTERVAL_SUMMARY
    coverage = read_csv(path, text=("model",),
                        numeric=("horizon", "level_persen", "n", "cakupan_persen", "lebar_rata_rata"))
    coverage = coverage.loc[(coverage.model == last.model) & (coverage.level_persen == level)].sort_values("horizon")
    if tuple(coverage.horizon) != HORIZONS:
        raise StudyDataError(f"{path} — perlu satu hasil uji untuk setiap h5, h10, dan h20 pada tingkat {level}%.")
    if not coverage.cakupan_persen.between(0, 100).all() or not coverage.lebar_rata_rata.ge(0).all():
        raise StudyDataError(f"{path} — cakupan harus 0–100% dan lebar rentang minimal nol.")
    counts = [
        model_metrics("uji_akhir", horizon).set_index("model").at[last.model, "n_prediksi_dinilai"]
        for horizon in HORIZONS
    ]
    if tuple(coverage.n) != tuple(counts) or any(n <= 0 or int(n) != n for n in counts):
        raise StudyDataError(f"{path} — jumlah target tidak cocok dengan results/uji_akhir/metrik.csv.")
    point, interval = st.columns(2)
    point.metric("Prediksi langkah ke-20", f"Rp{number(last.prediksi)}/kg")
    interval.metric(f"Rentang {level}% pada langkah ke-20", f"Rp{number(last[low])}–{number(last[high])}/kg")
    historical = prices().loc[lambda data: data.tanggal <= origin].tail(40)
    ticks = [origin, last.tanggal_target]
    if not historical.empty:
        ticks = [historical.tanggal.iloc[0], historical.tanggal.iloc[len(historical) // 2], *ticks]
    ticks = [alt.DateTime(year=day.year, month=day.month, date=day.day) for day in dict.fromkeys(ticks)]
    chart = base(forecast, "tanggal_target", tick_format="%d/%m", ticks=ticks)
    band = chart.mark_area(color=ORANGE, opacity=0.17).encode(
        y=y(low), y2=f"{high}:Q", tooltip=[
            alt.Tooltip("tanggal_target:T", title="Tanggal", format="%d/%m/%Y"),
            alt.Tooltip(f"{low}:Q", title="Batas bawah (Rp/kg)", format=",.0f"),
            alt.Tooltip(f"{high}:Q", title="Batas atas (Rp/kg)", format=",.0f"),
        ]
    )
    marker = forecast[["asal"]].drop_duplicates()
    origin_rule = alt.Chart(marker).mark_rule(color="#56665D", strokeDash=[3, 3]).encode(x="asal:T")
    price_legend("Harga tercatat", "Ramalan", range_label=f"Rentang empiris {level}%")
    draw(band + price_line(base(historical, tick_format="%d/%m", ticks=ticks), PRICE) +
         price_line(chart, "prediksi", "tanggal_target", "Ramalan", dashed=True) + origin_rule,
         f"Harga tercatat dan simulasi dari {date_label(origin)}, dengan rentang empiris {level}%. "
         "Batas per tanggal tersedia pada tabel Rincian simulasi per tanggal.")
    st.caption("Garis vertikal menandai tanggal asal ramalan.")
    st.caption("Model naif meneruskan harga terakhir sehingga ramalannya tetap datar. Rentang dihitung dari kesalahan pada validasi.")
    zero_width = forecast.loc[forecast[low] == forecast[high], "horizon"]
    if not zero_width.empty:
        steps = ", ".join(str(int(step)) for step in zero_width)
        st.info(f"Pada langkah {steps}, batas berimpit karena kuantil galat absolut validasi bernilai nol. "
                "Harga target tetap dapat berubah.")
    st.subheader(f"Cakupan rentang nominal {level}% pada uji 2025")
    st.caption("Cakupan menunjukkan persentase target uji di dalam rentang. Asal prediksi bertumpang tindih "
               "dan periode validasi dipakai untuk pemilihan model serta kalibrasi.")
    st.dataframe(coverage[["horizon", "n", "cakupan_persen", "lebar_rata_rata"]],
                 hide_index=True, width="stretch", column_config={
                     "horizon": "Langkah", "n": "Target dinilai",
                     "cakupan_persen": st.column_config.NumberColumn("Cakupan aktual (%)", format="%.2f"),
                     "lebar_rata_rata": st.column_config.NumberColumn("Lebar (Rp/kg)", format="%.0f"),
                 })
    st.subheader("Rincian simulasi per tanggal")
    table = forecast[["horizon", "tanggal_target", "prediksi", low, high]].rename(columns={
        "horizon": "Langkah", "tanggal_target": "Tanggal target", "prediksi": "Prediksi (Rp/kg)",
        low: "Batas bawah (Rp/kg)", high: "Batas atas (Rp/kg)",
    })
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Tanggal target": st.column_config.DatetimeColumn(format="DD/MM/YYYY"),
        **{col: st.column_config.NumberColumn(format="localized") for col in table.columns if col.endswith("(Rp/kg)")},
    })


def render_page(render):
    try:
        render()
    except (StudyDataError, FileNotFoundError) as error:
        st.error("Data untuk halaman ini tidak dapat diverifikasi. Gunakan paket rilis lengkap atau buka halaman lain.")
        detail = str(error).replace(str(STUDY) + sep, "")
        st.text(detail)


def main():
    st.set_page_config(page_title="Harga Beras Bandar Lampung", layout="wide")
    st.html("<script>document.documentElement.lang = 'id';</script>", unsafe_allow_javascript=True)
    st.html(Path(__file__).with_name("editorial.css"))
    page = st.navigation([
        st.Page(summary, title="Ringkasan", default=True),
        st.Page(history, title="Riwayat harga", url_path="riwayat"),
        st.Page(evaluation, title="Evaluasi model", url_path="evaluasi"),
        st.Page(simulation, title="Simulasi ramalan", url_path="simulasi"),
    ], position="top")
    render_page(page.run)


if __name__ == "__main__":
    main()
