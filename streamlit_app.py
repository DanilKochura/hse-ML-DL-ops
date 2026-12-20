from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


EXAMPLES = Path(__file__).parent / "examples"
PRICE = "Цена за ночь"
ACTUAL = "Фактическая цена"


def read_predictions(source, label):
    table = pd.read_csv(source)

    if "prediction" not in table:
        st.error(f"«{label}» — добавьте столбец prediction.")
        st.stop()

    names = {"prediction": PRICE, "price": ACTUAL}
    data = pd.DataFrame()
    for column, title in names.items():
        if column not in table:
            continue
        prices = pd.to_numeric(table[column], errors="coerce")
        data[title] = prices

    data["Выборка"] = label
    return data


# страница распределений
def show_predictions(data, colors):
    st.subheader("Сравнение выборок")
    summary = data.groupby("Выборка", sort=False)[PRICE].agg(
        Объявления="size",
        Средняя="mean",
        Медиана="median",
        P95=lambda x: x.quantile(0.95),
    )
    st.dataframe(summary.round(2))

    st.subheader("Распределение прогнозов")
    limits = [0, 50, 100, 150, 200, 250, 300, 400, 500, 750, 1000]
    intervals = [f"{a}–{b}" for a, b in zip(limits, limits[1:])] + ["1000+"]
    bins = pd.cut(data[PRICE], bins=limits + [float("inf")], labels=intervals, right=False)
    shares = pd.crosstab(
        bins.rename("Интервал"),
        data["Выборка"],
        normalize="columns",
        dropna=False
    )

    bars = px.bar(
        shares.reset_index().melt(id_vars="Интервал", value_name="Доля"),
        x="Интервал",
        y="Доля",
        color="Выборка",
        barmode="group",
        color_discrete_map=colors,
        labels={"Интервал": PRICE},
    )
    st.plotly_chart(bars)

    st.subheader("Медиана и разброс цен")
    boxes = px.box(
        data,
        x=PRICE,
        y="Выборка",
        color="Выборка",
        color_discrete_map=colors,
    )
    boxes.update_layout(showlegend=False)
    st.plotly_chart(boxes)

# страница качества
def show_quality(data, colors):
    if data[ACTUAL].isna().any():
        st.info("У базовой выборки нет price. Метрики рассчитаны только для новой выборки.")
    rows = data.dropna(subset=[ACTUAL]).rename(columns={PRICE: "Прогноз"})
    rows["Ошибка"] = rows["Прогноз"] - rows[ACTUAL]
    rows["Абсолютная ошибка"] = rows["Ошибка"].abs()
    st.subheader("Точность прогноза")
    metrics = rows.groupby("Выборка", sort=False)["Ошибка"].agg(
        Объявления="size",
        MAE=lambda x: x.abs().mean(),
        RMSE=lambda x: (x.pow(2).mean()) ** 0.5,
        Bias="mean",
    )
    st.dataframe(metrics.round(2))

    st.subheader("Фактическая цена и прогноз")
    scatter = px.scatter(
        rows, x=ACTUAL, y="Прогноз", color="Выборка", opacity=0.55,
        color_discrete_map=colors, hover_data=["Ошибка"],
    )
    upper = rows[[ACTUAL, "Прогноз"]].max().max()
    scatter.add_shape(type="line", x0=0, y0=0, x1=upper, y1=upper,
                      line=dict(color="gray", dash="dash"))
    st.plotly_chart(scatter)
    st.caption("Выше пунктирной линии модель завысила цену, ниже — занизила.")

    st.subheader("Распределение ошибок")
    errors = px.histogram(
        rows, x="Ошибка", color="Выборка", histnorm="percent",
        barmode="overlay", opacity=0.6, color_discrete_map=colors,
        labels={"Ошибка": "Прогноз минус фактическая цена"},
    )
    errors.update_yaxes(title="Доля объявлений, %")
    errors.add_vline(x=0, line_dash="dash")
    st.plotly_chart(errors)

    st.subheader("20 самых больших ошибок")
    columns = ["Выборка", ACTUAL, "Прогноз", "Ошибка", "Абсолютная ошибка"]
    top = rows.nlargest(20, "Абсолютная ошибка")
    st.dataframe(top[columns].round(2), hide_index=True)


st.set_page_config(page_title="Прогноз цен на Airbnb", layout="wide")
source = st.radio("Источник данных", ["Пример", "Загрузить CSV"], horizontal=True)

if source == "Пример":
    st.caption(
        "Сравниваем прогнозы одной модели для объявлений Airbnb от 19 июня и 17 сентября 2026 года. "
        "Оба среза взяты из тестовой выборки со случайным разбиением строк."
    )
    reference = EXAMPLES / "reference.csv"
    current = EXAMPLES / "current.csv"
    labels = ["Июнь", "Сентябрь"]
else:
    st.caption(
        "Загрузите новый CSV с прогнозами. По умолчанию сравниваем с июнем 2026 года. "
        "Обязателен столбец prediction с прогнозами. Для оценки качества добавьте price с фактическими ценами."
    )
    left, right = st.columns(2)
    current = left.file_uploader("Новая выборка", type="csv")
    reference = right.file_uploader("Своя базовая выборка (необязательно)", type="csv")
    if current is None:
        st.stop()
    labels = ["Базовая", "Новая"]
    if reference is None:
        reference = EXAMPLES / "reference.csv"
        labels[0] = "Июнь 2026"

colors = {labels[0]: "#3572B0", labels[1]: "#D66B32"}
base = read_predictions(reference, labels[0])
new = read_predictions(current, labels[1])
data = pd.concat([base, new], ignore_index=True)

if ACTUAL in new:
    predictions_tab, quality_tab = st.tabs(["Распределение прогнозов", "Качество модели"])
    with predictions_tab:
        show_predictions(data, colors)
    with quality_tab:
        show_quality(data, colors)
else:
    show_predictions(data, colors)
