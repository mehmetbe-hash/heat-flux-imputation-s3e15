from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Heat Flux Imputation (x_e_out)",
    page_icon="🔥",
    layout="wide",
)

MODEL_CANDIDATES = ["heat_flux_gb_model.pkl", "best_model.pkl"]

NUMERIC_COLS = [
    "pressure [MPa]",
    "mass_flux [kg/m2-s]",
    "D_e [mm]",
    "D_h [mm]",
    "length [mm]",
    "chf_exp [MW/m2]",
]
CAT_COLS = ["author", "geometry"]

DEFAULT_NUM_MEDIANS = {
    "pressure [MPa]": 13.79,
    "mass_flux [kg/m2-s]": 2680.0,
    "D_e [mm]": 8.0,
    "D_h [mm]": 8.0,
    "length [mm]": 457.0,
    "chf_exp [MW/m2]": 3.6,
}
DEFAULT_CAT_MODES = {
    "author": "Thompson",
    "geometry": "tube",
}

AUTHORS = [
    "Thompson",
    "Janssen",
    "Weatherhead",
    "Beus",
    "Peskov",
    "Williams",
    "Richenderfer",
    "Mortimore",
    "Kossolapov",
    "Inasaka",
]
GEOMETRIES = ["tube", "annulus", "plate"]


@st.cache_resource
def load_model():
    for candidate in MODEL_CANDIDATES:
        path = Path(candidate)
        if path.exists():
            return joblib.load(path), str(path)
    raise FileNotFoundError(
        "Model dosyası bulunamadı. Önce 'heat_flux_gb_model.pkl' dosyasını oluşturun."
    )


def preprocess_features(df_in: pd.DataFrame, model) -> pd.DataFrame:
    df_proc = df_in.copy()

    for col in NUMERIC_COLS:
        if col not in df_proc.columns:
            df_proc[col] = np.nan
        df_proc[col] = pd.to_numeric(df_proc[col], errors="coerce").fillna(
            DEFAULT_NUM_MEDIANS[col]
        )

    for col in CAT_COLS:
        if col not in df_proc.columns:
            df_proc[col] = DEFAULT_CAT_MODES[col]
        df_proc[col] = df_proc[col].astype(str).replace({"nan": DEFAULT_CAT_MODES[col]})
        df_proc[col] = df_proc[col].fillna(DEFAULT_CAT_MODES[col])

    drop_cols = [c for c in ["id", "x_e_out [-]"] if c in df_proc.columns]
    x_enc = pd.get_dummies(df_proc.drop(columns=drop_cols), drop_first=True)

    expected_cols = getattr(model, "feature_names_in_", None)
    if expected_cols is not None:
        x_enc = x_enc.reindex(columns=expected_cols, fill_value=0)
    return x_enc


st.title("🔥 Heat Flux Dataset — `x_e_out [-]` Imputation")
st.caption(
    "Kaggle Playground Series (S3E15) baseline imputation app powered by GradientBoostingRegressor "
    "(Validation R² = 0.425, RMSE = 0.0764)."
)

try:
    model, model_path = load_model()
    st.sidebar.success(f"Model yüklendi: `{model_path}`")
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

tab1, tab2 = st.tabs(["Tek Satır Tahmini", "Toplu CSV Doldurma"])

with tab1:
    col1, col2, col3 = st.columns(3)
    with col1:
        author = st.selectbox("author", AUTHORS, index=0)
        geometry = st.selectbox("geometry", GEOMETRIES, index=0)
        pressure = st.number_input("pressure [MPa]", value=13.79, step=0.1)
    with col2:
        mass_flux = st.number_input("mass_flux [kg/m2-s]", value=2680.0, step=50.0)
        d_e = st.number_input("D_e [mm]", value=8.0, step=0.5)
        d_h = st.number_input("D_h [mm]", value=8.0, step=0.5)
    with col3:
        length = st.number_input("length [mm]", value=457.0, step=10.0)
        chf_exp = st.number_input("chf_exp [MW/m2]", value=3.6, step=0.1)

    if st.button("Tahmin Et", type="primary"):
        row_df = pd.DataFrame(
            [
                {
                    "author": author,
                    "geometry": geometry,
                    "pressure [MPa]": pressure,
                    "mass_flux [kg/m2-s]": mass_flux,
                    "D_e [mm]": d_e,
                    "D_h [mm]": d_h,
                    "length [mm]": length,
                    "chf_exp [MW/m2]": chf_exp,
                }
            ]
        )
        x_ready = preprocess_features(row_df, model)
        pred = float(model.predict(x_ready)[0])
        st.metric("Tahmin Edilen `x_e_out [-]`", f"{pred:.6f}")

with tab2:
    uploaded = st.file_uploader("Veri CSV dosyasını yükleyin (`data.csv` veya eksik satırlar)", type=["csv"])
    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        st.write("Yüklenen veri boyutu:", raw_df.shape)
        st.dataframe(raw_df.head(), use_container_width=True)

        if st.button("Eksik `x_e_out [-]` Satırlarını Doldur"):
            if "x_e_out [-]" in raw_df.columns:
                target_mask = raw_df["x_e_out [-]"].isna()
                target_df = raw_df.loc[target_mask].copy()
            else:
                target_df = raw_df.copy()

            if target_df.empty:
                st.info("Doldurulacak eksik `x_e_out [-]` satırı bulunamadı.")
            else:
                x_ready = preprocess_features(target_df, model)
                preds = model.predict(x_ready)
                ids = target_df["id"].values if "id" in target_df.columns else np.arange(len(target_df))
                sub_df = pd.DataFrame({"id": ids, "x_e_out [-]": preds})
                st.success(f"{len(sub_df)} satır için tahmin üretildi.")
                st.dataframe(sub_df.head(10), use_container_width=True)
                st.download_button(
                    "submission.csv İndir",
                    data=sub_df.to_csv(index=False).encode("utf-8"),
                    file_name="submission.csv",
                    mime="text/csv",
                )