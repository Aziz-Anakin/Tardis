import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="TARDIS - Retards SNCF", layout="wide")
st.title("TARDIS — Analyse des Retards SNCF")

# chargement des données et du modèle
df = pd.read_csv("cleaned_dataset.csv")
target_fallback = "Retard moyen de tous les trains à l'arrivée"

model_data = joblib.load("model.joblib")
model = model_data["model"]
expected_columns = model_data["columns"]
target = model_data.get("target", target_fallback)

df[target] = pd.to_numeric(df[target], errors="coerce")
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# --- Sidebar : filtres ---
st.sidebar.header("Filtres")

services = sorted(df["Service"].dropna().unique())
dep_stations = sorted(df["Gare de départ"].dropna().unique())
arr_stations = sorted(df["Gare d'arrivée"].dropna().unique())
years = sorted(df["year"].dropna().unique().astype(int))

selected_services = st.sidebar.multiselect("Service", services, default=services)
selected_dep = st.sidebar.multiselect("Gare de départ", dep_stations, default=dep_stations)
selected_arr = st.sidebar.multiselect("Gare d'arrivée", arr_stations, default=arr_stations)
selected_years = st.sidebar.multiselect("Année", years, default=years)

# filtrage
filtered_df = df[
    df["Service"].isin(selected_services)
    & df["Gare de départ"].isin(selected_dep)
    & df["Gare d'arrivée"].isin(selected_arr)
    & df["year"].isin(selected_years)
].copy()
filtered_df = filtered_df.dropna(subset=[target])

if filtered_df.empty:
    st.warning("Aucune donnée avec ces filtres. Élargis ta sélection.")
    st.stop()

# --- KPIs ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Trajets filtrés", f"{len(filtered_df):,}")
c2.metric("Retard moyen", f"{filtered_df[target].mean():.1f} min")
c3.metric("Retard médian", f"{filtered_df[target].median():.1f} min")
taux_annul = (
    filtered_df["Nombre de trains annulés"].sum()
    / filtered_df["Nombre de circulations prévues"].sum()
    * 100
)
c4.metric("Taux d'annulation", f"{taux_annul:.1f} %")

st.divider()

# --- Ligne 1 : Distribution + Top 10 routes ---
st.subheader("Distribution des retards et top routes")
col_a, col_b = st.columns(2)

with col_a:
    q01, q99 = filtered_df[target].quantile([0.01, 0.99])
    plot_df = filtered_df[(filtered_df[target] >= q01) & (filtered_df[target] <= q99)]
    fig, ax = plt.subplots()
    ax.hist(plot_df[target], bins=25, edgecolor="black", color="steelblue")
    ax.set_title("Distribution des retards (P1–P99)")
    ax.set_xlabel("Retard moyen à l'arrivée (minutes)")
    ax.set_ylabel("Nombre de trajets")
    plt.tight_layout()
    st.pyplot(fig)
    st.caption(f"Données entre P1={q01:.1f} et P99={q99:.1f} min")

with col_b:
    route_stats = (
        filtered_df
        .assign(route=filtered_df["Gare de départ"] + " → " + filtered_df["Gare d'arrivée"])
        .groupby("route")[target]
        .agg(["mean", "count"])
        .query("count >= 5")
        .sort_values("mean", ascending=False)
        .head(10)
    )
    if route_stats.empty:
        st.info("Pas assez de trajets (>= 5) pour afficher le top routes.")
    else:
        fig2, ax2 = plt.subplots(figsize=(7, 5))
        ax2.barh(route_stats.index[::-1], route_stats["mean"][::-1], color="steelblue")
        ax2.set_title("Top 10 routes les plus en retard")
        ax2.set_xlabel("Retard moyen (minutes)")
        plt.tight_layout()
        st.pyplot(fig2)

st.divider()

# --- Ligne 2 : Évolution mensuelle + Causes ---
st.subheader("Évolution et causes de retard")
col_c, col_d = st.columns(2)

with col_c:
    retard_mois = filtered_df.groupby("month")[target].mean()
    fig3, ax3 = plt.subplots()
    ax3.plot(retard_mois.index, retard_mois.values, marker="o", color="steelblue")
    ax3.set_title("Retard moyen par mois")
    ax3.set_xlabel("Mois")
    ax3.set_ylabel("Retard moyen (minutes)")
    ax3.set_xticks(range(1, 13))
    ax3.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    st.pyplot(fig3)

with col_d:
    causes_cols = {
        "Externes": "Prct retard pour causes externes",
        "Infrastructure": "Prct retard pour cause infrastructure",
        "Gestion trafic": "Prct retard pour cause gestion trafic",
        "Matériel roulant": "Prct retard pour cause matériel roulant",
        "Gestion en gare": "Prct retard pour cause gestion en gare et réutilisation de matériel",
        "Voyageurs": "Prct retard pour cause prise en compte voyageurs (affluence, gestions PSH, correspondances)",
    }
    means = {
        k: filtered_df[v].mean()
        for k, v in causes_cols.items()
        if v in filtered_df.columns
    }
    means = {k: v for k, v in means.items() if v > 0}
    if means:
        fig4, ax4 = plt.subplots()
        ax4.pie(means.values(), labels=means.keys(), autopct="%1.0f%%", startangle=90)
        ax4.set_title("Répartition des causes de retard")
        plt.tight_layout()
        st.pyplot(fig4)

st.divider()

# --- Prédiction ---
st.subheader("Prédiction de retard")
p1, p2, p3 = st.columns(3)

with p1:
    service_pred = st.selectbox("Service", sorted(df["Service"].unique()))
with p2:
    gare_depart = st.selectbox("Gare de départ", sorted(df["Gare de départ"].unique()))
with p3:
    gare_arrivee = st.selectbox("Gare d'arrivée", sorted(df["Gare d'arrivée"].unique()))

circulations = float(df["Nombre de circulations prévues"].mean())
annules = float(df["Nombre de trains annulés"].mean())
retard_depart = float(df["Nombre de trains en retard au départ"].mean())

if st.button("Prédire le retard", type="primary"):
    input_encoded = pd.DataFrame(0, index=[0], columns=expected_columns)
    input_encoded["Nombre de circulations prévues"] = circulations
    input_encoded["Nombre de trains annulés"] = annules
    input_encoded["Nombre de trains en retard au départ"] = retard_depart

    for col_name, val in [
        (f"Service_{service_pred}", 1),
        (f"Gare de départ_{gare_depart}", 1),
        (f"Gare d'arrivée_{gare_arrivee}", 1),
    ]:
        if col_name in input_encoded.columns:
            input_encoded.loc[0, col_name] = val

    prediction = model.predict(input_encoded)[0]
    st.metric("Retard prédit", f"{prediction:.1f} minutes")
