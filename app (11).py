"""
Application Streamlit - Manpower
Tableau de bord de prédiction du risque de rupture de contrat intérimaire
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title="Manpower - Risque de rupture de contrat", layout="wide", page_icon="📊")

# Chemin absolu vers le dossier où se trouve app.py
# Fonctionne en local ET sur Streamlit Cloud
BASE_DIR = Path(__file__).parent

@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "model_rf.joblib")

@st.cache_data
def load_data():
    df = pd.read_csv(BASE_DIR / "contrats_manpower.csv")
    return df

model = load_model()
df = load_data()

num_features = ["taux_turnover_client", "duree_jours", "salaire_horaire", "distance_km",
                 "age", "anciennete_mois", "nb_missions_passees", "nb_ruptures_passees",
                 "historique_absences", "mois", "periode_forte_activite"]
cat_features = ["client", "secteur_client", "taille_client", "metier",
                 "type_contrat", "horaires", "saison"]
features = num_features + cat_features

st.title("📊 Tableau de bord — Risque de rupture de contrat intérimaire")
st.caption("Outil d'aide à la décision pour les équipes de recrutement Manpower — passer d'une logique réactive à une logique prédictive.")

tab1, tab2, tab3 = st.tabs(["🔎 Vue d'ensemble des contrats", "🧮 Scorer un nouveau contrat", "📈 Performance du modèle"])

# ============== TAB 1 : Vue d'ensemble ==============
with tab1:
    st.subheader("Contrats actifs - scores de risque")

    X_all = df[features]
    proba = model.predict_proba(X_all)[:, 1]
    df_view = df.copy()
    df_view["risque_rupture_%"] = (proba * 100).round(1)

    def niveau(p):
        if p >= 60:
            return "🔴 Élevé"
        elif p >= 30:
            return "🟠 Modéré"
        else:
            return "🟢 Faible"

    df_view["niveau"] = df_view["risque_rupture_%"].apply(niveau)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Contrats analysés", len(df_view))
    col2.metric("Risque élevé (≥60%)", int((df_view["risque_rupture_%"] >= 60).sum()))
    col3.metric("Risque modéré (30-60%)", int(((df_view["risque_rupture_%"] >= 30) & (df_view["risque_rupture_%"] < 60)).sum()))
    col4.metric("Risque faible (<30%)", int((df_view["risque_rupture_%"] < 30).sum()))

    st.markdown("---")
    colf1, colf2, colf3 = st.columns(3)
    with colf1:
        secteur_filtre = st.multiselect("Filtrer par secteur", options=sorted(df_view["secteur_client"].unique()))
    with colf2:
        niveau_filtre = st.multiselect("Filtrer par niveau de risque", options=["🔴 Élevé", "🟠 Modéré", "🟢 Faible"])
    with colf3:
        client_filtre = st.multiselect("Filtrer par client", options=sorted(df_view["client"].unique()))

    df_filtered = df_view.copy()
    if secteur_filtre:
        df_filtered = df_filtered[df_filtered["secteur_client"].isin(secteur_filtre)]
    if niveau_filtre:
        df_filtered = df_filtered[df_filtered["niveau"].isin(niveau_filtre)]
    if client_filtre:
        df_filtered = df_filtered[df_filtered["client"].isin(client_filtre)]

    df_sorted = df_filtered.sort_values("risque_rupture_%", ascending=False)
    st.dataframe(
        df_sorted[["contrat_id", "client", "secteur_client", "metier", "type_contrat",
                   "distance_km", "salaire_horaire", "risque_rupture_%", "niveau"]].head(200),
        use_container_width=True, height=420
    )

    st.markdown("##### Répartition des niveaux de risque")
    chart_data = df_view["niveau"].value_counts().reindex(["🔴 Élevé", "🟠 Modéré", "🟢 Faible"]).fillna(0)
    st.bar_chart(chart_data)

# ============== TAB 2 : Scorer un nouveau contrat ==============
with tab2:
    st.subheader("Simuler un nouveau contrat et obtenir son score de risque")

    with st.form("scoring_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            client = st.selectbox("Client", sorted(df["client"].unique()))
            secteur_client = st.selectbox("Secteur du client", sorted(df["secteur_client"].unique()))
            taille_client = st.selectbox("Taille du client", ["PME", "ETI", "Grand groupe"])
            metier = st.selectbox("Métier", sorted(df["metier"].unique()))
        with c2:
            type_contrat = st.selectbox("Type de contrat", ["Mission courte (<1 mois)", "Mission moyenne (1-3 mois)", "Mission longue (>3 mois)"])
            duree_jours = st.slider("Durée prévue (jours)", 5, 240, 60)
            salaire_horaire = st.slider("Salaire horaire (€)", 10.5, 18.0, 11.8, step=0.1)
            distance_km = st.slider("Distance domicile-travail (km)", 1, 80, 15)
            horaires = st.selectbox("Horaires", ["Journée", "Équipe 2x8", "Nuit", "Week-end"])
        with c3:
            age = st.slider("Âge de l'intérimaire", 18, 62, 32)
            anciennete_mois = st.slider("Ancienneté Manpower (mois)", 0, 120, 12)
            nb_missions_passees = st.slider("Nb missions passées", 0, 30, 3)
            nb_ruptures_passees = st.slider("Nb ruptures passées", 0, 10, 0)
            historique_absences = st.slider("Historique d'absences", 0, 10, 1)
            mois = st.selectbox("Mois de la mission", list(range(1, 13)))

        saisons = {1: "Hiver", 2: "Hiver", 3: "Printemps", 4: "Printemps", 5: "Printemps",
                   6: "Été", 7: "Été", 8: "Été", 9: "Automne", 10: "Automne",
                   11: "Automne", 12: "Hiver"}
        saison = saisons[mois]
        periode_forte_activite = 1 if mois in [6, 7, 11, 12] else 0
        taux_turnover_client = df[df["client"] == client]["taux_turnover_client"].mean()

        submitted = st.form_submit_button("🎯 Calculer le score de risque")

    if submitted:
        new_contract = pd.DataFrame([{
            "taux_turnover_client": taux_turnover_client,
            "duree_jours": duree_jours,
            "salaire_horaire": salaire_horaire,
            "distance_km": distance_km,
            "age": age,
            "anciennete_mois": anciennete_mois,
            "nb_missions_passees": nb_missions_passees,
            "nb_ruptures_passees": nb_ruptures_passees,
            "historique_absences": historique_absences,
            "mois": mois,
            "periode_forte_activite": periode_forte_activite,
            "client": client,
            "secteur_client": secteur_client,
            "taille_client": taille_client,
            "metier": metier,
            "type_contrat": type_contrat,
            "horaires": horaires,
            "saison": saison
        }])

        proba = model.predict_proba(new_contract[features])[0, 1]
        pct = proba * 100

        if pct >= 60:
            st.error(f"### 🔴 Risque de rupture élevé : {pct:.1f}%")
            st.markdown("**Actions recommandées :** contacter l'intérimaire pour vérifier que tout se passe bien, "
                         "échanger avec le client sur les conditions de travail, préparer un remplaçant en anticipation.")
        elif pct >= 30:
            st.warning(f"### 🟠 Risque de rupture modéré : {pct:.1f}%")
            st.markdown("**Actions recommandées :** suivi régulier, proposer un accompagnement (transport, conditions de travail).")
        else:
            st.success(f"### 🟢 Risque de rupture faible : {pct:.1f}%")
            st.markdown("Aucune action particulière requise — contrat à surveiller normalement.")

        # SHAP explanation
        st.markdown("##### Pourquoi ce score ? (explication SHAP)")
        try:
            preprocessor = model.named_steps["preprocessor"]
            classifier = model.named_steps["classifier"]
            X_transformed = preprocessor.transform(new_contract[features])
            X_transformed = np.asarray(X_transformed.todense()) if hasattr(X_transformed, "todense") else np.asarray(X_transformed)
            feature_names = preprocessor.get_feature_names_out()

            explainer = shap.TreeExplainer(classifier)
            shap_values = explainer.shap_values(X_transformed)
            if isinstance(shap_values, list):
                sv = shap_values[1][0]
            elif shap_values.ndim == 3:
                sv = shap_values[0, :, 1]
            else:
                sv = shap_values[0]

            shap_df = pd.DataFrame({"feature": feature_names, "impact": sv})
            shap_df = shap_df.reindex(shap_df["impact"].abs().sort_values(ascending=False).index).head(8)
            shap_df["feature"] = shap_df["feature"].str.replace("num__", "").str.replace("cat__", "")

            fig, ax = plt.subplots(figsize=(7, 4))
            colors = ["#d62728" if v > 0 else "#2ca02c" for v in shap_df["impact"]]
            ax.barh(shap_df["feature"][::-1], shap_df["impact"][::-1], color=colors[::-1])
            ax.set_xlabel("Impact sur le score de risque (rouge = augmente, vert = diminue)")
            ax.set_title("Principaux facteurs explicatifs")
            st.pyplot(fig)
        except Exception as e:
            st.info("Explication SHAP indisponible pour cette configuration.")

# ============== TAB 3 : Performance du modèle ==============
with tab3:
    st.subheader("Performance et transparence du modèle")
    try:
        metrics = pd.read_csv(BASE_DIR / "metrics_summary.csv", index_col=0).iloc[:, 0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{metrics['rf_accuracy']:.1%}")
        c2.metric("Precision", f"{metrics['rf_precision']:.1%}")
        c3.metric("Recall", f"{metrics['rf_recall']:.1%}")
        c4.metric("ROC AUC", f"{metrics['rf_auc']:.3f}")

        st.markdown("##### Comparaison avec la régression logistique (baseline)")
        comp = pd.DataFrame({
            "Modèle": ["Random Forest", "Régression Logistique"],
            "Accuracy": [metrics["rf_accuracy"], metrics["log_accuracy"]],
            "ROC AUC": [metrics["rf_auc"], metrics["log_auc"]]
        })
        st.dataframe(comp, use_container_width=True)

        st.markdown("##### Temps d'exécution des requêtes (optimisé vs non optimisé)")
        st.write(f"Table non optimisée : **{metrics['query_non_optimisee_ms']:.1f} ms** (200 requêtes) "
                 f"vs table indexée : **{metrics['query_optimisee_ms']:.1f} ms** — gain de "
                 f"**{(1 - metrics['query_optimisee_ms']/metrics['query_non_optimisee_ms'])*100:.1f}%**")

        st.markdown("##### Répartition entraînement / test")
        st.write(f"Jeu d'entraînement : {int(metrics['n_train'])} contrats (70%) — "
                 f"Jeu de test : {int(metrics['n_test'])} contrats (30%)")
    except FileNotFoundError:
        st.warning("Métriques non disponibles — lancez train_model.py d'abord.")

    st.markdown("---")
    st.caption("Modèle : RandomForestClassifier (scikit-learn). Données : historique simulé de contrats Manpower. "
                "Cette application est un livrable du projet de thèse professionnelle - Mastère DIA.")
