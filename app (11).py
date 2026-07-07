"""
Application Streamlit - Manpower
Tableau de bord de prédiction du risque de rupture de contrat intérimaire
Les données et le modèle sont générés au démarrage — aucun fichier externe requis.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score)
import time

st.set_page_config(
    page_title="Manpower - Risque de rupture de contrat",
    layout="wide", page_icon="📊"
)

# ── Génération des données ────────────────────────────────────────────────────
@st.cache_data
def generate_data(n=8000):
    np.random.seed(42)
    secteurs = ["Logistique","Industrie","BTP","Commerce/Distribution",
                "Tertiaire","Agroalimentaire","Transport"]
    metiers  = ["Préparateur de commandes","Manutentionnaire","Cariste",
                "Agent de production","Opérateur de saisie","Assistant administratif",
                "Chauffeur livreur","Technicien de maintenance","Soudeur",
                "Agent d'entretien","Hôte de caisse","Comptable junior"]
    types_contrat = ["Mission courte (<1 mois)","Mission moyenne (1-3 mois)","Mission longue (>3 mois)"]
    horaires_list = ["Journée","Équipe 2x8","Nuit","Week-end"]
    clients  = [f"CLI{i:04d}" for i in range(1, 121)]
    saisons  = {1:"Hiver",2:"Hiver",3:"Printemps",4:"Printemps",5:"Printemps",
                6:"Été",7:"Été",8:"Été",9:"Automne",10:"Automne",11:"Automne",12:"Hiver"}
    client_turnover = {c: np.random.beta(2, 5) for c in clients}
    client_secteur  = {c: np.random.choice(secteurs) for c in clients}
    client_taille   = {c: np.random.choice(["PME","ETI","Grand groupe"]) for c in clients}

    rows = []
    for i in range(n):
        client      = np.random.choice(clients)
        secteur     = client_secteur[client]
        type_contrat = np.random.choice(types_contrat, p=[0.45,0.35,0.20])
        duree_jours = {"Mission courte (<1 mois)": np.random.randint(5,30),
                       "Mission moyenne (1-3 mois)": np.random.randint(30,90),
                       "Mission longue (>3 mois)": np.random.randint(90,240)}[type_contrat]
        age              = int(np.clip(np.random.normal(32,9),18,62))
        anciennete_mois  = int(np.clip(np.random.exponential(14),0,120))
        nb_missions      = max(0, int(np.random.poisson(anciennete_mois/6+0.5)))
        nb_ruptures      = min(nb_missions, np.random.binomial(nb_missions,0.18)) if nb_missions>0 else 0
        hist_absences    = max(0, int(np.random.poisson(1.2)))
        salaire_horaire  = round(float(np.clip(np.random.normal(11.8,1.4),10.5,18.0)),2)
        distance_km      = max(1, int(np.random.exponential(15)))
        horaires         = np.random.choice(horaires_list, p=[0.5,0.25,0.15,0.10])
        mois             = np.random.randint(1,13)
        turnover         = client_turnover[client]

        score = (-2.2 + 2.4*turnover + 0.018*distance_km
                 - 0.20*(salaire_horaire-11.8)
                 + 0.55*(nb_ruptures/(nb_missions+1))
                 + 0.004*duree_jours
                 + 0.10*hist_absences
                 + (0.35 if horaires in ["Nuit","Week-end"] else 0)
                 + (0.30 if secteur in ["BTP","Logistique"] else 0)
                 - 0.01*anciennete_mois
                 + np.random.normal(0, 0.35))
        rupture = np.random.binomial(1, 1/(1+np.exp(-score)))

        rows.append({
            "contrat_id": f"C{i+1:05d}", "client": client,
            "secteur_client": secteur, "taille_client": client_taille[client],
            "taux_turnover_client": round(turnover,3),
            "metier": np.random.choice(metiers), "type_contrat": type_contrat,
            "duree_jours": duree_jours, "salaire_horaire": salaire_horaire,
            "distance_km": distance_km, "horaires": horaires,
            "age": age, "anciennete_mois": anciennete_mois,
            "nb_missions_passees": nb_missions, "nb_ruptures_passees": nb_ruptures,
            "historique_absences": hist_absences, "mois": mois,
            "saison": saisons[mois],
            "periode_forte_activite": int(mois in [6,7,11,12]),
            "rupture": rupture
        })
    return pd.DataFrame(rows)

# ── Entraînement du modèle ────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    df = generate_data()
    num_features = ["taux_turnover_client","duree_jours","salaire_horaire","distance_km",
                    "age","anciennete_mois","nb_missions_passees","nb_ruptures_passees",
                    "historique_absences","mois","periode_forte_activite"]
    cat_features = ["client","secteur_client","taille_client","metier",
                    "type_contrat","horaires","saison"]
    X = df[num_features + cat_features]
    y = df["rupture"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30,
                                                         random_state=42, stratify=y)
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc",  StandardScaler())]), num_features),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("enc", OneHotEncoder(handle_unknown="ignore"))]), cat_features)
    ])
    rf = Pipeline([("preprocessor", preprocessor),
                   ("classifier", RandomForestClassifier(
                       n_estimators=200, max_depth=10, min_samples_leaf=5,
                       class_weight="balanced", random_state=42, n_jobs=-1))])
    log = Pipeline([("preprocessor", preprocessor),
                    ("classifier", LogisticRegression(max_iter=1000,
                                                       class_weight="balanced"))])
    rf.fit(X_train, y_train)
    log.fit(X_train, y_train)

    y_pred  = rf.predict(X_test)
    y_proba = rf.predict_proba(X_test)[:,1]
    y_pred_log  = log.predict(X_test)
    y_proba_log = log.predict_proba(X_test)[:,1]

    metrics = {
        "rf_accuracy":  accuracy_score(y_test, y_pred),
        "rf_precision": precision_score(y_test, y_pred),
        "rf_recall":    recall_score(y_test, y_pred),
        "rf_f1":        f1_score(y_test, y_pred),
        "rf_auc":       roc_auc_score(y_test, y_proba),
        "log_accuracy": accuracy_score(y_test, y_pred_log),
        "log_auc":      roc_auc_score(y_test, y_proba_log),
        "n_train": len(X_train), "n_test": len(X_test),
    }
    return rf, df, num_features, cat_features, metrics

# ── Chargement ────────────────────────────────────────────────────────────────
with st.spinner("Initialisation du modèle (1ère fois ~30s)..."):
    model, df, num_features, cat_features, metrics = load_model()

features = num_features + cat_features

# ── Interface ─────────────────────────────────────────────────────────────────
st.title("📊 Tableau de bord — Risque de rupture de contrat intérimaire")
st.caption("Outil d'aide à la décision pour les équipes de recrutement Manpower")

tab1, tab2, tab3 = st.tabs(["🔎 Vue d'ensemble", "🧮 Scorer un contrat", "📈 Performance du modèle"])

# ── TAB 1 ─────────────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Contrats actifs — scores de risque")
    proba_all = model.predict_proba(df[features])[:,1]
    df_view = df.copy()
    df_view["risque_%"] = (proba_all * 100).round(1)

    def niveau(p):
        if p >= 60: return "🔴 Élevé"
        elif p >= 30: return "🟠 Modéré"
        else: return "🟢 Faible"

    df_view["niveau"] = df_view["risque_%"].apply(niveau)

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Contrats analysés",         len(df_view))
    c2.metric("🔴 Risque élevé (≥60%)",    int((df_view["risque_%"]>=60).sum()))
    c3.metric("🟠 Risque modéré (30-60%)", int(((df_view["risque_%"]>=30)&(df_view["risque_%"]<60)).sum()))
    c4.metric("🟢 Risque faible (<30%)",   int((df_view["risque_%"]<30).sum()))

    st.markdown("---")
    f1,f2 = st.columns(2)
    with f1:
        sec = st.multiselect("Secteur", sorted(df_view["secteur_client"].unique()))
    with f2:
        niv = st.multiselect("Niveau de risque", ["🔴 Élevé","🟠 Modéré","🟢 Faible"])

    df_f = df_view.copy()
    if sec: df_f = df_f[df_f["secteur_client"].isin(sec)]
    if niv: df_f = df_f[df_f["niveau"].isin(niv)]

    st.dataframe(
        df_f.sort_values("risque_%", ascending=False)[
            ["contrat_id","client","secteur_client","metier","type_contrat",
             "distance_km","salaire_horaire","risque_%","niveau"]
        ].head(200),
        use_container_width=True, height=400
    )

# ── TAB 2 ─────────────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Simuler un nouveau contrat")
    with st.form("form"):
        c1,c2,c3 = st.columns(3)
        with c1:
            client          = st.selectbox("Client", sorted(df["client"].unique()))
            secteur_client  = st.selectbox("Secteur", sorted(df["secteur_client"].unique()))
            taille_client   = st.selectbox("Taille client", ["PME","ETI","Grand groupe"])
            metier          = st.selectbox("Métier", sorted(df["metier"].unique()))
        with c2:
            type_contrat    = st.selectbox("Type de contrat", ["Mission courte (<1 mois)","Mission moyenne (1-3 mois)","Mission longue (>3 mois)"])
            duree_jours     = st.slider("Durée (jours)", 5, 240, 60)
            salaire_horaire = st.slider("Salaire horaire (€)", 10.5, 18.0, 11.8, step=0.1)
            distance_km     = st.slider("Distance domicile-travail (km)", 1, 80, 15)
            horaires        = st.selectbox("Horaires", ["Journée","Équipe 2x8","Nuit","Week-end"])
        with c3:
            age               = st.slider("Âge", 18, 62, 32)
            anciennete_mois   = st.slider("Ancienneté Manpower (mois)", 0, 120, 12)
            nb_missions       = st.slider("Nb missions passées", 0, 30, 3)
            nb_ruptures       = st.slider("Nb ruptures passées", 0, 10, 0)
            hist_absences     = st.slider("Historique absences", 0, 10, 1)
            mois              = st.selectbox("Mois", list(range(1,13)))

        submitted = st.form_submit_button("🎯 Calculer le score")

    if submitted:
        saisons = {1:"Hiver",2:"Hiver",3:"Printemps",4:"Printemps",5:"Printemps",
                   6:"Été",7:"Été",8:"Été",9:"Automne",10:"Automne",11:"Automne",12:"Hiver"}
        turnover = float(df[df["client"]==client]["taux_turnover_client"].mean())

        new_row = pd.DataFrame([{
            "taux_turnover_client": turnover,
            "duree_jours": duree_jours, "salaire_horaire": salaire_horaire,
            "distance_km": distance_km, "age": age, "anciennete_mois": anciennete_mois,
            "nb_missions_passees": nb_missions, "nb_ruptures_passees": nb_ruptures,
            "historique_absences": hist_absences, "mois": mois,
            "periode_forte_activite": int(mois in [6,7,11,12]),
            "client": client, "secteur_client": secteur_client,
            "taille_client": taille_client, "metier": metier,
            "type_contrat": type_contrat, "horaires": horaires,
            "saison": saisons[mois]
        }])

        proba = model.predict_proba(new_row[features])[0,1]
        pct   = proba * 100

        if pct >= 60:
            st.error(f"### 🔴 Risque élevé : {pct:.1f}%")
            st.markdown("**Actions recommandées :** contacter l'intérimaire, préparer un remplaçant.")
        elif pct >= 30:
            st.warning(f"### 🟠 Risque modéré : {pct:.1f}%")
            st.markdown("**Actions recommandées :** suivi renforcé, proposer un accompagnement.")
        else:
            st.success(f"### 🟢 Risque faible : {pct:.1f}%")
            st.markdown("Aucune action particulière — suivi normal.")

# ── TAB 3 ─────────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Performance du modèle")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Accuracy",  f"{metrics['rf_accuracy']:.1%}")
    c2.metric("Precision", f"{metrics['rf_precision']:.1%}")
    c3.metric("Recall",    f"{metrics['rf_recall']:.1%}")
    c4.metric("ROC AUC",   f"{metrics['rf_auc']:.3f}")

    st.markdown("##### Comparaison Random Forest vs Régression Logistique")
    st.dataframe(pd.DataFrame({
        "Modèle":    ["Random Forest","Régression Logistique"],
        "Accuracy":  [f"{metrics['rf_accuracy']:.1%}", f"{metrics['log_accuracy']:.1%}"],
        "ROC AUC":   [f"{metrics['rf_auc']:.3f}",      f"{metrics['log_auc']:.3f}"],
    }), use_container_width=True)

    st.markdown(f"**Split :** {int(metrics['n_train'])} contrats entraînement (70%) "
                f"| {int(metrics['n_test'])} contrats test (30%)")
    st.caption("Modèle : RandomForestClassifier — scikit-learn | "
               "Thèse professionnelle Mastère DIA")
