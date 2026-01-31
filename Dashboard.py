import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pickle
import os

# --- 1. CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="Analytics Sante Etudiante",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. CSS UI/UX DARK MODE INTEGRAL (CONTRASTE MAXIMUM) ---
st.markdown("""
<style>
    /* Fond de l'application */
    .stApp {
        background-color: #0e1117;
    }

    /* Forcer TOUS les textes en blanc */
    h1, h2, h3, h4, p, span, label, div {
        color: #ffffff !important;
        font-family: 'Inter', -apple-system, sans-serif;
    }

    /* Sidebar en noir avec bordure de separation */
    section[data-testid="stSidebar"] {
        background-color: #0e1117 !important;
        border-right: 1px solid #30363d !important;
    }
    
    /* Inputs, Selectbox et Sliders (Texte blanc) */
    .stSelectbox div, .stNumberInput input, .stSlider div {
        color: #ffffff !important;
    }

    /* Design des Cartes Metriques (KPI) */
    div[data-testid="stMetric"] {
        background-color: #161b22 !important;
        padding: 20px !important;
        border-radius: 10px !important;
        border: 1px solid #30363d !important;
    }

    /* Valeurs et Labels des Metriques */
    div[data-testid="stMetricValue"] > div {
        color: #58a6ff !important; /* Bleu clair brillant pour les chiffres */
    }
    div[data-testid="stMetricLabel"] > div > p {
        color: #8b949e !important; /* Gris clair pour les labels */
    }

    /* Tabs (Onglets) */
    button[data-baseweb="tab"] {
        color: #ffffff !important;
    }

    /* Tableaux (Dataframes) */
    .stDataFrame {
        border: 1px solid #30363d !important;
    }

    /* Boutons */
    .stButton>button {
        background-color: #21262d;
        color: white !important;
        border: 1px solid #30363d;
        width: 100%;
    }
    .stButton>button:hover {
        border-color: #8b949e;
        background-color: #30363d;
    }

    /* Alertes Resultats */
    .result-card {
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        border: 1px solid #30363d;
    }
    .risk-high { background-color: #3e1e1e; color: #ff7b72 !important; }
    .risk-low { background-color: #1b2e1f; color: #7ee787 !important; }

</style>
""", unsafe_allow_html=True)

# --- 3. CHARGEMENT DES DONNEES ---
@st.cache_data
def load_data():
    try:
        if not os.path.exists('student_lifestyle_100k.csv'):
            # Donnees de simulation si fichier absent
            data = pd.DataFrame({
                'Department': np.random.choice(['Arts', 'Business', 'Engineering', 'Medical', 'Science'], 1000),
                'CGPA': np.random.uniform(2.0, 4.0, 1000),
                'Stress_Level': np.random.randint(1, 11, 1000),
                'Depression': np.random.choice([0, 1], 1000, p=[0.8, 0.2]),
                'Sleep_Duration': np.random.uniform(4, 9, 1000),
                'Study_Hours': np.random.uniform(1, 10, 1000),
                'Social_Media_Usage': np.random.uniform(1, 6, 1000),
                'Physical_Activity': np.random.randint(0, 120, 1000),
                'Age': np.random.randint(18, 25, 1000),
                'Gender': np.random.choice([0, 1], 1000)
            })
            return data
        return pd.read_csv('student_lifestyle_100k.csv')
    except Exception as e:
        return None

def load_model():
    if os.path.exists('student_model.pkl'):
        try: return pickle.load(open('student_model.pkl', 'rb'))
        except: return None
    return None

# --- 4. LOGIQUE APPLICATIVE ---
def main():
    df = load_data()
    if df is None: return

    # --- SIDEBAR ---
    st.sidebar.title("Menu de Navigation")
    page = st.sidebar.radio("Selection", ["Tableau de Bord", "Analyse des Donnees", "Simulateur de Risque"])
    
    st.sidebar.markdown("---")
    dept_list = ["Tous les departements"] + sorted(list(df['Department'].unique()))
    selected_dept = st.sidebar.selectbox("Filtre Departement", dept_list)
    
    df_filtered = df.copy()
    if selected_dept != "Tous les departements":
        df_filtered = df[df['Department'] == selected_dept]

    # --- STYLE GRAPHIQUE GLOBAL (MATPLOTLIB DARK) ---
    plt.rcParams.update({
        "grid.color": "#30363d",
        "axes.facecolor": "#0e1117",
        "figure.facecolor": "#0e1117",
        "text.color": "white",
        "axes.labelcolor": "white",
        "xtick.color": "white",
        "ytick.color": "white",
        "axes.edgecolor": "#30363d"
    })

    # --- PAGE 1: DASHBOARD ---
    if page == "Tableau de Bord":
        st.title("Tableau de Bord de Performance")
        st.caption(f"Visualisation en mode sombre | {selected_dept}")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Effectif Total", f"{len(df_filtered):,}")
        k2.metric("Moyenne CGPA", f"{df_filtered['CGPA'].mean():.2f}")
        k3.metric("Stress Moyen", f"{df_filtered['Stress_Level'].mean():.1f}/10")
        risk_rate = (df_filtered['Depression'].sum() / len(df_filtered) * 100) if len(df_filtered) > 0 else 0
        k4.metric("Taux de Risque", f"{risk_rate:.1f}%")

        st.markdown("<br>", unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Distribution du Stress")
            fig1, ax1 = plt.subplots()
            sns.histplot(df_filtered['Stress_Level'], bins=10, color="#58a6ff", ax=ax1, edgecolor="#ffffff")
            st.pyplot(fig1)

        with c2:
            st.subheader("Sommeil vs CGPA")
            fig2, ax2 = plt.subplots()
            sample = df_filtered.sample(min(1000, len(df_filtered)))
            sns.scatterplot(x='Sleep_Duration', y='CGPA', hue='Depression', data=sample, 
                            palette={0: '#7ee787', 1: '#ff7b72'}, ax=ax2)
            st.pyplot(fig2)

    # --- PAGE 2: ANALYSE ---
    elif page == "Analyse des Donnees":
        st.title("Analyse Exploratoire")
        tab1, tab2 = st.tabs(["Base de Donnees", "Matrice de Correlation"])
        
        with tab1:
            st.dataframe(df_filtered.head(100), use_container_width=True)
            
        with tab2:
            st.subheader("Correlation des Indicateurs")
            fig_corr, ax_corr = plt.subplots(figsize=(10, 8))
            num_df = df_filtered.select_dtypes(include=[np.number])
            sns.heatmap(num_df.corr(), annot=True, cmap='RdBu', center=0, ax=ax_corr, annot_kws={"color": "white"})
            st.pyplot(fig_corr)

    # --- PAGE 3: PREDICTION ---
    elif page == "Simulateur de Risque":
        st.title("Simulateur de Risque (IA)")
        
        model = load_model()
        with st.form("risk_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                age = st.number_input("Age", 17, 50, 21)
                gender = st.selectbox("Genre", ["Homme", "Femme"])
                dept = st.selectbox("Departement", ['Arts', 'Business', 'Engineering', 'Medical', 'Science'])
            with c2:
                cgpa = st.number_input("CGPA", 0.0, 10.0, 3.5)
                sleep = st.number_input("Sommeil (h)", 0.0, 14.0, 7.0)
                study = st.number_input("Etude (h)", 0.0, 14.0, 4.0)
            with c3:
                social = st.number_input("Reseaux (h)", 0.0, 14.0, 2.0)
                physical = st.number_input("Sport (min)", 0, 300, 30)
                stress = st.slider("Niveau Stress", 0, 10, 5)
            
            submit = st.form_submit_button("Lancer l'Analyse")
        
        if submit:
            if model:
                gender_val = 1 if gender == "Homme" else 0
                dept_map = {'Arts': 0, 'Business': 1, 'Engineering': 2, 'Medical': 3, 'Science': 4}
                features = np.array([[age, gender_val, dept_map.get(dept, 0), cgpa, sleep, study, social, physical, stress]])
                pred = model.predict(features)[0]
                proba = model.predict_proba(features)[0]

                if pred == 1:
                    st.markdown(f'<div class="result-card risk-high"><h4>ALERTE RISQUE ELEVE</h4>Probabilite : {proba[1]*100:.1f}%</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="result-card risk-low"><h4>SITUATION STABLE</h4>Confiance : {proba[0]*100:.1f}%</div>', unsafe_allow_html=True)
            else:
                st.error("Modele non detecte.")

if __name__ == '__main__':
    main()