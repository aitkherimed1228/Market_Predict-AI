import sys
from pathlib import Path
import streamlit as st
import asyncio
import logging.config

# ===== UI CONFIG =====
st.set_page_config(
    page_title="Projet Trading Assistant",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===== CONFIGURATION DE BASE =====
# On remonte de src/ui/ vers la racine du projet
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# Chargement de la config
try:
    from config.config import LOG_CONFIG
    logging.config.dictConfig(LOG_CONFIG)
except ImportError:
    pass # Fallback si config non trouvée

# ===== IMPORTS =====
try:
    from src.agents.prediction_agent import PredictionAgent
    from src.agents.reasoning_agent import ReasoningAgent
    from src.agents.n8n_agent import N8nAgent
except ImportError:
    from agents.prediction_agent import PredictionAgent
    from agents.reasoning_agent import ReasoningAgent
    from agents.n8n_agent import N8nAgent

# ===== INITIALISATION =====
@st.cache_resource
def load_agents():
    return PredictionAgent(), ReasoningAgent(), N8nAgent()

prediction_agent, reasoning_agent, n8n_agent = load_agents()

# ===== SIDEBAR =====
with st.sidebar:
    st.title("🎛️ Configuration")
    
    st.subheader("Paramètres de l'Actif")
    asset = st.selectbox(
        "Actif Financier",
        ["AAPL", "GOOGL", "TSLA", "AMZN", "BTC-USD"],
        index=0
    )
    
    horizon = st.slider(
        "Horizon de Prédiction (jours)",
        min_value=1, max_value=30, value=7
    )
    
    st.divider()
    
    st.subheader("Action")
    
    # Mode Switcher
    analysis_mode = st.radio(
        "Moteur de Raisonnement",
        ["Local (Mock/Claude)", "n8n Orchestrator 🤖"],
        index=1
    )
    
    if st.button("🚀 Lancer l'Analyse", type="primary", use_container_width=True):
        st.session_state['run_analysis'] = True
        st.session_state['mode'] = analysis_mode
    
    st.divider()
    st.info("Ce projet utilise des modèles IA avancés (LSTM + Claude) pour l'aide à la décision.")

# ===== MAIN CONTENT =====
st.title("📈 Dashboard d'Analyse Financière")

# Onglets
tab1, tab2, tab3 = st.tabs(["📊 Dashboard & Prédictions", "🧠 Analyse IA & Stratégie", "💾 Données Brutes"])

# --- LOGIQUE PRINCIPALE ---
if st.session_state.get('run_analysis', False):
    
    with st.spinner("🔄 Acquisition des données et Calculs IA en cours..."):
        try:
            # 1. Prédiction
            prediction = prediction_agent.predict(asset, horizon=horizon)
            st.session_state['last_prediction'] = prediction
            
            # 2. Analyse
            mode = st.session_state.get('mode', "Local (Mock/Claude)")
            
            if "n8n" in mode:
                # Mode n8n
                with st.status("🤖 Communication avec n8n...", expanded=True) as status:
                    status.write("Envoi des données LSTM au workflow...")
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    reasoning = loop.run_until_complete(
                        n8n_agent.analyze_prediction(prediction)
                    )
                    loop.close()
                    status.update(label="Réponse n8n reçue !", state="complete")
            else:
                # Mode Local
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                reasoning = loop.run_until_complete(
                    reasoning_agent.analyze_prediction(prediction)
                )
                loop.close()
                
            st.session_state['last_reasoning'] = reasoning

            
            # Reset du trigger
            st.session_state['run_analysis'] = False
            
        except Exception as e:
            st.error(f"Une erreur est survenue : {e}")
            st.exception(e)

# --- AFFICHAGE RESULTATS ---
if 'last_prediction' in st.session_state:
    pred = st.session_state['last_prediction']
    
    # === TAB 1: DASHBOARD ===
    with tab1:
        # Métriques Clés
        start_price = pred['last_known_price']
        end_price = pred['predictions'][-1]['predicted_price']
        change_pct = (end_price - start_price) / start_price
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Actif", pred['ticker'])
        col1.metric("Prix Actuel", f"${start_price:.2f}")
        col2.metric("Prix Prédit (J+{horizon})", f"${end_price:.2f}", f"{change_pct:.2%}")
        col3.metric("Tendance", "Hausse 📈" if change_pct > 0 else "Baisse 📉")
        
        # Graphique
        st.subheader("Trajectoire de Prix : Historique & Prédiction 📈")
        
        try:
            # Récupération des données
            history = pred.get('history', {})
            hist_dates = history.get('dates', [])
            hist_prices = history.get('prices', [])
            
            predictions = pred['predictions']
            pred_dates = [p['date'] for p in predictions]
            pred_prices = [p['predicted_price'] for p in predictions]
            
            # Création d'un DataFrame structuré pour st.line_chart
            # On veut deux lignes distinctes qui se rejoignent
            all_data = []
            
            # Série Historique
            for d, p in zip(hist_dates, hist_prices):
                all_data.append({"Date": d, "Prix": p, "Type": "Historique"})
            
            # Point de jonction (Dernier historique = Premier point de prédiction visuel)
            if hist_dates and hist_prices:
                 all_data.append({"Date": hist_dates[-1], "Prix": hist_prices[-1], "Type": "Prédiction"})
            
            # Série Prédiction
            for d, p in zip(pred_dates, pred_prices):
                all_data.append({"Date": d, "Prix": p, "Type": "Prédiction"})
            
            import pandas as pd
            chart_df = pd.DataFrame(all_data)
            
            # Configuration couleurs: Historique (Gris/Bleu), Prédiction (Cyan/Vert)
            # st.line_chart utilise les colonnes pour les couleurs si format large
            # Pivot pour avoir des colonnes séparées : Date | Historique | Prédiction
            
            pivot_df = pd.DataFrame()
            pivot_df["Date"] = hist_dates + pred_dates
            # Initialiser avec NaN
            pivot_df["Historique"] = float('nan')
            pivot_df["Prédiction"] = float('nan')
            
            # Remplir Historique
            pivot_df.loc[pivot_df["Date"].isin(hist_dates), "Historique"] = hist_prices
            
            # Remplir Prédiction (incluant la jonction)
            # On ajoute le dernier point historique à la prédiction pour la continuité visuelle
            last_hist_date = hist_dates[-1] if hist_dates else None
            last_hist_price = hist_prices[-1] if hist_prices else None
            
            pred_dates_with_join = [last_hist_date] + pred_dates if last_hist_date else pred_dates
            pred_prices_with_join = [last_hist_price] + pred_prices if last_hist_price else pred_prices
            
            # Pour faire simple avec st.line_chart, on concatène juste tout en une ligne pour la tendance globale
            # OU on affiche les deux couleurs. Essayons l'approche multi-colonnes simple.
            
            final_df = pd.DataFrame({
                "Date": hist_dates + pred_dates,
                "Prix": hist_prices + pred_prices
            })
            # Visualisation globale (Zoom Out)
            st.line_chart(final_df, x="Date", y="Prix", color="#29b5e8")
            
        except Exception as e:
            st.warning(f"Affichage simplifié suite à erreur: {e}")
            # Fallback simple
            chart_data = [{"Date": p['date'], "Prix": p['predicted_price']} for p in pred['predictions']]
            st.line_chart(chart_data, x="Date", y="Prix", color="#29b5e8")

    # === TAB 2: ANALYSE IA ===
    with tab2:
        if 'last_reasoning' in st.session_state:
            res = st.session_state['last_reasoning']
            analysis = res.get('analysis', {})
            
            # Signal Banner
            if 'signal_de_trading' in analysis:
                signal = analysis['signal_de_trading'].upper().strip()
                color = "gray"
                if "ACHETER" in signal: color = "#28a745" # Green
                elif "VENDRE" in signal: color = "#dc3545" # Red
                
                st.markdown(
                    f"""
                    <div style="background-color: {color}; padding: 30px; border-radius: 15px; text-align: center; margin-bottom: 20px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                        <h1 style="color: white; margin: 0; font-size: 3em;">{signal}</h1>
                        <p style="color: white; font-style: italic; margin-top: 10px;">Recommandation IA basée sur l'analyse technique et prédictive</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            # Sections Détaillées
            c1, c2 = st.columns([2, 1])
            
            with c1:
                st.subheader("📝 Analyse Stratégique Détaillée")
                special_keys = ['technical_signals', 'confidence_level', 'signal_de_trading']
                for k, v in analysis.items():
                    if k not in special_keys and isinstance(v, str):
                        with st.expander(k.replace('_', ' ').title(), expanded=True):
                            st.info(v)
                            
            with c2:
                st.subheader("⚙️ Indicateurs")
                if 'confidence_level' in analysis:
                    st.metric("Score de Confiance", analysis['confidence_level'])
                
                if 'technical_signals' in analysis:
                    st.caption("Signaux Techniques Détectés")
                    for k, v in analysis['technical_signals'].items():
                        st.text_input(k.upper(), v, disabled=True)

    # === TAB 3: DONNEES ===
    with tab3:
        st.subheader("Données des Prédictions")
        st.dataframe(pred['predictions'])
        st.json(pred)

else:
    with tab1:
        st.info("👈 Veuillez lancer une analyse depuis la barre latérale pour commencer.")

# ===== FOOTER =====
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
        <small>Projet Trading Assistant Professional Edition | © 2026</small>
        <br>
        <small>⚠️ Avertissement : Ce logiciel est un outil d'aide à la décision. Les investissements financiers comportent des risques.</small>
    </div>
    """, 
    unsafe_allow_html=True
)
