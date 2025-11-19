# app.py (UPDATED - ML fixes & enhancements)
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import warnings
import io
import base64
import os
from joblib import dump, load
from sklearn.exceptions import NotFittedError

warnings.filterwarnings('ignore')
sns.set_style("darkgrid")

# Page config
st.set_page_config(
    page_title="CyberGuard ML",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS (kept intact)
st.markdown("""
<style>
    .main {padding: 2rem;}
    .stButton>button {width: 100%; font-weight: bold;}
    .metric-card {background: linear-gradient(90deg, #1e3a8a, #1e40af); padding: 1rem; border-radius: 10px; color: white;}
    .sidebar .sidebar-content {background: #0f172a;}
    .css-1d391kg {padding-top: 1rem;}
    .success-card {background: #dcfce7; padding: 1rem; border-radius: 8px; border-left: 5px solid #22c55e;}
    .warning-card {background: #fef3c7; padding: 1rem; border-radius: 8px; border-left: 5px solid #f59e0b;}
    .header {font-size: 2.5rem; font-weight: bold; background: linear-gradient(90deg, #3b82f6, #8b5cf6); -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
</style>
""", unsafe_allow_html=True)

# Initialize session state
for key in ['df', 'processed_df', 'models', 'metrics', 'X_test', 'y_test',
            'scaler', 'label_encoders', 'pca', 'n_pca_components', 'original_features', 'scaler_columns']:
    if key not in st.session_state:
        if key in ['models', 'metrics']:
            st.session_state[key] = {}
        else:
            st.session_state[key] = None

# ========== Helper functions (ML & preprocessing) ==========

def handle_missing_values(df):
    """Handle NaN and missing values intelligently"""
    df_clean = df.copy()

    # Report missing values
    missing_counts = df_clean.isnull().sum()
    if missing_counts.sum() > 0:
        st.warning(f"Found {missing_counts.sum()} missing values")
        # For numeric columns use mean, for categorical use mode
        numeric_cols = df_clean.select_dtypes(include=np.number).columns
        categorical_cols = df_clean.select_dtypes(exclude=np.number).columns

        for col in numeric_cols:
            if df_clean[col].isnull().sum() > 0:
                df_clean[col].fillna(df_clean[col].mean(), inplace=True)

        for col in categorical_cols:
            if df_clean[col].isnull().sum() > 0:
                mode_val = df_clean[col].mode()
                fill_val = mode_val[0] if len(mode_val) > 0 else 'Unknown'
                df_clean[col].fillna(fill_val, inplace=True)

    return df_clean


def handle_outliers(df, lower_pct=0.01, upper_pct=0.99, exclude_cols=None):
    """Cap outliers using percentile winsorization for numeric columns."""
    df_o = df.copy()
    if exclude_cols is None:
        exclude_cols = ['label', 'attack_cat']

    num_cols = df_o.select_dtypes(include=np.number).columns.tolist()
    num_cols = [c for c in num_cols if c not in exclude_cols]

    for col in num_cols:
        try:
            lower = df_o[col].quantile(lower_pct)
            upper = df_o[col].quantile(upper_pct)
            df_o[col] = np.where(df_o[col] < lower, lower, df_o[col])
            df_o[col] = np.where(df_o[col] > upper, upper, df_o[col])
        except Exception:
            # If column can't be quantiled (e.g., constant), skip
            continue

    return df_o


def encode_categorical_features(df, categorical_cols=None):
    """Encode categorical features with LabelEncoder (returns encoders dict)"""
    df_encoded = df.copy()
    label_encoders = {}

    if categorical_cols is None:
        categorical_cols = df_encoded.select_dtypes(include=['object', 'category']).columns.tolist()
        categorical_cols = [col for col in categorical_cols if col not in ['attack_cat', 'label']]

    for col in categorical_cols:
        if col in df_encoded.columns:
            le = LabelEncoder()
            try:
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                label_encoders[col] = le
            except Exception as e:
                st.warning(f"Could not encode {col}: {e}")

    return df_encoded, label_encoders


def select_important_features(df, target_col='label', n_features=25):
    """
    Select features by importance to target variable using Random Forest.
    Returns: to_drop list, feature_importance dataframe, important_features list
    """
    # Prepare data
    X = df.drop([target_col, 'attack_cat'], axis=1, errors='ignore')
    y = df[target_col]

    # If there is only one class, return empty importance
    if y.nunique() < 2 or X.shape[1] == 0:
        return [], pd.DataFrame({'feature': X.columns, 'importance': [0.0]*len(X.columns)}), list(X.columns)

    # Quick Random Forest to get feature importance - smaller forest to be fast
    try:
        rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1, max_depth=10)
        rf.fit(X, y)
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)
    except Exception as e:
        st.warning(f"Feature importance calculation failed: {e}")
        # Fall back to equal importance
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': [0.0]*len(X.columns)
        })

    # Determine important features
    n_keep = min(n_features, X.shape[1])
    important_features = feature_importance.head(n_keep)['feature'].tolist()
    to_drop = [col for col in X.columns if col not in important_features]

    return to_drop, feature_importance, important_features


def scale_features(df, exclude_cols=None):
    """Scale numerical features using StandardScaler"""
    df_scaled = df.copy()

    if exclude_cols is None:
        exclude_cols = ['label', 'attack_cat']

    numeric_cols = df_scaled.select_dtypes(include=np.number).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col not in exclude_cols]

    scaler = StandardScaler()
    if len(numeric_cols) > 0:
        df_scaled[numeric_cols] = scaler.fit_transform(df_scaled[numeric_cols])

    return df_scaled, scaler, numeric_cols


def apply_pca(X, n_components=None, variance_threshold=0.95):
    """Apply PCA to reduce dimensionality while preserving variance"""
    if n_components is None:
        pca_temp = PCA()
        pca_temp.fit(X)
        cumsum = np.cumsum(pca_temp.explained_variance_ratio_)
        n_components = np.argmax(cumsum >= variance_threshold) + 1
        n_components = max(1, min(n_components, X.shape[1]))

    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X)

    return X_pca, pca, n_components


def load_models_from_folder():
    """Load available model file paths from models/ folder (friendly names -> paths)"""
    models_dict = {}
    models_folder = 'models'

    if not os.path.exists(models_folder):
        return models_dict

    model_files = {
        'decision_tree.pkl': 'Decision Tree',
        'random_forest.pkl': 'Random Forest',
        'xgboost.pkl': 'XGBoost',
    }

    for filename, friendly in model_files.items():
        p = os.path.join(models_folder, filename)
        if os.path.exists(p):
            models_dict[friendly] = p

    # Also return paths for scaler/encoders/metrics if present
    aux = {}
    if os.path.exists(os.path.join(models_folder, 'scaler.pkl')):
        aux['scaler'] = os.path.join(models_folder, 'scaler.pkl')
    if os.path.exists(os.path.join(models_folder, 'le_dict.pkl')):
        aux['le_dict'] = os.path.join(models_folder, 'le_dict.pkl')
    if os.path.exists(os.path.join(models_folder, 'model_metrics.pkl')):
        aux['metrics'] = os.path.join(models_folder, 'model_metrics.pkl')
    models_dict.update(aux)
    return models_dict


def save_best_model_to_folder(model, model_name, current_accuracy):
    """Save model and metadata to models/ folder"""
    models_folder = 'models'
    os.makedirs(models_folder, exist_ok=True)

    model_filename_map = {
        'Random Forest': 'random_forest.pkl',
        'XGBoost': 'xgboost.pkl',
        'Decision Tree': 'decision_tree.pkl'
    }

    if model_name not in model_filename_map:
        return False

    model_path = os.path.join(models_folder, model_filename_map[model_name])

    # Save model file
    try:
        dump(model, model_path)
        st.success(f"✅ {model_name} saved to {model_path}")
    except Exception as e:
        st.warning(f"Could not save {model_name}: {e}")
        return False

    return True


def get_saved_models_metrics():
    """Load metrics dict if present"""
    metrics_file = os.path.join('models', 'model_metrics.pkl')
    if os.path.exists(metrics_file):
        try:
            m = load(metrics_file)
            if isinstance(m, dict):
                return m
        except Exception:
            pass
    return {}

# ========== Sidebar navigation (kept intact) ==========
st.sidebar.title("🛡️ CyberGuard ML")

pages = {
    "Home": "🏠",
    "Load Dataset": "📊",
    "Process Data": "🔧",
    "Visualize Data": "📈",
    "Train Models": "🤖",
    "Model Performance": "📉",
    "Test Model": "🧪"
}

for page_name, icon in pages.items():
    if st.sidebar.button(f"{icon} {page_name}", use_container_width=True):
        st.session_state.current_page = page_name

page = st.session_state.get("current_page", "Home")

# ========== HOME page (kept mostly intact) ==========
if page == "Home":
    st.markdown("<h1 class='header'>Cyber Attack Detection</h1>", unsafe_allow_html=True)
    st.markdown("### *Real-time ML-powered intrusion detection system*")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("<div class='metric-card'><h3>UNSW-NB15</h3><p>Dataset Source</p></div>", unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='metric-card'><h3>9 Attack Types</h3><p>Fuzzers, DoS, Exploits, etc.</p></div>", unsafe_allow_html=True)
    with col3:
        st.markdown("<div class='metric-card'><h3>High Accuracy</h3> Above 95% <p></p></div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Model Performance Dashboard")

    # Load metrics from session or saved models
    metrics_to_display = dict(st.session_state.metrics) if st.session_state.metrics else {}
    if not metrics_to_display:
        saved_metrics = get_saved_models_metrics()
        if saved_metrics:
            metrics_to_display = saved_metrics
            st.info("📂 Displaying metrics from locally saved models")
        else:
            st.info("Train models to see performance metrics.")
            st.stop()
    else:
        st.info("✅ Displaying metrics from current session trained models")

    if metrics_to_display:
        # Prepare dataframe carefully (handle missing keys)
        metrics_rows = []
        for name, m in metrics_to_display.items():
            report_dict = m.get('report_dict', {})
            # support both '1' or 1 keys
            pos_key = '1' if '1' in report_dict else 1
            pos_stats = report_dict.get(pos_key, {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0})
            metrics_rows.append({
                "Model": name,
                "Accuracy": f"{m.get('acc', 0.0):.4f}",
                "Precision": f"{pos_stats.get('precision', 0.0):.4f}",
                "Recall": f"{pos_stats.get('recall', 0.0):.4f}",
                "F1": f"{pos_stats.get('f1-score', 0.0):.4f}"
            })
        metrics_df = pd.DataFrame(metrics_rows)
        st.dataframe(metrics_df, use_container_width=True)

# ========== LOAD DATASET ==========
elif page == "Load Dataset":
    st.markdown("<h1 class='header'>📊 Load Dataset</h1>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload `concatenated.csv`", type="csv", help="UNSW-NB15 concatenated dataset")

    if uploaded:
        with st.spinner("Loading data..."):
            st.session_state.df = pd.read_csv(uploaded)
        st.success("Dataset loaded!")

        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("Rows", len(st.session_state.df))
        with c2:
            st.metric("Columns", len(st.session_state.df.columns))

        st.write("**Preview**")
        st.dataframe(st.session_state.df.head(100), use_container_width=True)

# ========== PROCESS DATA ==========
elif page == "Process Data":
    st.markdown("<h1 class='header'>🔧 Process Data</h1>", unsafe_allow_html=True)
    if st.session_state.df is None:
        st.warning("⚠️ Please load dataset first from 📊 Load Dataset page")
        st.stop()

    st.write("### Processing your dataset through intelligent steps...")
    df = st.session_state.df.copy()

    # Step 1: Handle Missing Values
    with st.spinner("Step 1: Handling missing values..."):
        st.write("### Step 1: Handle Missing Values")
        df_clean = handle_missing_values(df)
        missing_count = df.isnull().sum().sum()
        st.success(f"✓ Cleaned missing values (Found and handled: {missing_count} NaN values)")

    # Step 2: Encode Categorical Features
    with st.spinner("Step 2: Encoding categorical features..."):
        st.write("### Step 2: Encode Categorical Features")
        # Keep same default categorical columns as before, but safe-check
        cat_cols = [c for c in ['proto', 'service', 'state'] if c in df_clean.columns]
        df_encoded, label_encoders = encode_categorical_features(df_clean, cat_cols)
        # persist encoders
        try:
            dump(label_encoders, 'label_encoders.pkl')
            os.makedirs('models', exist_ok=True)
            dump(label_encoders, 'models/le_dict.pkl')
        except Exception as e:
            st.warning(f"Could not persist label encoders: {e}")
        st.success(f"✓ Encoded {len(label_encoders)} categorical features")

    # Preserve attack_cat as category if present
    if 'attack_cat' in df_encoded.columns:
        try:
            df_encoded['attack_cat'] = df_encoded['attack_cat'].astype('category')
        except Exception:
            pass

    # Step 3: Handle outliers & feature importance selection
    with st.spinner("Step 3: Feature importance analysis..."):
        st.write("### Step 3: Select Important Features for Attack Detection")
        try:
            df_encoded = handle_outliers(df_encoded, lower_pct=0.01, upper_pct=0.99)
            st.info("✓ Outliers handled (winsorized) on numeric features")
        except Exception as e:
            st.warning(f"Outlier handling failed: {e}")

        # If 'label' not present, we cannot select by importance
        if 'label' not in df_encoded.columns:
            st.error("Dataset must contain 'label' column for supervised processing.")
            st.stop()

        unimportant_features, feature_importance_df, important_features = select_important_features(
            df_encoded, target_col='label', n_features=25
        )
        df_reduced = df_encoded.drop(columns=unimportant_features, errors='ignore')
        # persist artifacts
        try:
            dump(unimportant_features, 'dropped_features.pkl')
            dump(feature_importance_df, 'feature_importance.pkl')
        except Exception:
            pass

        # Save pre-SMOTE attack category counts for visualization (preserve original 9 types)
        try:
            if 'attack_cat' in df_encoded.columns:
                pre_smote_counts = df_encoded['attack_cat'].value_counts().to_dict()
                st.session_state.pre_smote_attack_counts = pre_smote_counts
                os.makedirs('models', exist_ok=True)
                dump(pre_smote_counts, 'models/pre_smote_attack_counts.pkl')
        except Exception:
            pass

        st.success(f"✓ Kept {len(important_features)} important features (removed {len(unimportant_features)} low-importance features)")

        if len(unimportant_features) > 0:
            with st.expander(f"View {len(unimportant_features)} removed low-importance features"):
                st.write(unimportant_features)

    # Step 4: Scale Numerical Features
    with st.spinner("Step 4: Scaling numerical features..."):
        st.write("### Step 4: Scale Numerical Features")
        exclude_from_scaling = ['label', 'attack_cat']
        df_scaled, scaler, scaled_cols = scale_features(df_reduced, exclude_from_scaling)

        # persist scaler & columns
        try:
            dump(scaler, 'feature_scaler.pkl')
            os.makedirs('models', exist_ok=True)
            dump(scaler, 'models/scaler.pkl')
            dump(scaled_cols, 'models/scaler_columns.pkl')
        except Exception as e:
            st.warning(f"Could not persist scaler artifacts: {e}")

        st.session_state.scaler = scaler
        st.session_state.scaler_columns = scaled_cols

        # Persist original features (used for alignment)
        original_features = [c for c in df_scaled.columns if c not in ['label', 'attack_cat']]
        st.session_state.original_features = original_features
        try:
            os.makedirs('models', exist_ok=True)
            dump(original_features, 'models/original_features.pkl')
            dump(original_features, 'original_features.pkl')
        except Exception:
            pass

        # SMOTE: choose a safe strategy; we will upsample minority (attacks) to match majority if imbalance is significant
        try:
            current_normals = int((df_scaled['label'] == 0).sum())
            current_attacks = int((df_scaled['label'] == 1).sum())
            if current_attacks == 0:
                st.info("No attack samples found - SMOTE skipped.")
            else:
                imbalance_ratio = (current_normals / (current_attacks + 1))
                # if attack class is minority by > 1.2x, apply SMOTE to balance (auto)
                if imbalance_ratio > 1.2:
                    st.info(f"Applying SMOTE to balance classes (normals: {current_normals:,}, attacks: {current_attacks:,})")
                    X_sm = df_scaled.drop(columns=['label', 'attack_cat'], errors='ignore')
                    y_sm = df_scaled['label'].astype(int)
                    sm = SMOTE(random_state=42, sampling_strategy='auto', n_jobs=-1)
                    X_res, y_res = sm.fit_resample(X_sm, y_sm)
                    df_res = pd.DataFrame(X_res, columns=X_sm.columns)
                    df_res['label'] = y_res
                    # Create attack_cat column: map labels to 'normal'/'attack' for synthetic samples
                    df_res['attack_cat'] = df_res['label'].apply(lambda v: 'normal' if int(v) == 0 else 'attack')
                    df_scaled = df_res
                    st.success(f"✓ SMOTE applied. New dataset size: {len(df_scaled):,} rows")
                else:
                    st.info("SMOTE not applied (classes reasonably balanced)")
        except Exception as e:
            st.warning(f"SMOTE step failed: {e}")

        st.success(f"✓ Scaled {len(scaled_cols)} numerical features")

    # Store processed data and encoders
    st.session_state.processed_df = df_scaled
    st.session_state.label_encoders = label_encoders

    st.markdown("---")
    st.write("### 📊 Processing Summary")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        try:
            st.metric("Original Features", st.session_state.df.shape[1]-2)
        except Exception:
            st.metric("Original Features", "N/A")
    with col2:
        st.metric("Features After Cleanup", max(df_reduced.shape[1]-2, 0))
    with col3:
        st.metric("Unimportant Features Removed", len(unimportant_features))
    with col4:
        st.metric("Total Records", len(df_scaled))

    st.markdown("---")
    st.write("**Processed Data Preview (First 5 rows)**")
    st.dataframe(df_scaled.head(), use_container_width=True)
    st.markdown("---")
    st.info("✅ Data processing complete! You can now go to 🤖 Train Models to train your models.")

# ========== VISUALIZE DATA (kept intact, small safety checks) ==========
elif page == "Visualize Data":
    st.markdown("<h1 class='header'>📈 Visualize Data</h1>", unsafe_allow_html=True)
    if st.session_state.processed_df is None:
        st.info("Process data first.")
        st.stop()

    df = st.session_state.processed_df

    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Attacks", "📊 Features Important", "Correlations"])

    # Tab 1: Overview
    with tab1:
        st.markdown("### 📊 Dataset Overview & Statistics")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📦 Total Records", f"{len(df):,}")
        with col2:
            st.metric("🟢 Normal Traffic", f"{len(df[df.label == 0]):,}")
        with col3:
            st.metric("🔴 Attack Traffic", f"{len(df[df.label == 1]):,}")
        with col4:
            attack_pct = (len(df[df.label == 1]) / len(df)) * 100 if len(df) > 0 else 0.0
            st.metric("⚠️ Attack %", f"{attack_pct:.2f}%")

        st.markdown("---")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Class Distribution (Pie Chart)")
            fig, ax = plt.subplots(figsize=(8, 6))
            labels = ['Normal', 'Attack']
            sizes = [len(df[df.label == 0]), len(df[df.label == 1])]
            explode = (0.05, 0.1)
            wedges, texts, autotexts = ax.pie(sizes, explode=explode, labels=labels,
                                              autopct='%1.1f%%', shadow=True, startangle=90,
                                              textprops={'fontsize': 11, 'fontweight': 'bold'})
            ax.set_title("Traffic Classification", fontsize=12, fontweight='bold')
            st.pyplot(fig)

        with col2:
            st.markdown("#### Dataset Information")
            info_data = {
                'Metric': ['Total Features', 'Numerical Features', 'Categorical Features',],
                'Value': [
                    str(df.shape[1] - 2),
                    str(len(df.select_dtypes(include=np.number).columns)-4 if len(df.select_dtypes(include=np.number).columns) >= 4 else max(len(df.select_dtypes(include=np.number).columns), 0)),
                    str(len(df.select_dtypes(exclude=np.number).columns)+2)
                ]
            }
            info_df = pd.DataFrame(info_data)
            st.dataframe(info_df, use_container_width=True, hide_index=True)

    # Tab 2: Attacks
    with tab2:
        st.markdown("### 🔴 Attack Analysis & Distribution")
        pre_counts = None
        if hasattr(st.session_state, 'pre_smote_attack_counts') and st.session_state.get('pre_smote_attack_counts'):
            pre_counts = st.session_state.pre_smote_attack_counts
        elif os.path.exists('models/pre_smote_attack_counts.pkl'):
            try:
                pre_counts = load('models/pre_smote_attack_counts.pkl')
            except Exception:
                pre_counts = None

        if pre_counts:
            attack_counts = pd.Series(pre_counts)
            attack_counts = attack_counts[attack_counts.index.str.lower() != 'normal'] if not attack_counts.empty else attack_counts
            total_attacks = attack_counts.sum()
        else:
            # fallback
            if 'attack_cat' in df.columns:
                attack_df = df[df['attack_cat'].astype(str).str.lower() != 'normal']
                attack_counts = attack_df['attack_cat'].value_counts()
                total_attacks = attack_counts.sum()
            else:
                attack_counts = pd.Series([])
                total_attacks = 0

        # Summary metrics
        if not attack_counts.empty:
            chart_data = attack_counts
            attack_total = int(chart_data.sum())
            attack_types = len(chart_data)
            most_common = chart_data.index[0] if attack_types > 0 else 'N/A'
        else:
            chart_data = pd.Series([])
            attack_total = 0
            attack_types = 0
            most_common = 'N/A'

        col_s1, col_s2, col_s3, col_s4 = st.columns(4)
        with col_s1:
            st.metric("🔴 Total Attacks", f"{attack_total:,}")
        with col_s2:
            st.metric("📈 Attack Types", attack_types)
        with col_s3:
            pct = (attack_total / len(df) * 100) if len(df) > 0 else 0.0
            st.metric("⚠️ % of Dataset", f"{pct:.2f}%")
        with col_s4:
            st.metric("🥇 Most Common", most_common)

        st.markdown("---")
        col1, col2 = st.columns([1.5, 1])
        with col1:
            st.markdown("####  Attack Categories Distribution")
            if not chart_data.empty:
                chart_data = chart_data[chart_data.index.astype(str).str.lower() != 'normal']
                fig, ax = plt.subplots(figsize=(12, 8))
                colors_attack = plt.cm.Spectral(np.linspace(0, 1, len(chart_data)))
                bars = ax.bar(range(len(chart_data)), chart_data.values, color=colors_attack, edgecolor='black', linewidth=2)

                for i, (v, bar) in enumerate(zip(chart_data.values, bars)):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{v:,}',
                           ha='center', va='bottom', fontweight='bold', fontsize=11)

                chart_total = chart_data.sum() if chart_data.sum() > 0 else 1
                for i, (attack_name, v) in enumerate(zip(chart_data.index, chart_data.values)):
                    pct = (v / chart_total) * 100
                    ax.text(i, v * 0.5, f'{pct:.1f}%',
                           ha='center', va='center', fontweight='bold', fontsize=12, color='white')

                ax.set_xticks(range(len(chart_data)))
                ax.set_xticklabels([name.upper() for name in chart_data.index], fontsize=11, fontweight='bold', rotation=45, ha='right')
                ax.set_ylabel("Count", fontsize=13, fontweight='bold')
                ax.set_title("Active Attack Types Distribution", fontsize=14, fontweight='bold', pad=20)
                ax.grid(axis='y', alpha=0.3, linestyle='--')
                plt.tight_layout()
                st.pyplot(fig)
            else:
                st.info("No per-attack distribution available")

        with col2:
            st.markdown("####  Attack Distribution Table")
            summary_data = []
            for attack, count in attack_counts.items():
                if str(attack).lower() != 'normal':
                    pct = (count / total_attacks) * 100 if total_attacks > 0 else 0.0
                    summary_data.append({
                        '🔴 Attack Type': str(attack).upper(),
                        'Count': f'{count:,}',
                        'Percentage': f'{pct:.2f}%'
                    })
            summary_df = pd.DataFrame(summary_data)
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # Tab 3: Features Important
    with tab3:
        st.markdown("### 🎯 Feature Importance Analysis for Attack Detection")
        if os.path.exists('feature_importance.pkl'):
            try:
                feature_importance_df = load('feature_importance.pkl')
                top_15 = feature_importance_df.head(15)
                top_20 = feature_importance_df.head(20)
                total_importance = feature_importance_df['importance'].sum() if 'importance' in feature_importance_df.columns else 1.0
                top_5_importance = top_15.head(5)['importance'].sum() if not top_15.empty else 0.0
                top_10_importance = top_15.head(10)['importance'].sum() if not top_15.empty else 0.0
                top_15_importance = top_15['importance'].sum() if not top_15.empty else 0.0
                top_20_importance = top_20['importance'].sum() if not top_20.empty else 0.0

                st.markdown("#### Key Insights")
                col_s1, col_s2, col_s3, col_s4 = st.columns(4)
                with col_s1:
                    st.metric("Top 5 Coverage", f"{(top_5_importance/total_importance)*100:.1f}%")
                with col_s2:
                    st.metric("Top 10 Coverage", f"{(top_10_importance/total_importance)*100:.1f}%")
                with col_s3:
                    st.metric("Top 15 Coverage", f"{(top_15_importance/total_importance)*100:.1f}%")
                with col_s4:
                    st.metric("Top 20 Coverage", f"{(top_20_importance/total_importance)*100:.1f}%")

                st.markdown("---")
                col1, col2 = st.columns([2, 1])
                with col1:
                    st.markdown("#### Top 15 Most Important Features")
                    fig, ax = plt.subplots(figsize=(10, 8))
                    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(top_15))) if not top_15.empty else plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, 1))
                    bars = ax.barh(range(len(top_15)), top_15['importance'].values if not top_15.empty else [], color=colors, edgecolor='black', linewidth=1.2)
                    for i, (idx, row) in enumerate(top_15.iterrows()):
                        ax.text(row['importance'] + 0.0005, i, f"{row['importance']:.4f}", va='center', fontsize=9, fontweight='bold')
                    ax.set_yticks(range(len(top_15)))
                    ax.set_yticklabels(top_15['feature'].values if not top_15.empty else [])
                    ax.set_xlabel("Importance Score", fontsize=11, fontweight='bold')
                    ax.set_title("Feature Importance Ranking", fontsize=13, fontweight='bold', pad=20)
                    ax.invert_yaxis()
                    ax.grid(axis='x', alpha=0.3, linestyle='--')
                    plt.tight_layout()
                    st.pyplot(fig)

                with col2:
                    st.markdown("#### Top 5 Features Detailed")
                    if not top_15.empty:
                        top_5_table = top_15.head(5)[['feature', 'importance']].copy()
                        top_5_table['importance'] = top_5_table['importance'].apply(lambda x: f"{x:.6f}")
                        top_5_table.index = ['Rank 1', 'Rank 2', 'Rank 3', 'Rank 4', 'Rank 5'][:len(top_5_table)]
                        st.dataframe(top_5_table, use_container_width=True)
                    else:
                        st.info("No feature importance data available")
            except Exception as e:
                st.warning(f"Could not load feature importance: {e}")
        else:
            st.warning("Process data first to see feature importance analysis")

    # Tab 4: Correlations
    with tab4:
        st.markdown("### 🔗 Feature Correlations Analysis")
        num_df = df.select_dtypes(include=np.number)
        corr = num_df.corr()
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("📊 Total Features Analyzed", corr.shape[0])
        with col2:
            high_corr_count = len(np.where((np.abs(corr.values) > 0.7) & (np.abs(corr.values) < 1.0))[0]) // 2
            st.metric("🔥 High Correlations (>0.7)", high_corr_count)
        with col3:
            mod_corr_count = len(np.where((np.abs(corr.values) > 0.5) & (np.abs(corr.values) <= 0.7))[0]) // 2
            st.metric("⚡ Moderate Correlations (0.5-0.7)", mod_corr_count)

        st.markdown("---")
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown("#### 🗺️ Correlation Heatmap")
            fig, ax = plt.subplots(figsize=(14, 12))
            sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax, square=True,
                       cbar_kws={"shrink": .8}, linewidths=0.5, linecolor='gray',
                       annot=False, vmin=-1, vmax=1)
            ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight='bold', pad=15)
            plt.tight_layout()
            st.pyplot(fig)
        with col2:
            st.markdown("#### 📋 Top Correlations")
            corr_pairs = []
            for i in range(len(corr.columns)):
                for j in range(i+1, len(corr.columns)):
                    corr_val = corr.iloc[i, j]
                    if abs(corr_val) > 0.5:
                        corr_pairs.append({
                            'Feature 1': corr.columns[i],
                            'Feature 2': corr.columns[j],
                            'Correlation': corr_val
                        })
            if corr_pairs:
                top_corr_df = pd.DataFrame(corr_pairs).copy()
                top_corr_df['Abs_Correlation'] = top_corr_df['Correlation'].abs()
                top_corr_df = top_corr_df.sort_values('Abs_Correlation', ascending=False).head(10)
                top_corr_df['Correlation'] = top_corr_df['Correlation'].apply(lambda x: f"{x:.4f}")
                top_corr_df = top_corr_df.drop('Abs_Correlation', axis=1)
                st.dataframe(top_corr_df, use_container_width=True, hide_index=True)
            else:
                st.info("No correlations > 0.5 found")

# ========== TRAIN MODELS (improved & safer) ==========
elif page == "Train Models":
    st.markdown("<h1 class='header'>🤖 Train Models</h1>", unsafe_allow_html=True)
    if st.session_state.processed_df is None:
        st.info("Process data first.")
        st.stop()

    df = st.session_state.processed_df.copy()
    if 'label' not in df.columns:
        st.error("'label' column missing from processed data.")
        st.stop()

    X = df.drop(['attack_cat', 'label'], axis=1, errors='ignore')
    y = df['label'].astype(int)

    original_features = list(X.columns)
    st.session_state.original_features = original_features
    os.makedirs('models', exist_ok=True)
    dump(original_features, 'models/original_features.pkl')

    # Use stratified split
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True, stratify=y)
    except Exception:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)

    st.session_state.X_test, st.session_state.y_test = X_test, y_test
    st.info(f"Train: {len(X_train)} | Test: {len(X_test)}")

    models_to_train = st.multiselect("Select Models", ["Random Forest", "Decision Tree", "XGBoost"], default=["Random Forest"])

    if st.button("🚀 Train Selected Models", type="primary"):
        progress = st.progress(0)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for i, name in enumerate(models_to_train):
            with st.spinner(f"Training {name}..."):
                try:
                    if name == "Decision Tree":
                        param_grid = {
                            'criterion': ['gini', 'entropy'],
                            'max_depth': [None, 10, 15, 20],
                            'min_samples_split': [2, 4, 8],
                            'min_samples_leaf': [1, 2, 4]
                        }
                        dt = DecisionTreeClassifier(class_weight='balanced', random_state=42)
                        grid_search = GridSearchCV(dt, param_grid, cv=skf, scoring='f1', n_jobs=-1)
                        grid_search.fit(X_train, y_train)
                        model = grid_search.best_estimator_
                        st.write(f"Best DT Params: {grid_search.best_params_}")

                    elif name == "Random Forest":
                        param_dist = {
                            'n_estimators': [50, 100, 200],
                            'max_depth': [5, 10, 15, None],
                            'min_samples_split': [2, 4, 8],
                            'min_samples_leaf': [1, 2, 4],
                            'max_features': ['sqrt', 'log2', None]
                        }
                        rf = RandomForestClassifier(random_state=42, n_jobs=-1, class_weight='balanced')
                        random_search = RandomizedSearchCV(rf, param_distributions=param_dist, n_iter=8, cv=skf, scoring='f1', verbose=0, n_jobs=-1, random_state=42)
                        random_search.fit(X_train, y_train)
                        model = random_search.best_estimator_
                        st.write(f"Best RF Params: {random_search.best_params_}")

                    elif name == "XGBoost":
                        param_dist = {
                            'n_estimators': [100, 200, 400],
                            'max_depth': [3, 5, 8],
                            'learning_rate': [0.01, 0.05, 0.1],
                            'subsample': [0.6, 0.8, 1.0],
                            'colsample_bytree': [0.6, 0.8, 1.0],
                            'gamma': [0, 0.1, 0.3],
                            'min_child_weight': [1, 3, 5]
                        }
                        xgb = XGBClassifier(
                            objective='binary:logistic',
                            eval_metric='logloss',
                            random_state=42,
                            use_label_encoder=False,
                            n_jobs=-1
                        )
                        xgb_search = RandomizedSearchCV(
                            xgb,
                            param_distributions=param_dist,
                            n_iter=12,
                            cv=skf,
                            scoring='f1',
                            verbose=0,
                            n_jobs=-1,
                            random_state=42
                        )
                        xgb_search.fit(X_train, y_train)
                        model = xgb_search.best_estimator_
                        st.write(f"Best XGB Params: {xgb_search.best_params_}")

                    else:
                        st.warning(f"Unknown model selection: {name}")
                        continue

                    # Evaluate
                    pred = model.predict(X_test)
                    acc = accuracy_score(y_test, pred)
                    report = classification_report(y_test, pred, output_dict=True)
                    cm = confusion_matrix(y_test, pred)

                    # Save model into models/ folder & session
                    model_filename = os.path.join('models', f"{name.replace(' ', '_').lower()}.pkl")
                    dump(model, model_filename)
                    st.session_state.models[name] = model_filename
                    st.session_state.metrics[name] = {
                        'acc': acc, 'report_dict': report,
                        'report': classification_report(y_test, pred),
                        'cm': cm
                    }

                    # Save scaler & encoders together as well (so Test Model can load them)
                    try:
                        if st.session_state.scaler is not None:
                            dump(st.session_state.scaler, os.path.join('models', 'scaler.pkl'))
                        if st.session_state.label_encoders is not None:
                            dump(st.session_state.label_encoders, os.path.join('models', 'le_dict.pkl'))
                        dump(st.session_state.metrics, os.path.join('models', 'model_metrics.pkl'))
                    except Exception:
                        pass

                    # Save best model (overwrite)
                    save_best_model_to_folder(model, name, acc)

                except Exception as e:
                    st.warning(f"Training {name} failed: {e}")

            try:
                pct = int(((i + 1) / len(models_to_train)) * 100)
            except Exception:
                pct = 100
            progress.progress(pct)
        st.success("Model(s) trained!")

# ========== MODEL PERFORMANCE (keeps UI intact, defensive indexing) ==========
elif page == "Model Performance":
    st.markdown("<h1 class='header'>📉 Model Performance</h1>", unsafe_allow_html=True)
    if not st.session_state.metrics:
        st.info("No models trained.")
        st.stop()

    for name, m in st.session_state.metrics.items():
        st.markdown(f"### {name}")
        cols = st.columns(4)
        cols[0].metric("Accuracy", f"{m.get('acc', 0.0):.4f}")
        report_dict = m.get('report_dict', {})
        pos_key = '1' if '1' in report_dict else 1
        pos_stats = report_dict.get(pos_key, {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0})
        cols[1].metric("Precision", f"{pos_stats.get('precision', 0.0):.4f}")
        cols[2].metric("Recall", f"{pos_stats.get('recall', 0.0):.4f}")
        cols[3].metric("F1", f"{pos_stats.get('f1-score', 0.0):.4f}")

        c1, c2 = st.columns(2)
        with c1:
            st.text("Classification Report")
            st.code(m.get('report', 'N/A'))
        with c2:
            st.text("Confusion Matrix")
            cm = m.get('cm')
            if cm is not None:
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, xticklabels=['Normal', 'Attack'], yticklabels=['Normal', 'Attack'])
                ax.set_title(f'{name} Confusion Matrix')
                ax.set_xlabel('Predicted')
                ax.set_ylabel('Actual')
                st.pyplot(fig)
            else:
                st.info("No confusion matrix available")
        st.markdown("---")

    try:
        best = max(st.session_state.metrics.items(), key=lambda x: x[1].get('acc', 0.0))
        st.markdown(f"<div class='success-card'><h3>Best Model: {best[0]}</h3><p>Accuracy: {best[1].get('acc', 0.0):.4f}</p></div>", unsafe_allow_html=True)
    except Exception:
        pass

# ========== TEST MODEL (safer, more tolerant) ==========
elif page == "Test Model":
    st.markdown("<h1 class='header'>🧪 Test Model</h1>", unsafe_allow_html=True)

    # Build models_to_use: prefer session models then models/ folder
    models_to_use = {}
    best_model_name = None
    best_acc = -1

    if st.session_state.models:
        st.info("✅ Using models trained in this session")
        for name, path in st.session_state.models.items():
            if os.path.exists(path):
                models_to_use[name] = path
                acc = st.session_state.metrics.get(name, {}).get('acc', -1)
                if acc > best_acc:
                    best_acc = acc
                    best_model_name = name

    if not models_to_use:
        st.info("📂 Loading pre-trained models from models/ folder...")
        folder_models = load_models_from_folder()
        if folder_models:
            # folder_models maps friendly name -> path
            for name, path in folder_models.items():
                if name in ['Decision Tree', 'Random Forest', 'XGBoost']:
                    models_to_use[name] = path
            # pick first available as best if no metrics present
            if models_to_use:
                best_model_name = next(iter(models_to_use.keys()))
                best_acc = -1
        else:
            st.error("❌ No models found! Please train models first or check models/ folder.")
            st.stop()

    if best_model_name is None:
        st.error("❌ No models could be loaded.")
        st.stop()

    # Load preprocessing artifacts (scaler, encoders, original_features, scaler_columns)
    scaler = None
    if st.session_state.scaler is not None:
        scaler = st.session_state.scaler
        st.success("✓ Scaler loaded from session")
    elif os.path.exists('feature_scaler.pkl'):
        try:
            scaler = load('feature_scaler.pkl')
            st.success("✓ Scaler loaded from file")
        except Exception:
            scaler = None
    elif os.path.exists('models/scaler.pkl'):
        try:
            scaler = load('models/scaler.pkl')
            st.success("✓ Scaler loaded from models/ folder")
        except Exception:
            scaler = None

    label_encoders = {}
    if st.session_state.label_encoders is not None:
        label_encoders = st.session_state.label_encoders
    elif os.path.exists('label_encoders.pkl'):
        try:
            label_encoders = load('label_encoders.pkl')
        except Exception:
            label_encoders = {}
    elif os.path.exists('models/le_dict.pkl'):
        try:
            label_encoders = load('models/le_dict.pkl')
        except Exception:
            label_encoders = {}

    # PCA if any (optional)
    pca_model = st.session_state.pca if st.session_state.pca is not None else (load('pca_model.pkl') if os.path.exists('pca_model.pkl') else None)

    # original_features and dropped features
    original_features = None
    if hasattr(st.session_state, 'original_features') and st.session_state.get('original_features'):
        original_features = st.session_state.original_features
    elif os.path.exists('models/original_features.pkl'):
        try:
            original_features = load('models/original_features.pkl')
        except Exception:
            original_features = None
    elif os.path.exists('original_features.pkl'):
        try:
            original_features = load('original_features.pkl')
        except Exception:
            original_features = None

    dropped_features = load('dropped_features.pkl') if os.path.exists('dropped_features.pkl') else []

    scaler_columns = None
    if hasattr(st.session_state, 'scaler_columns') and st.session_state.get('scaler_columns'):
        scaler_columns = st.session_state.scaler_columns
    elif os.path.exists('models/scaler_columns.pkl'):
        try:
            scaler_columns = load('models/scaler_columns.pkl')
        except Exception:
            scaler_columns = None

    st.info(f"✅ Using best model: **{best_model_name}**")
    best_model_path = models_to_use[best_model_name]
    try:
        best_model = load(best_model_path)
    except Exception as e:
        st.error(f"Could not load model file: {e}")
        st.stop()

    uploaded_test = st.file_uploader("Upload Test CSV (same format)", type="csv")

    if uploaded_test:
        test_df = pd.read_csv(uploaded_test)
        st.write(f"**Loaded {len(test_df)} test samples**")

        true_labels = None
        if 'label' in test_df.columns:
            true_labels = test_df['label'].astype(int).tolist()
            test_df = test_df.drop('label', axis=1)

        if 'attack_cat' in test_df.columns:
            try:
                test_df = test_df.drop('attack_cat', axis=1)
            except Exception:
                pass

        # Step 1: Missing values
        test_df = handle_missing_values(test_df)

        # Step 2: encode categorical using saved encoders
        for col, le in label_encoders.items():
            if col in test_df.columns:
                try:
                    test_df[col] = le.transform(test_df[col].astype(str))
                except Exception:
                    # Fallback: map unseen categories to -1 or label-encode on the fly
                    try:
                        test_df[col] = test_df[col].astype(str).map(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
                    except Exception:
                        test_df[col] = 0

        # Step 3: drop features that were removed during training
        test_df = test_df.drop(columns=dropped_features, errors='ignore')

        # Step 4: Align features with training set
        if original_features:
            training_features = original_features
        else:
            training_features = list(test_df.columns)

        for feature in training_features:
            if feature not in test_df.columns:
                test_df[feature] = 0

        # Keep columns in same order
        test_df = test_df[[col for col in training_features if col in test_df.columns]]

        # Step 5: Scale - use scaler_columns if available to ensure columns order
        if scaler is not None:
            try:
                if scaler_columns:
                    for col in scaler_columns:
                        if col not in test_df.columns:
                            test_df[col] = 0
                    test_df[scaler_columns] = scaler.transform(test_df[scaler_columns])
                else:
                    numeric_cols = test_df.select_dtypes(include=np.number).columns.tolist()
                    test_df[numeric_cols] = scaler.transform(test_df[numeric_cols])
            except Exception as e:
                st.warning(f"Scaler transform failed: {e}. Attempting numeric-only transform.")
                try:
                    numeric_cols = test_df.select_dtypes(include=np.number).columns.tolist()
                    test_df[numeric_cols] = scaler.transform(test_df[numeric_cols])
                except Exception as e2:
                    st.error(f"Scaling failed: {e2}")
                    st.stop()
        else:
            st.warning("No scaler found - predictions may be incorrect due to unmatched feature scales")

        X_new = test_df.copy()

        # Predict and produce confidence
        st.write("### Predictions")
        try:
            pred = best_model.predict(X_new)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

        # Get probabilities or fallbacks
        prob = None
        try:
            if hasattr(best_model, "predict_proba"):
                prob = best_model.predict_proba(X_new)
            elif hasattr(best_model, "decision_function"):
                # convert decision_function to pseudo-probs with sigmoid
                import scipy.special as sc
                df_vals = best_model.decision_function(X_new)
                if df_vals.ndim == 1:
                    prob_pos = sc.expit(df_vals)  # sigmoid
                    prob = np.vstack([1-prob_pos, prob_pos]).T
                else:
                    # multi-dim decision function
                    prob = np.apply_along_axis(lambda x: sc.softmax(x), 1, df_vals)
            else:
                prob = None
        except Exception:
            prob = None

        results = []
        for i, p in enumerate(pred):
            if prob is not None:
                try:
                    # for binary: prob[i][1] is positive class
                    confidence = float(prob[i][int(p)]) if prob.shape[1] > 1 else float(prob[i][0])
                except Exception:
                    confidence = 0.0
            else:
                confidence = 1.0  # no probability available, treat as full confidence

            result_dict = {
                "Sample": i + 1,
                "Model": best_model_name,
                "Prediction": "Attack" if int(p) == 1 else "Normal",
                "Confidence": f"{confidence:.2f}",
            }

            if true_labels is not None:
                result_dict["Correct"] = "✓" if (int(p) == int(true_labels[i])) else "✗"

            results.append(result_dict)

        df_results = pd.DataFrame(results)
        st.dataframe(df_results, use_container_width=True)

        # Stats
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Predictions", len(df_results))
        with col2:
            if true_labels is not None and len(df_results) > 0:
                accuracy = (df_results['Correct'] == '✓').sum() / len(df_results)
                st.metric("Accuracy", f"{accuracy:.4f}")

        # Offer download
        try:
            csv = df_results.to_csv(index=False)
            st.download_button("Download Predictions", csv, "predictions.csv", "text/csv")
        except Exception:
            pass
