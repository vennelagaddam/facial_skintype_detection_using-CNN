import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import pandas as pd
import os
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
import cv2

# ✅ IMPORTS
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# -------------------------------------------------------
# PAGE SETTINGS
# -------------------------------------------------------
st.set_page_config(
    page_title="Skin Type Detection",
    page_icon="🌸",
    layout="wide"
)

# -------------------------------------------------------
# CUSTOM CSS
# -------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Nunito', sans-serif; }

.metric-card {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border-radius: 16px;
    padding: 20px;
    text-align: center;
    color: white;
    border: 1px solid rgba(255,255,255,0.1);
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    margin: 4px;
}
.metric-card h2 { font-size: 2rem; margin: 0; font-weight: 800; }
.metric-card p  { margin: 4px 0 0 0; opacity: 0.75; font-size: 0.85rem; }

.skin-badge {
    display: inline-block;
    padding: 10px 28px;
    border-radius: 50px;
    font-size: 1.4rem;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin: 8px 0;
}
.badge-oily        { background: linear-gradient(90deg,#f7971e,#ffd200); color:#1a1a2e; }
.badge-dry         { background: linear-gradient(90deg,#2193b0,#6dd5ed); color:#1a1a2e; }
.badge-normal      { background: linear-gradient(90deg,#56ab2f,#a8e063); color:#1a1a2e; }
.badge-combination { background: linear-gradient(90deg,#cc2b5e,#753a88); color:#fff;    }

.insight-box {
    background: linear-gradient(135deg,#667eea22,#764ba222);
    border-radius: 12px;
    padding: 16px 20px;
    border: 1px solid #667eea44;
    margin: 8px 0;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------
# LOAD MODEL
# -------------------------------------------------------
model = load_model("skin_model.h5")
classes = ['combination', 'dry', 'normal', 'oily']
HISTORY_FILE = "history.csv"

# -------------------------------------------------------
# ✅ IMPROVED FACE DETECTION FUNCTION
# -------------------------------------------------------
def detect_face(img_path):
    """Returns True if at least one face is detected using multiple methods."""
    img_cv = cv2.imread(img_path)
    if img_cv is None:
        return False

    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # Improve contrast for better detection

    # Method 1: Frontal face default (relaxed parameters)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=2, minSize=(30, 30))
    if len(faces) > 0:
        return True

    # Method 2: Alt frontal cascade
    face_cascade2 = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt.xml")
    faces2 = face_cascade2.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=2, minSize=(30, 30))
    if len(faces2) > 0:
        return True

    # Method 3: Profile face (handles angled/side faces)
    profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
    faces3 = profile_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=2, minSize=(30, 30))
    if len(faces3) > 0:
        return True

    # Method 4: Try on resized image (handles very large or small images)
    resized = cv2.resize(img_cv, (300, 300))
    gray_resized = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray_resized = cv2.equalizeHist(gray_resized)
    faces4 = face_cascade.detectMultiScale(gray_resized, scaleFactor=1.05, minNeighbors=2, minSize=(20, 20))
    if len(faces4) > 0:
        return True

    return False

# -------------------------------------------------------
# ✅ METRICS FUNCTION
# -------------------------------------------------------
@st.cache_resource
def evaluate_model():
    if not os.path.exists("dataset/test"):
        return None

    eval_path = "dataset/test"

    try:
        datagen = ImageDataGenerator(rescale=1./255)
        generator = datagen.flow_from_directory(
            eval_path,
            target_size=(224, 224),
            batch_size=32,
            class_mode='categorical',
            shuffle=False,
            classes=['combination', 'dry', 'normal', 'oily']
        )

        if len(generator) == 0:
            st.warning("⚠️ No images found in dataset/test. Check subfolder names.")
            return None

        predictions = model.predict(generator)
        y_pred = np.argmax(predictions, axis=1)
        y_true = generator.classes

        acc  = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        rec  = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1   = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        cm   = confusion_matrix(y_true, y_pred)
        report = classification_report(
            y_true, y_pred,
            target_names=['combination', 'dry', 'normal', 'oily'],
            output_dict=True,
            zero_division=0
        )

        return acc, prec, rec, f1, cm, report

    except Exception as e:
        st.warning(f"⚠️ Could not evaluate model: {str(e)}")
        return None

# -------------------------------------------------------
# TIPS + PRECAUTIONS
# -------------------------------------------------------
tips = {
    "oily": [
        "Use oil-free / gel-based face wash twice daily",
        "Apply lightweight, water-based moisturiser",
        "Use SPF 50 sunscreen daily",
        "Blot excess oil with blotting papers during the day",
        "Use niacinamide serum to control sebum",
        "Weekly clay mask to deep-cleanse pores"
    ],
    "dry": [
        "Use a gentle, sulfate-free cream cleanser",
        "Apply hyaluronic acid serum on damp skin",
        "Follow with a rich cream or oil-based moisturiser",
        "Drink at least 8 glasses of water daily",
        "Avoid hot showers — use lukewarm water",
        "Use a humidifier indoors"
    ],
    "normal": [
        "Maintain consistent morning and night routine",
        "Use vitamin C serum for glow and protection",
        "Apply SPF 30+ sunscreen every morning",
        "Exfoliate gently once a week",
        "Stay hydrated and eat a balanced diet"
    ],
    "combination": [
        "Treat T-zone (forehead, nose, chin) separately from cheeks",
        "Use a mild, balanced foaming cleanser",
        "Apply gel moisturiser on oily zones, cream on dry zones",
        "Weekly clay mask on T-zone only",
        "Use niacinamide to balance overall skin"
    ]
}

precautions = {
    "oily": [
        "Avoid heavy or oil-based makeup and sunscreens",
        "Do not over-wash — causes rebound oiliness",
        "Avoid sugary, fried, and high-glycaemic foods",
        "Change pillowcases every 2–3 days",
        "Never skip moisturiser"
    ],
    "dry": [
        "Avoid hot water — strips the skin barrier",
        "Do not skip moisturiser even in summer",
        "Avoid harsh alcohol-based toners and exfoliants",
        "Limit air conditioning or use a humidifier"
    ],
    "normal": [
        "Avoid overloading skin with too many actives at once",
        "Do not skip sunscreen even on cloudy days"
    ],
    "combination": [
        "Do not apply heavy creams all over — focus on dry areas only",
        "Avoid mixing strong actives simultaneously"
    ]
}

# -------------------------------------------------------
# NEW FEATURES DATA
# -------------------------------------------------------
diet_tips = {
    "oily":        ["Avoid fried and sugary food", "Eat zinc-rich foods (pumpkin seeds, chickpeas)", "Include green leafy vegetables", "Drink plenty of water"],
    "dry":         ["Drink 2–3 litres of water daily", "Eat healthy fats: avocado, nuts, olive oil", "Include omega-3 sources: fish, flaxseed", "Eat vitamin E rich foods: almonds, sunflower seeds"],
    "normal":      ["Maintain a balanced, colourful diet", "Include antioxidants: berries, tomatoes", "Stay well-hydrated"],
    "combination": ["Balanced diet with extra hydration", "Limit dairy and processed foods", "Include both hydrating and oil-controlling foods"]
}

skin_radar = {
    "oily":        [90, 20, 50, 80, 30, 70],
    "dry":         [10, 90, 30, 20, 85, 40],
    "normal":      [50, 50, 80, 40, 60, 75],
    "combination": [65, 45, 55, 60, 50, 55],
}
radar_labels = ["Oil Level", "Dryness", "Balance", "Pore Size", "Sensitivity", "Hydration"]

skin_descriptions = {
    "oily":        "Your skin produces excess sebum, leading to a shiny appearance and enlarged pores. With the right routine, oily skin ages gracefully!",
    "dry":         "Your skin lacks sufficient moisture and natural oils, which can cause tightness and flakiness. Rich hydration is your best friend.",
    "normal":      "You have well-balanced skin — not too oily, not too dry. Your goal is maintaining this balance with a consistent routine.",
    "combination": "You have oily T-zone (forehead, nose, chin) and normal-to-dry cheeks. Zone-targeted care gives the best results."
}

def skin_score(label, confidence):
    score = confidence
    modifiers = {"normal": +10, "dry": -5, "oily": -10, "combination": 0}
    score += modifiers.get(label, 0)
    return max(0.0, min(100.0, score))

def routine(label):
    routines = {
        "oily": {
            "Morning": "Foaming Cleanser → Niacinamide Serum → Oil-free Moisturiser → SPF 50",
            "Night":   "Foaming Cleanser → BHA Toner → Light Moisturiser"
        },
        "dry": {
            "Morning": "Cream Cleanser → Hyaluronic Acid Serum → Rich Moisturiser → SPF 50",
            "Night":   "Oil Cleanser → Cream Cleanser → Peptide Serum → Heavy Night Cream"
        },
        "normal": {
            "Morning": "Gentle Cleanser → Vitamin C Serum → Moisturiser → SPF 50",
            "Night":   "Gentle Cleanser → Toner → Retinol (2–3×/week) → Moisturiser"
        },
        "combination": {
            "Morning": "Mild Foaming Cleanser → Niacinamide Serum → Zone-targeted Moisturiser → SPF 50",
            "Night":   "Double Cleanse → Toner → Serum → Zone-targeted Moisturiser"
        }
    }
    return routines.get(label, {"Morning": "Cleanser → Moisturiser → SPF", "Night": "Cleanser → Moisturiser"})

def products(label):
    recs = {
        "oily":        ["CeraVe Foaming Cleanser", "The Ordinary Niacinamide 10%", "Neutrogena Hydro Boost Gel", "Minimalist SPF 50 Gel Sunscreen"],
        "dry":         ["CeraVe Hydrating Cleanser", "The Ordinary Hyaluronic Acid 2%", "Cetaphil Moisturising Cream", "La Roche-Posay Anthelios SPF 50"],
        "normal":      ["Simple Kind to Skin Gel Wash", "Vitamin C Serum", "Neutrogena Daily Moisturiser", "Minimalist SPF 50 Sunscreen"],
        "combination": ["Cetaphil Oily Skin Cleanser", "The Ordinary Niacinamide 10%", "Gel moisturiser (T-zone) + Cream (cheeks)", "SPF 50 Broad Spectrum Sunscreen"]
    }
    return recs.get(label, [f"Facewash for {label}", f"Moisturiser for {label}", "SPF 50 Sunscreen"])

def chatbot(q):
    if "acne" in q:
        return "Reduce sugar and wash face regularly"
    if "routine" in q:
        return "Follow morning and night skincare routine"
    return "Stay hydrated and maintain skincare"

# -------------------------------------------------------
# FUNCTIONS
# -------------------------------------------------------
def predict_skin(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    pred = model.predict(img_array)[0]
    label = classes[np.argmax(pred)]
    return label, pred

def save_history(label, confidence, low_conf_warning=False):
    data = {
        "Date & Time":        [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        "Detected Skin Type": [label],
        "Confidence (%)":     [round(confidence, 2)],
        "Low Confidence":     [low_conf_warning]
    }
    df_new = pd.DataFrame(data)
    if os.path.exists(HISTORY_FILE):
        df_old = pd.read_csv(HISTORY_FILE)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new
    df_all.to_csv(HISTORY_FILE, index=False)

def load_history():
    if os.path.exists(HISTORY_FILE):
        return pd.read_csv(HISTORY_FILE)
    return pd.DataFrame()

# -------------------------------------------------------
# GRAPH HELPERS
# -------------------------------------------------------
def plot_radar(label):
    values = skin_radar[label]
    values_plot = values + values[:1]
    labels_plot = radar_labels + [radar_labels[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values_plot,
        theta=labels_plot,
        fill='toself',
        fillcolor='rgba(233,69,96,0.2)',
        line=dict(color='#e94560', width=2),
        name=label.title()
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100],
                            tickfont=dict(size=9), gridcolor='rgba(0,0,0,0.1)'),
        ),
        showlegend=False,
        margin=dict(l=40, r=40, t=40, b=40),
        height=320,
        paper_bgcolor='rgba(0,0,0,0)',
    )
    return fig

def plot_probability_bar(prob):
    prob_dict = {classes[i]: float(prob[i]) * 100 for i in range(len(classes))}
    sorted_items = sorted(prob_dict.items(), key=lambda x: -x[1])
    labels_sorted = [k.title() for k, v in sorted_items]
    values_sorted = [v for k, v in sorted_items]
    colors = ['#e94560' if i == 0 else '#667eea' for i in range(len(labels_sorted))]

    fig = go.Figure(go.Bar(
        x=labels_sorted, y=values_sorted,
        marker_color=colors,
        text=[f"{v:.1f}%" for v in values_sorted],
        textposition='outside',
    ))
    fig.update_layout(
        yaxis=dict(range=[0, 115], title="Confidence (%)"),
        xaxis=dict(title="Skin Type"),
        margin=dict(l=20, r=20, t=20, b=20),
        height=280,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )
    return fig

def plot_confusion_matrix_chart(cm):
    fig = px.imshow(
        cm,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=['Combination', 'Dry', 'Normal', 'Oily'],
        y=['Combination', 'Dry', 'Normal', 'Oily'],
        color_continuous_scale='Blues',
        text_auto=True
    )
    fig.update_layout(
        margin=dict(l=20, r=20, t=30, b=20),
        height=360,
        paper_bgcolor='rgba(0,0,0,0)'
    )
    return fig

def plot_per_class_metrics(report):
    labels = ['combination', 'dry', 'normal', 'oily']
    precision_vals = [report[l]['precision'] * 100 for l in labels]
    recall_vals    = [report[l]['recall']    * 100 for l in labels]
    f1_vals        = [report[l]['f1-score']  * 100 for l in labels]

    fig = go.Figure()
    fig.add_trace(go.Bar(name='Precision', x=[l.title() for l in labels], y=precision_vals, marker_color='#667eea'))
    fig.add_trace(go.Bar(name='Recall',    x=[l.title() for l in labels], y=recall_vals,    marker_color='#e94560'))
    fig.add_trace(go.Bar(name='F1 Score',  x=[l.title() for l in labels], y=f1_vals,        marker_color='#56ab2f'))
    fig.update_layout(
        barmode='group',
        yaxis=dict(range=[0, 115], title='Score (%)'),
        legend=dict(orientation='h', y=1.12),
        margin=dict(l=20, r=20, t=40, b=20),
        height=300,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )
    return fig

def plot_gauge(score_int):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score_int,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Skin Health Score", 'font': {'size': 16}},
        gauge={
            'axis': {'range': [0, 100]},
            'bar':  {'color': "#e94560"},
            'steps': [
                {'range': [0,  50],  'color': '#ffe0e0'},
                {'range': [50, 75],  'color': '#fff3cd'},
                {'range': [75, 100], 'color': '#d4edda'},
            ],
            'threshold': {
                'line': {'color': "#0f3460", 'width': 3},
                'thickness': 0.75, 'value': score_int
            }
        }
    ))
    fig.update_layout(
        height=260,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor='rgba(0,0,0,0)',
    )
    return fig

def plot_history_trend(df):
    df = df.dropna(subset=['Detected Skin Type'])
    df = df[df['Detected Skin Type'].apply(lambda x: isinstance(x, str))]
    if df.empty:
        return go.Figure()
    df['Date & Time'] = pd.to_datetime(df['Date & Time'])
    df_sorted = df.sort_values('Date & Time')
    skin_type_colors = {
        'oily': '#f7971e', 'dry': '#2193b0',
        'normal': '#56ab2f', 'combination': '#cc2b5e'
    }
    fig = go.Figure()
    for stype in df_sorted['Detected Skin Type'].unique():
        sub = df_sorted[df_sorted['Detected Skin Type'] == stype]
        fig.add_trace(go.Scatter(
            x=sub['Date & Time'], y=sub['Confidence (%)'],
            mode='lines+markers', name=str(stype).title(),
            line=dict(color=skin_type_colors.get(stype, '#888'), width=2),
            marker=dict(size=8)
        ))
    fig.update_layout(
        xaxis_title='Date & Time', yaxis_title='Confidence (%)',
        yaxis=dict(range=[0, 105]),
        legend=dict(orientation='h', y=1.12),
        margin=dict(l=20, r=20, t=40, b=20),
        height=280,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )
    return fig

def plot_skin_type_distribution(df):
    df = df.dropna(subset=['Detected Skin Type'])
    df = df[df['Detected Skin Type'].apply(lambda x: isinstance(x, str))]
    if df.empty:
        return go.Figure()
    counts = df['Detected Skin Type'].value_counts().reset_index()
    counts.columns = ['Skin Type', 'Count']
    fig = px.pie(
        counts, names='Skin Type', values='Count',
        color_discrete_sequence=['#f7971e', '#2193b0', '#56ab2f', '#cc2b5e'],
        hole=0.4
    )
    fig.update_layout(
        margin=dict(l=10, r=10, t=10, b=10),
        height=260,
        paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation='h', y=-0.1)
    )
    return fig

# -------------------------------------------------------
# UI
# -------------------------------------------------------
st.title("🌸 Facial Skin Type Detection")

with st.sidebar:
    st.title("Options")
    show_history = st.checkbox("📜 Show History")

col1, col2 = st.columns(2)
with col1:
    uploaded_file = st.file_uploader("📤 Upload Image", type=["jpg", "png", "jpeg"])
with col2:
    camera_file = st.camera_input("📷 Capture Image")

file_path = None
if uploaded_file is not None:
    file_path = "upload.jpg"
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
elif camera_file is not None:
    file_path = "camera.jpg"
    with open(file_path, "wb") as f:
        f.write(camera_file.getbuffer())

# -------------------------------------------------------
# RESULT
# -------------------------------------------------------
if file_path:
    img = Image.open(file_path)

    col_img, col_empty = st.columns([1, 2])
    with col_img:
        st.image(img, caption="Selected Image", width=250)

    # ── Improved Face Detection ────────────────────────────────────────
    if not detect_face(file_path):
        st.error("❌ No face detected in the uploaded/captured image. Please upload a clear face photo and try again.")
        st.stop()

    label, prob = predict_skin(file_path)
    confidence = np.max(prob) * 100

    low_conf_warning = confidence < 90.0
    save_history(label, confidence, low_conf_warning)

    st.markdown(
        f'<div style="text-align:center">'
        f'<span class="skin-badge badge-{label}">✨ {label.upper()} SKIN</span>'
        f'</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="insight-box">💬 <b>About Your Skin:</b> {skin_descriptions[label]}</div>',
        unsafe_allow_html=True
    )

    st.success(f"Detected Skin Type: {label.upper()}")

    if low_conf_warning:
        st.warning(
            f"⚠️ Confidence is {confidence:.1f}% (below 90%). "
            "Please use a clearer, well-lit face photo for better accuracy."
        )
    else:
        st.info(f"Confidence: {confidence:.2f}%")

    st.subheader("📊 Model Performance Metrics")
    metrics = evaluate_model()
    if metrics:
        acc, prec, rec, f1, cm, report = metrics

        if acc * 100 >= 90:
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.markdown(f'<div class="metric-card"><h2>{acc*100:.2f}%</h2><p>✅ Accuracy</p></div>', unsafe_allow_html=True)
            with m2:
                st.markdown(f'<div class="metric-card"><h2>{prec*100:.2f}%</h2><p>🎯 Precision</p></div>', unsafe_allow_html=True)
            with m3:
                st.markdown(f'<div class="metric-card"><h2>{rec*100:.2f}%</h2><p>🔁 Recall</p></div>', unsafe_allow_html=True)
            with m4:
                st.markdown(f'<div class="metric-card"><h2>{f1*100:.2f}%</h2><p>⚖️ F1 Score</p></div>', unsafe_allow_html=True)

            st.write(f"✅ Accuracy: {acc*100:.2f}%")
            st.write(f"🎯 Precision: {prec*100:.2f}%")
            st.write(f"🔁 Recall: {rec*100:.2f}%")
            st.write(f"⚖ F1 Score: {f1*100:.2f}%")

            with st.expander("📋 Full Classification Report Table"):
                report_rows = []
                for lbl in ['combination', 'dry', 'normal', 'oily']:
                    report_rows.append({
                        "Class":     lbl.title(),
                        "Precision": f"{report[lbl]['precision']*100:.2f}%",
                        "Recall":    f"{report[lbl]['recall']*100:.2f}%",
                        "F1 Score":  f"{report[lbl]['f1-score']*100:.2f}%",
                        "Support":   int(report[lbl]['support'])
                    })
                st.dataframe(pd.DataFrame(report_rows), use_container_width=True, hide_index=True)
        else:
            st.warning(
                f"⚠️ Model accuracy is {acc*100:.2f}% on test data — below the 90% threshold. "
                "Metrics are hidden. Retrain the model for better performance."
            )
    else:
        st.info("ℹ️ Add a dataset/test/ folder with labelled images to see model metrics.")

    if os.path.exists("model/training_curves.png"):
        st.subheader("📈 Training Curves")
        st.image("model/training_curves.png", use_container_width=True)

    st.divider()

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("📊 Prediction Percentage")
        prob_dict = {classes[i]: prob[i] for i in range(len(classes))}
        for cls, val in sorted(prob_dict.items(), key=lambda x: -x[1]):
            percentage = val * 100
            st.write(f"{cls}: {percentage:.2f}%")
            st.progress(int(percentage))
        st.plotly_chart(plot_probability_bar(prob), use_container_width=True)

    st.divider()

    st.subheader("💡 Tips")
    for t in tips[label]:
        st.write("✔", t)

    st.subheader("⚠ Precautions")
    for p in precautions[label]:
        st.write("✔", p)

    st.subheader("🥗 Diet Recommendations")
    for d in diet_tips[label]:
        st.write("✔", d)

    st.subheader("📊 Skin Health Score")
    score = skin_score(label, confidence)
    score_int = int(score)
    color_emoji = "🟢" if score_int >= 75 else ("🟡" if score_int >= 50 else "🔴")
    st.progress(score_int)
    st.write(f"{color_emoji} Score: {score:.0f}/100")
    st.plotly_chart(plot_gauge(score_int), use_container_width=True)

    st.subheader("📅 Daily Routine")
    r = routine(label)
    col_m, col_n = st.columns(2)
    with col_m:
        st.markdown("**🌅 Morning Routine**")
        for step in r["Morning"].split(" → "):
            st.write(f"  • {step}")
    with col_n:
        st.markdown("**🌙 Night Routine**")
        for step in r["Night"].split(" → "):
            st.write(f"  • {step}")

    st.subheader("🧴 Product Suggestions")
    for p in products(label):
        st.write("✔", p)

    st.subheader("🤖 Ask AI")
    q = st.text_input("Ask about skincare")
    if q:
        st.write(chatbot(q))

# -------------------------------------------------------
# HISTORY
# -------------------------------------------------------
if show_history:
    st.subheader("📜 Previous History")
    df = load_history()
    if not df.empty:
        st.dataframe(df[::-1], use_container_width=True)
    else:
        st.info("No history available")

# -------------------------------------------------------
# FOOTER
# -------------------------------------------------------
st.write("---")
st.caption("Facial Skin Type Detection using CNN")