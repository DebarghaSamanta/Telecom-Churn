

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import shap
import matplotlib.pyplot as plt
import requests
import json
import os
from typing import Optional
from dotenv import load_dotenv
import os
# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Risk Dashboard",
    page_icon="📡",
    layout="wide"
)
load_dotenv() # Loads variables from .env
api_key = os.getenv('API_KEY')
# ─────────────────────────────────────────────
# LOAD ARTIFACTS  (cached — loaded once per session)
# ─────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    artifacts = {}
    required = ['scaler.pkl', 'cluster_scaler.pkl', 'kmeans_model.pkl',
                 'cluster_names.pkl', 'xgb_model.pkl', 'feature_cols.pkl']
    missing = [f for f in required if not os.path.exists(f)]
    if missing:
        st.error(f"Missing pkl files: {missing}. Run train_pipeline.py first.")
        st.stop()
    artifacts['scaler']         = pickle.load(open('scaler.pkl', 'rb'))
    artifacts['cluster_scaler'] = pickle.load(open('cluster_scaler.pkl', 'rb'))
    artifacts['kmeans']         = pickle.load(open('kmeans_model.pkl', 'rb'))
    artifacts['cluster_names']  = pickle.load(open('cluster_names.pkl', 'rb'))
    artifacts['model']          = pickle.load(open('xgb_model.pkl', 'rb'))
    artifacts['feature_cols']   = pickle.load(open('feature_cols.pkl', 'rb'))
    return artifacts

art = load_artifacts()

# ─────────────────────────────────────────────
# CONSTANTS — encoding maps mirror training exactly
# ─────────────────────────────────────────────
BINARY_MAP = {'Yes': 1, 'No': 0}
GENDER_MAP  = {'Male': 1, 'Female': 0}
YES_NO_NS   = {'Yes': 1, 'No': 0, 'No phone service': 0, 'No internet service': 0}
NUM_COLS    = ['tenure', 'MonthlyCharges', 'TotalCharges']

# ─────────────────────────────────────────────
# INPUT VALIDATION LAYER
# ─────────────────────────────────────────────
def validate_inputs(raw: dict) -> list[str]:
    """
    Returns a list of error strings.  Empty list = all valid.
    Called before any inference so bad data never reaches the model.
    """
    errors = []

    tenure = raw.get('tenure', 0)
    monthly = raw.get('MonthlyCharges', 0)
    total = raw.get('TotalCharges', 0)

    if not (0 <= tenure <= 100):
        errors.append("Tenure must be between 0 and 100 months.")

    if not (0.0 <= monthly <= 500.0):
        errors.append("Monthly Charges must be between $0 and $500.")

    if not (0.0 <= total <= 10000.0):
        errors.append("Total Charges must be between $0 and $10,000.")

    # Logical consistency check
    if tenure == 0 and total > 0:
        errors.append("Total Charges should be 0 if tenure is 0 months.")

    if monthly > 0 and total > 0 and total < monthly:
        errors.append(
            f"Total Charges (${total:.2f}) can't be less than one month's charge (${monthly:.2f})."
        )

    expected_max_total = monthly * tenure * 1.3   # 30% slack for plan changes
    if tenure > 0 and monthly > 0 and total > expected_max_total:
        errors.append(
            f"Total Charges (${total:.2f}) seems unusually high for {tenure} months "
            f"at ${monthly:.2f}/month. Please double-check."
        )

    return errors


# ─────────────────────────────────────────────
# PREPROCESSING FOR INFERENCE
# ─────────────────────────────────────────────
def preprocess_input(raw: dict) -> pd.DataFrame:
    """
    Applies the exact same encoding as training, then:
      1. Scales numerics using the TRAIN-FITTED scaler (no re-fitting)
      2. Assigns a cluster using cluster_scaler + kmeans
      3. Reindexes to feature_cols (fills any unseen dummies with 0)
    Returns a single-row DataFrame ready for model.predict_proba()
    """
    row = {}

    # ── Numerics ──────────────────────────────────────────────────────────
    row['tenure']         = float(raw['tenure'])
    row['MonthlyCharges'] = float(raw['MonthlyCharges'])
    row['TotalCharges']   = float(raw['TotalCharges'])

    # ── Binary encodings ──────────────────────────────────────────────────
    row['gender']          = GENDER_MAP[raw['gender']]
    row['Partner']         = BINARY_MAP[raw['Partner']]
    row['Dependents']      = BINARY_MAP[raw['Dependents']]
    row['PhoneService']    = BINARY_MAP[raw['PhoneService']]
    row['PaperlessBilling']= BINARY_MAP[raw['PaperlessBilling']]
    row['MultipleLines']   = YES_NO_NS[raw['MultipleLines']]
    row['SeniorCitizen']   = int(raw['SeniorCitizen'])

    # ── One-hot: manually mirror get_dummies(drop_first=True) ─────────────
    # InternetService (ref = 'DSL')
    row['InternetService_Fiber optic'] = int(raw['InternetService'] == 'Fiber optic')
    row['InternetService_No']          = int(raw['InternetService'] == 'No')

    # Contract (ref = 'Month-to-month')
    row['Contract_One year']  = int(raw['Contract'] == 'One year')
    row['Contract_Two year']  = int(raw['Contract'] == 'Two year')

    # PaymentMethod (ref = 'Bank transfer (automatic)')
    row['PaymentMethod_Credit card (automatic)'] = int(raw['PaymentMethod'] == 'Credit card (automatic)')
    row['PaymentMethod_Electronic check']        = int(raw['PaymentMethod'] == 'Electronic check')
    row['PaymentMethod_Mailed check']            = int(raw['PaymentMethod'] == 'Mailed check')

    # Service add-ons (ref = 'No')
    for svc in ['OnlineSecurity', 'TechSupport', 'StreamingTV',
                'StreamingMovies', 'OnlineBackup', 'DeviceProtection']:
        row[f'{svc}_No internet service'] = int(raw[svc] == 'No internet service')
        row[f'{svc}_Yes']                 = int(raw[svc] == 'Yes')

    df_row = pd.DataFrame([row])

    # ── Scale numerics using TRAIN-FITTED scaler (scaler.transform, not fit) ─
    # This is the correct pattern:
    #   Training:  scaler.fit_transform(X_train[num_cols])
    #   Inference: scaler.transform(new_data[num_cols])    ← same mean/std
    df_row[NUM_COLS] = art['scaler'].transform(df_row[NUM_COLS])

    # ── Assign cluster ──────────────────────────────────────────────────────
    # Use the cluster_scaler (fitted on full dataset in training) to scale
    # the 3 numeric features, then predict the cluster.
    cluster_input = art['cluster_scaler'].transform(
        [[raw['tenure'], raw['MonthlyCharges'], raw['TotalCharges']]]
    )
    cluster_id   = int(art['kmeans'].predict(cluster_input)[0])
    cluster_name = art['cluster_names'].get(cluster_id, f'Cluster {cluster_id}')
    df_row['cluster'] = cluster_id

    # ── Align to training feature columns ─────────────────────────────────
    # reindex fills any column that exists in training but not in this row
    # with 0 (handles unseen get_dummies combos gracefully)
    df_row = df_row.reindex(columns=art['feature_cols'], fill_value=0)

    return df_row, cluster_id, cluster_name


# ─────────────────────────────────────────────
# SHAP EXPLANATION
# ─────────────────────────────────────────────
@st.cache_resource
def get_explainer():
    return shap.TreeExplainer(art['model'])

def shap_waterfall(df_row: pd.DataFrame):
    explainer = get_explainer()
    shap_exp  = explainer(df_row)          # Explanation object, shape (1, n_features)
    fig, ax   = plt.subplots(figsize=(9, 5))
    shap.plots.waterfall(shap_exp[0], show=False, max_display=12)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# OPTION 1 — LLM ENRICHMENT (Claude API)
# ─────────────────────────────────────────────

def _call_claude(api_key: str, prompt: str, max_tokens: int = 800) -> Optional[str]:
    """Groq API caller (OpenAI-compatible endpoint). Returns raw text or None."""
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",  # ← Groq endpoint
            headers={
                "Authorization": f"Bearer {api_key}",           # ← Groq auth
                "content-type": "application/json"
            },
            json={
                "model": "llama-3.3-70b-versatile",             # ← free Groq model
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}]
            },
            timeout=25
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()  # ← Groq response path
    except requests.exceptions.Timeout:
        st.warning("Groq API timed out.")
        return None
    except requests.exceptions.HTTPError as e:
        st.warning(f"API error {e.response.status_code}. Check your Groq API key.")
        return None
    except Exception as e:
        st.warning(f"API call failed: {e}")
        return None
    
def _parse_json(text: str) -> Optional[dict]:
    """Strip markdown fences and parse JSON safely."""
    if text is None:
        return None
    text = text.strip()
    if text.startswith("```"):
        parts = text.split("```")
        text = parts[1] if len(parts) > 1 else text
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return None


def generate_synthetic_tickets(customer_profile: dict, churn_prob: float,
                                cluster_name: str, api_key: str) -> list[str]:
    """
    NO DATABASE NEEDED — calls Claude to generate 3 realistic support tickets
    based on the customer's actual feature values from the model.

    The tickets are grounded in real signals:
      • Contract type  → month-to-month = more likely to mention leaving
      • Internet type  → Fiber optic = more likely to complain about speed/drops
      • Tenure         → low tenure = onboarding frustration, high = loyalty not rewarded
      • MonthlyCharges → high charges = billing complaints
      • TechSupport    → No = unresolved technical issues
      • OnlineSecurity → No = security concerns
      • MultipleLines  → issues with bundled services

    Returns a list of 3 ticket strings, or 3 generic fallbacks if API fails.
    """

    # Build a human-readable profile for the prompt
    tenure        = customer_profile.get('tenure', 0)
    monthly       = customer_profile.get('MonthlyCharges', 0)
    contract      = customer_profile.get('Contract', 'Month-to-month')
    internet      = customer_profile.get('InternetService', 'DSL')
    tech_support  = customer_profile.get('TechSupport', 'No')
    online_sec    = customer_profile.get('OnlineSecurity', 'No')
    payment       = customer_profile.get('PaymentMethod', 'Electronic check')
    streaming_tv  = customer_profile.get('StreamingTV', 'No')
    paperless     = customer_profile.get('PaperlessBilling', 'No')

    # Derive context hints for the LLM
    tenure_desc = (
        "a brand-new customer (first 3 months)" if tenure <= 3
        else "a short-tenure customer (under 1 year)" if tenure <= 12
        else "a mid-tenure customer (1–3 years)" if tenure <= 36
        else "a long-tenure customer (3+ years)"
    )
    charge_desc = (
        "paying a low monthly rate" if monthly < 40
        else "on a mid-range plan" if monthly < 70
        else "on a high-value plan with high monthly charges"
    )

    prompt = f"""You are a telecom customer support data generator for a machine learning demo.

Generate exactly 3 realistic, distinct customer support ticket texts for a telecom customer 
with these characteristics:

Customer profile:
- Churn risk: {churn_prob:.0%} ({"HIGH" if churn_prob >= 0.7 else "MEDIUM"})
- Segment: {cluster_name}
- Tenure: {tenure} months ({tenure_desc})
- Monthly charges: ${monthly:.0f} ({charge_desc})
- Contract: {contract}
- Internet service: {internet}
- Tech support subscription: {tech_support}
- Online security subscription: {online_sec}
- Streaming TV: {streaming_tv}
- Payment method: {payment}
- Paperless billing: {paperless}

Rules:
- Each ticket must be 2-4 sentences, written in first person as the customer
- Make complaints directly relevant to the profile above
  (e.g. if TechSupport=No → unresolved technical issues; if Contract=Month-to-month → 
   threatening to leave; if MonthlyCharges is high → billing frustration; 
   if InternetService=Fiber optic → speed or reliability complaints)
- Vary the tone: one frustrated, one disappointed, one borderline-cancelling
- Do NOT include customer names, account numbers, or dates
- Respond ONLY with a JSON array of 3 strings, no markdown, no preamble

Example format:
["ticket text 1", "ticket text 2", "ticket text 3"]"""

    raw = _call_claude(api_key, prompt, max_tokens=600)
    parsed = _parse_json(raw)

    if isinstance(parsed, list) and len(parsed) >= 3:
        return [str(t) for t in parsed[:3]]

    # Graceful fallback — generic but profile-aware
    fallbacks = []
    if internet == "Fiber optic":
        fallbacks.append(
            f"I'm paying ${monthly:.0f}/month for fiber and the connection drops almost daily. "
            "This is not what I signed up for."
        )
    else:
        fallbacks.append(
            f"My internet service has been unreliable for weeks. "
            f"At ${monthly:.0f}/month I expect better."
        )

    if contract == "Month-to-month":
        fallbacks.append(
            "I've been patient but nothing is getting resolved. "
            "I'm actively looking at other providers right now."
        )
    else:
        fallbacks.append(
            "I've been a customer for a while and feel like loyalty means nothing here. "
            "The service quality has dropped but my bill keeps going up."
        )

    fallbacks.append(
        "Support keeps telling me someone will call back but nobody ever does. "
        "The issue is still open and I'm very close to cancelling."
    )
    return fallbacks


def llm_enrichment(customer_id: str, churn_prob: float, cluster_name: str,
                   api_key: str, customer_profile: dict) -> Optional[dict]:
    """
    Step 1: Generate 3 realistic support tickets using the customer's feature profile.
    Step 2: Analyse those tickets and return structured retention intelligence.
    Returns a dict with tickets + analysis, or None on failure.
    """

    # ── STEP 1: Get tickets (synthetic or real — same interface) ──────────
    with st.spinner("Generating support ticket history..."):
        tickets = generate_synthetic_tickets(
            customer_profile, churn_prob, cluster_name, api_key
        )

    if not tickets:
        return None

    # ── STEP 2: Analyse tickets for retention intelligence ─────────────────
    ticket_block = "\n\n".join(
        [f"Ticket {i+1}:\n{t}" for i, t in enumerate(tickets)]
    )

    analysis_prompt = f"""You are a customer retention specialist.

Customer context:
- Churn probability: {churn_prob:.1%}
- Segment: {cluster_name}

Last 3 support interactions:
{ticket_block}

Respond ONLY with a valid JSON object, no markdown, no preamble:
{{
  "primary_complaint": "one sentence describing the core issue",
  "emotional_tone": "one of: frustrated | angry | neutral | disappointed | satisfied",
  "unresolved_issues": ["issue 1", "issue 2"],
  "retention_action": "specific actionable step for the retention agent, e.g. 'Offer 20% bill credit for 3 months and escalate technical fault to Tier-2 within 24 hours'",
  "urgency": "one of: high | medium | low",
  "summary": "2-sentence explanation of why this customer is at risk and what will keep them"
}}"""

    with st.spinner("Analysing tickets with Claude..."):
        raw = _call_claude(api_key, analysis_prompt, max_tokens=500)
    result = _parse_json(raw)

    if result is None:
        return None

    # Attach the generated tickets so the UI can display them
    result["_tickets"] = tickets
    return result


# ─────────────────────────────────────────────
# UI HELPERS
# ─────────────────────────────────────────────
def churn_gauge(prob: float):
    color = "#e74c3c" if prob >= 0.7 else "#f39c12" if prob >= 0.4 else "#27ae60"
    label = "High Risk" if prob >= 0.7 else "Medium Risk" if prob >= 0.4 else "Low Risk"
    st.markdown(f"""
    <div style="text-align:center;padding:1.2rem;border-radius:12px;
                border:1px solid {color}33;background:{color}11;">
        <div style="font-size:2.8rem;font-weight:600;color:{color}">{prob:.1%}</div>
        <div style="font-size:1rem;color:{color};font-weight:500">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def urgency_badge(urgency: str):
    colors = {"high": "#e74c3c", "medium": "#f39c12", "low": "#27ae60"}
    c = colors.get(urgency.lower(), "#888")
    return f'<span style="background:{c}22;color:{c};padding:2px 10px;border-radius:4px;font-size:0.8rem;font-weight:600;border:1px solid {c}44">{urgency.upper()}</span>'


# ─────────────────────────────────────────────
# SIDEBAR — SETTINGS
# ─────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")
    enable_enrichment = st.toggle("Enable LLM enrichment", value=True)
    if api_key:
        st.success("🔑 Groq API key loaded", icon="✅")
    else:
        st.error("GROQ_API_KEY not found in .env")
    st.divider()
    st.caption("Pkl artifacts loaded:")
    for name in ['scaler', 'cluster_scaler', 'kmeans', 'cluster_names', 'model', 'feature_cols']:
        st.caption(f"  ✓ {name}")


# ─────────────────────────────────────────────
# MAIN LAYOUT
# ─────────────────────────────────────────────
st.title("📡 Customer Churn Risk Dashboard")
st.caption("Predict churn probability, understand the segment, and get a retention action plan.")

tab_predict = st.tabs(["Single Customer"])[0]

with tab_predict:

    st.subheader("Customer Details")

    # ── Customer ID (for ticket lookup) ───────────────────────────────────
    customer_id = st.text_input("Customer ID", value="C001",
                                 help="Used to fetch support tickets for enrichment")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Account**")
        tenure          = st.number_input("Tenure (months)", 0, 100, 12)
        monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 500.0, 65.0, step=0.5)
        total_charges   = st.number_input("Total Charges ($)", 0.0, 10000.0,
                                          float(tenure * monthly_charges), step=1.0)
        senior_citizen  = st.selectbox("Senior Citizen", [0, 1],
                                        format_func=lambda x: "Yes" if x else "No")
        gender          = st.selectbox("Gender", ["Male", "Female"])
        partner         = st.selectbox("Partner", ["Yes", "No"])
        dependents      = st.selectbox("Dependents", ["Yes", "No"])

    with col2:
        st.markdown("**Services**")
        phone_service   = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines  = st.selectbox("Multiple Lines",
                                        ["Yes", "No", "No phone service"])
        internet        = st.selectbox("Internet Service",
                                        ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security",
                                        ["Yes", "No", "No internet service"])
        online_backup   = st.selectbox("Online Backup",
                                        ["Yes", "No", "No internet service"])
        device_prot     = st.selectbox("Device Protection",
                                        ["Yes", "No", "No internet service"])
        tech_support    = st.selectbox("Tech Support",
                                        ["Yes", "No", "No internet service"])

    with col3:
        st.markdown("**Billing & Contract**")
        streaming_tv    = st.selectbox("Streaming TV",
                                        ["Yes", "No", "No internet service"])
        streaming_movies= st.selectbox("Streaming Movies",
                                        ["Yes", "No", "No internet service"])
        contract        = st.selectbox("Contract",
                                        ["Month-to-month", "One year", "Two year"])
        paperless       = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment         = st.selectbox("Payment Method", [
                            "Electronic check", "Mailed check",
                            "Bank transfer (automatic)", "Credit card (automatic)"])

    st.divider()
    predict_btn = st.button("🔍 Predict Churn Risk", type="primary", use_container_width=True)

    if predict_btn:

        raw_input = {
            'tenure': tenure, 'MonthlyCharges': monthly_charges,
            'TotalCharges': total_charges, 'SeniorCitizen': senior_citizen,
            'gender': gender, 'Partner': partner, 'Dependents': dependents,
            'PhoneService': phone_service, 'MultipleLines': multiple_lines,
            'InternetService': internet, 'OnlineSecurity': online_security,
            'OnlineBackup': online_backup, 'DeviceProtection': device_prot,
            'TechSupport': tech_support, 'StreamingTV': streaming_tv,
            'StreamingMovies': streaming_movies, 'Contract': contract,
            'PaperlessBilling': paperless, 'PaymentMethod': payment,
        }

        # ── INPUT VALIDATION ──────────────────────────────────────────────
        errors = validate_inputs(raw_input)
        if errors:
            for e in errors:
                st.error(f"⚠️ {e}")
            st.stop()

        # ── INFERENCE ─────────────────────────────────────────────────────
        with st.spinner("Running prediction..."):
            try:
                df_row, cluster_id, cluster_name = preprocess_input(raw_input)
                churn_prob = float(art['model'].predict_proba(df_row)[0, 1])
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                st.stop()

        # ── RESULTS ───────────────────────────────────────────────────────
        st.subheader("Prediction Results")
        r1, r2, r3 = st.columns([1, 1, 2])

        with r1:
            churn_gauge(churn_prob)

        with r2:
            st.markdown(f"""
            <div style="padding:1.2rem;border-radius:12px;border:0.5px solid #ddd;height:100%">
                <div style="font-size:0.8rem;color:#888;margin-bottom:4px">Segment</div>
                <div style="font-size:1.1rem;font-weight:500">{cluster_name}</div>
                <div style="font-size:0.8rem;color:#888;margin-top:12px;margin-bottom:4px">Cluster ID</div>
                <div style="font-size:1.1rem;font-weight:500">{cluster_id}</div>
            </div>
            """, unsafe_allow_html=True)

        with r3:
            st.markdown("**Top feature contributions (SHAP)**")
            try:
                fig = shap_waterfall(df_row)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            except Exception as e:
                st.warning(f"SHAP plot failed: {e}")

        # ── LLM ENRICHMENT ────────────────────────────────────────────────
        if churn_prob >= 0.4 and enable_enrichment:
            st.divider()
            st.subheader("🧠 Support Ticket Analysis")

            if not api_key:
                st.error("GROQ_API_KEY not found in .env file.")
            else:
                # Spinners are now inside llm_enrichment itself (two-step)
                result = llm_enrichment(
                    customer_id, churn_prob, cluster_name, api_key,
                    customer_profile=raw_input
                )

                if result:
                    e1, e2 = st.columns(2)

                    with e1:
                        st.markdown("**Primary Complaint**")
                        st.info(result.get("primary_complaint", "—"))

                        st.markdown("**Emotional Tone**")
                        tone_map = {
                            "angry": "🔴", "frustrated": "🟠",
                            "disappointed": "🟡", "neutral": "⚪", "satisfied": "🟢"
                        }
                        tone = result.get("emotional_tone", "neutral").lower()
                        st.write(f"{tone_map.get(tone, '⚪')} {tone.capitalize()}")

                        st.markdown("**Urgency**")
                        st.markdown(urgency_badge(result.get("urgency", "medium")),
                                    unsafe_allow_html=True)

                    with e2:
                        st.markdown("**Unresolved Issues**")
                        for issue in result.get("unresolved_issues", []):
                            st.markdown(f"- {issue}")

                        st.markdown("**Recommended Retention Action**")
                        st.success(result.get("retention_action", "—"))

                    st.markdown("**Risk Summary**")
                    st.caption(result.get("summary", ""))

                    # Show generated tickets — pulled from result["_tickets"]
                    with st.expander("View generated support tickets"):
                        st.caption("These tickets were synthesised by Claude based on this customer's feature profile.")
                        for i, t in enumerate(result.get("_tickets", []), 1):
                            st.markdown(f"**Ticket {i}**")
                            st.text(t)
                            st.divider()

        elif churn_prob < 0.4:
            st.success("✅ Low churn risk — no enrichment needed.")