"""Streamlit research-to-prototype demo: Skill-Based Job Role Predictor.

Run locally: streamlit run app.py
Run without local Python: deploy this directory on Streamlit Community Cloud.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from model_runtime import (
    METADATA,
    WEIGHTS,
    predict_roles,
    read_paper_evidence,
    train_or_load,
)


st.set_page_config(
    page_title='Skill-Based Job Role Predictor',
    page_icon='??',
    layout='wide',
    initial_sidebar_state='expanded',
)

st.markdown("""
<style>
.block-container { max-width: 1140px; padding-top: 1.9rem; }
.hero-label {font-size:.77rem;font-weight:800;letter-spacing:.14em;color:#5269bf;}
.hero-head {font-size:2.45rem;line-height:1.14;font-weight:770;letter-spacing:-.035em;color:#132344;margin:.35rem 0 .7rem;}
.hero-sub {font-size:1.02rem;color:#53617a;line-height:1.65;max-width:690px;margin-bottom:1.1rem;}
.small-muted {color:#61728f;font-size:.86rem;line-height:1.5;}
.role-result {font-size:2.1rem;font-weight:750;color:#132344;letter-spacing:-.035em;}
[data-testid="stMetricValue"] {font-size:1.52rem;}
</style>
""", unsafe_allow_html=True)

EXAMPLES = {
    'Custom skills': None,
    'Data analyst - Python / SQL / Power BI': 'Python, SQL, Pandas, Excel, Power BI, Tableau',
    'Backend developer - Python / APIs / databases': 'Python, Django, PostgreSQL, REST API, Docker, Git',
    'Frontend developer - JS / React / CSS': 'JavaScript, TypeScript, React, HTML, CSS, Redux',
    'Cybersecurity - SIEM / networks / Linux': 'SIEM, SOC monitoring, network security, Linux, intrusion detection, incident response',
    'Data scientist / ML - Python / modeling': 'Python, Scikit-learn, Pandas, Machine Learning, TensorFlow, Statistics',
    'DevOps / cloud - AWS / Kubernetes / CI/CD': 'AWS, Kubernetes, Docker, Terraform, CI/CD, Linux',
}


@st.cache_resource(show_spinner=False)
def get_model():
    # The joblib file is produced locally by train_or_load(), never downloaded.
    return train_or_load()


def choose_example():
    name = st.session_state.get('example_choice', 'Custom skills')
    sample = EXAMPLES.get(name)
    if sample:
        st.session_state['typed_skills'] = sample


@st.cache_data

def measured_metrics():
    return read_paper_evidence()


report = measured_metrics()

with st.sidebar:
    st.markdown('## ?? Role Predictor')
    st.caption('Mini-R&D prototype � Assignments 10-11  Assignment 14')
    st.divider()
    st.markdown('**Model status**')
    if WEIGHTS.exists() and METADATA.exists():
        st.success('Locally trained model file found')
    else:
        st.info('Not initialized. Your first prediction will download the pinned dataset and train the model.')
    if st.button('Initialize / load model', use_container_width=True):
        try:
            with st.spinner('Downloading verified data and fitting the research models...'):
                _, details = get_model()
            st.success(f"Ready: {details['training_rows']:,} labeled postings")
        except Exception as exc:
            st.error(f'Model preparation failed: {exc}')
            st.caption('This requires Internet access on first launch. Check your connection, or use train_model.py.')
    st.divider()
    st.markdown('**Measured research evidence**')
    st.caption('Seven employer-grouped folds, seed 42. These are out-of-fold validation scores, not training scores.')
    m1, m2 = st.columns(2)
    m1.metric('Accuracy', f"{report['primary']['raw']['accuracy']:.1%}")
    m2.metric('Macro-F1', f"{report['primary']['raw']['macro_f1']:.1%}")
    st.caption(f"{report['final_rows']:,} postings � {report['employer_groups']:,} employers � 6 role families")
    with st.expander('Research methodology and evidence'):
        st.write('**Model:** TF-IDF word + word-pair features, balanced Logistic Regression.')
        st.write('**Data:** Tech Jobs Index; publicly available job postings, fixed revision and SHA-256 checksums.')
        st.write('**Comparison:** raw versus normalized skills (20 alias groups).')
        st.write('**Validation:** 7-fold employer-grouped evaluation, repeated for three seeds.')
        st.caption('This deployed model is refitted on all 1,539 labeled examples. The displayed validation statistics were measured separately on held-out folds.')
        st.link_button('Source dataset', 'https://huggingface.co/datasets/srish327/tech-jobs-index', use_container_width=True)

st.markdown('<div class="hero-label">RESEARCH  PROTOTYPE</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-head">Find an IT role from your skills.</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Enter technologies you know. A trained TF-IDF + Logistic Regression classifier maps your skill list to one of six IT job families - with alternative predictions and an explanation of matched features.</div>', unsafe_allow_html=True)

left, right = st.columns([1.22, 0.78], gap='large')

with left:
    st.subheader('01 � Enter your technical skills')
    if 'typed_skills' not in st.session_state:
        st.session_state.typed_skills = EXAMPLES['Data analyst - Python / SQL / Power BI']
    st.selectbox(
        'Try a prepared input',
        options=list(EXAMPLES),
        key='example_choice',
        on_change=choose_example,
    )
    with st.form('predict_form', clear_on_submit=False):
        st.text_area(
            'Skills (comma-separated or one per line)',
            key='typed_skills', height=148,
            help='The model uses technical skills only. No resume, personal data, or job title is required.',
        )
        model_label = st.radio(
            'Skill representation',
            options=['raw', 'normalized'],
            index=0,
            format_func=lambda x: 'Raw skills (best research macro-F1)' if x == 'raw' else 'Normalized skills (alias dictionary)',
            horizontal=True,
        )
        submitted = st.form_submit_button('Predict job roles', type='primary', use_container_width=True)
    st.markdown('<div class="small-muted">Examples are illustrative skill inputs, not guaranteed outputs. Predictions come from the actual trained model, not predefined rules.</div>', unsafe_allow_html=True)

with right:
    st.subheader('How it works')
    st.markdown('**1. Input** - a list of skills supplied by the user.')
    st.markdown('**2. Preprocess** - clean text and optionally standardize skill aliases.')
    st.markdown('**3. TF-IDF** - convert word and adjacent-word features into numerical vectors.')
    st.markdown('**4. Classifier** - balanced multinomial Logistic Regression predicts six roles.')
    st.markdown('**5. Output** - top role, alternative scores, and influential matched features.')
    st.info('A predicted role describes similarity to patterns in job postings. It is not an assessment of your ability or a guarantee of career suitability.', icon='??')

if submitted:
    try:
        with st.spinner('Loading the trained model and predicting from your skills...'):
            models, metadata = get_model()
            prediction = predict_roles(models, st.session_state.typed_skills, model_label)
        st.session_state['latest_prediction'] = prediction
        st.session_state['latest_metadata'] = metadata
        st.session_state['latest_input'] = st.session_state.typed_skills
    except ValueError as exc:
        st.session_state.pop('latest_prediction', None)
        st.warning(str(exc))
    except Exception as exc:
        st.session_state.pop('latest_prediction', None)
        st.error('Could not download/train/load the model in this environment.')
        st.code(str(exc))
        st.info('On first launch, Internet access is required to download the source dataset. No simulated prediction is substituted.')

if 'latest_prediction' in st.session_state:
    res = st.session_state['latest_prediction']
    st.divider()
    st.code(st.session_state['latest_input'], language=None)
    st.markdown('### 02 � Prediction result')
    a, b = st.columns([1, 1], gap='large')
    with a:
        st.caption('TOP PREDICTED JOB FAMILY')
        st.markdown(f'<div class="role-result">{res["role"]}</div>', unsafe_allow_html=True)
        st.metric('Relative model score (not a calibrated probability)', f"{res['ranking'][0][1]:.1%}")
        st.caption(f"Input skills accepted: {len(res['parsed_skills'])} � Matched TF-IDF features: {res['matched_features']}")
        if res['matched_features'] < 3:
            st.warning('Very few input features were present in training data. Interpret this output cautiously.')
    with b:
        st.markdown('**Alternative roles**')
        for name, score in res['ranking'][1:]:
            st.text(f'{name} � {score:.1%}')
            st.progress(max(0., min(1., score)))
    with st.expander('Why this prediction? Inspect learned features', expanded=True):
        if res['feature_contributions']:
            st.caption('Top matching word/word-pair features with positive contribution to the predicted class. They explain model behavior, not personal suitability.')
            table = pd.DataFrame(res['feature_contributions'], columns=['Matching feature', 'Contribution'])
            st.dataframe(table, hide_index=True, use_container_width=True)
        else:
            st.write('No positive feature contributions for this predicted class.')
        st.caption('After preprocessing: ' + ', '.join(res['parsed_skills']))
    payload = {
        'input_skills': list(res['input_skills']),
        'preprocessed_skills': list(res['parsed_skills']),
        'model': res['model'],
        'predicted_role': res['role'],
        'relative_scores_not_calibrated': res['ranking'],
        'matched_features': res['matched_features'],
        'feature_contributions': res['feature_contributions'],
        'source_revision': report['dataset_revision'],
    }
    st.download_button('Download prediction as JSON',
                       data=json.dumps(payload, indent=2),
                       file_name='skill_role_prediction.json',
                       mime='application/json')

st.divider()
st.markdown('### 03 � What our paper actually evaluated')
st.write('The paper measured performance on withheld employers. This app demonstrates inference using the same feature engineering and classifier refitted on the entire cleaned dataset. It does not establish that the predicted role is a good personal career choice.')
exp1, exp2, exp3 = st.columns(3)
exp1.metric('Raw accuracy', f"{report['primary']['raw']['accuracy']:.2%}")
exp2.metric('Raw macro-F1', f"{report['primary']['raw']['macro_f1']:.2%}")
exp3.metric('Normalized macro-F1', f"{report['primary']['normalized']['macro_f1']:.2%}")
with st.expander('Measured confusion matrix from the research'):
    st.image(str(Path(__file__).parent / 'evidence' / 'confusion_matrix.png'),
             caption='Measured out-of-fold confusion matrix; raw model, primary seed 42.',
             use_column_width=True)
st.caption('Source and method: verified SHA-256 downloads of pinned Tech Jobs Index artifacts; TF-IDF + Logistic Regression; six title-derived role families. Open-source educational research demo.')
