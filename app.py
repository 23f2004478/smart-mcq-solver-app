"""
Smart MCQ Solver -- Streamlit Demo Application
================================================
DeBERTa-v3 + RoBERTa Weighted Ensemble for Multiple-Choice QA

This app demonstrates the fine-tuned ensemble pipeline from the
DL & GenAI Project (BSDA2001P). Users can input an MCQ question
with 5 options and receive top-3 ranked predictions.

Usage:
    streamlit run app.py
"""

import streamlit as st
import torch
import numpy as np
import pandas as pd
import os
import time
import json
from pathlib import Path

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart MCQ Solver",
    page_icon="brain",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main header */
    .main-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    .main-header h1 {
        color: #ffffff;
        font-size: 2.4rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .main-header p {
        color: #a0aec0;
        font-size: 1.05rem;
        font-weight: 300;
    }

    /* Prediction cards */
    .pred-card {
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 0.75rem;
        display: flex;
        align-items: center;
        gap: 1rem;
        transition: transform 0.2s ease;
    }
    .pred-card:hover {
        transform: translateY(-2px);
    }
    .pred-rank1 {
        background: linear-gradient(135deg, #1a472a, #2d6a4f);
        border: 1px solid #40916c;
    }
    .pred-rank2 {
        background: linear-gradient(135deg, #1a3a5c, #264f78);
        border: 1px solid #3a7ca5;
    }
    .pred-rank3 {
        background: linear-gradient(135deg, #3d2c4e, #553c6e);
        border: 1px solid #7b5ea7;
    }
    .pred-rank {
        font-size: 1.6rem;
        font-weight: 700;
        min-width: 40px;
    }
    .pred-label {
        font-size: 1.3rem;
        font-weight: 600;
        color: #e2e8f0;
    }
    .pred-conf {
        color: #a0aec0;
        font-size: 0.9rem;
        margin-left: auto;
    }

    /* Model info cards */
    .model-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #2a2a4a;
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }
    .model-card h4 {
        color: #e2e8f0;
        margin-bottom: 0.3rem;
    }
    .model-card p {
        color: #718096;
        font-size: 0.85rem;
        margin: 0;
    }

    /* Status indicator */
    .status-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .status-loaded {
        background: #1a472a;
        color: #68d391;
        border: 1px solid #38a169;
    }
    .status-cpu {
        background: #553c1b;
        color: #f6ad55;
        border: 1px solid #c98a2e;
    }
    .status-error {
        background: #4a1a1a;
        color: #fc8181;
        border: 1px solid #c53030;
    }

    /* Sidebar */
    .sidebar-section {
        background: #1a1a2e;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1rem;
        border: 1px solid #2a2a4a;
    }

    /* Remove default streamlit padding */
    .block-container {
        padding-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Model Loading (cached)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_models():
    """Load both fine-tuned models. Falls back to CPU if no GPU."""
    from transformers import AutoTokenizer, AutoModelForMultipleChoice
    from peft import PeftModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {}

    # Paths -- check local lora adapters first, then HF hub
    deberta_base = "microsoft/deberta-v3-base"
    roberta_base = "roberta-base"
    deberta_lora_path = "./lora-deberta-mcq"
    roberta_lora_path = "./lora-roberta-mcq"

    # --- DeBERTa ---
    try:
        deberta_tokenizer = AutoTokenizer.from_pretrained(deberta_base)
        deberta_model = AutoModelForMultipleChoice.from_pretrained(deberta_base)
        if os.path.exists(deberta_lora_path):
            deberta_model = PeftModel.from_pretrained(deberta_model, deberta_lora_path)
            deberta_model = deberta_model.merge_and_unload()
        deberta_model.to(device).eval()
        models["deberta"] = {
            "model": deberta_model,
            "tokenizer": deberta_tokenizer,
            "name": "DeBERTa-v3-base",
            "status": "loaded",
            "device": device,
        }
    except Exception as e:
        models["deberta"] = {"status": "error", "error": str(e), "name": "DeBERTa-v3-base"}

    # --- RoBERTa ---
    try:
        roberta_tokenizer = AutoTokenizer.from_pretrained(roberta_base)
        roberta_model = AutoModelForMultipleChoice.from_pretrained(roberta_base)
        if os.path.exists(roberta_lora_path):
            roberta_model = PeftModel.from_pretrained(roberta_model, roberta_lora_path)
            roberta_model = roberta_model.merge_and_unload()
        roberta_model.to(device).eval()
        models["roberta"] = {
            "model": roberta_model,
            "tokenizer": roberta_tokenizer,
            "name": "RoBERTa-base",
            "status": "loaded",
            "device": device,
        }
    except Exception as e:
        models["roberta"] = {"status": "error", "error": str(e), "name": "RoBERTa-base"}

    return models, device


def run_inference(model_info, prompt, options, max_length=256):
    """Run single-model inference, return softmax probabilities over 5 options."""
    model = model_info["model"]
    tokenizer = model_info["tokenizer"]
    device = model_info["device"]

    # Tokenize: 5 (prompt, option) pairs
    first_sentences = [prompt] * 5
    second_sentences = options

    encoding = tokenizer(
        first_sentences,
        second_sentences,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    # Reshape for MultipleChoice: (1, 5, seq_len)
    input_ids = encoding["input_ids"].unsqueeze(0).to(device)
    attention_mask = encoding["attention_mask"].unsqueeze(0).to(device)
    token_type_ids = encoding.get("token_type_ids")
    if token_type_ids is not None:
        token_type_ids = token_type_ids.unsqueeze(0).to(device)

    with torch.no_grad():
        if token_type_ids is not None:
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        else:
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

    logits = outputs.logits.squeeze(0)  # (5,)
    probs = torch.softmax(logits, dim=-1).cpu().numpy()
    return probs


def ensemble_predict(models, prompt, options, w_deberta=0.70, w_roberta=0.30):
    """Weighted probability ensemble across both models."""
    option_labels = ["A", "B", "C", "D", "E"]
    results = {}

    # Individual model predictions
    for key in ["deberta", "roberta"]:
        info = models.get(key)
        if info and info["status"] == "loaded":
            probs = run_inference(info, prompt, options)
            results[key] = probs

    # Ensemble
    if "deberta" in results and "roberta" in results:
        ensemble_probs = w_deberta * results["deberta"] + w_roberta * results["roberta"]
        results["ensemble"] = ensemble_probs
    elif "deberta" in results:
        results["ensemble"] = results["deberta"]
    elif "roberta" in results:
        results["ensemble"] = results["roberta"]
    else:
        return None, {}

    # Rank
    ensemble_probs = results["ensemble"]
    ranked_indices = np.argsort(ensemble_probs)[::-1]
    top3 = [(option_labels[i], float(ensemble_probs[i])) for i in ranked_indices[:3]]

    # Per-model top1
    per_model = {}
    for key in ["deberta", "roberta"]:
        if key in results:
            idx = np.argmax(results[key])
            per_model[key] = (option_labels[idx], float(results[key][idx]))

    return top3, per_model


# ---------------------------------------------------------------------------
# Sample Questions
# ---------------------------------------------------------------------------
SAMPLE_QUESTIONS = [
    {
        "prompt": "Which of the following best describes the purpose of backpropagation in neural networks?",
        "A": "To initialize the weights of the network randomly",
        "B": "To compute the gradient of the loss function with respect to each weight by the chain rule",
        "C": "To select the optimal learning rate for training",
        "D": "To normalize the input data before feeding it to the network",
        "E": "To reduce the number of layers in a deep network",
    },
    {
        "prompt": "What is the primary advantage of using attention mechanisms in sequence-to-sequence models?",
        "A": "They reduce the total number of parameters in the model",
        "B": "They eliminate the need for recurrent connections entirely",
        "C": "They allow the decoder to focus on relevant parts of the input sequence at each step",
        "D": "They guarantee faster convergence during training",
        "E": "They remove the need for word embeddings",
    },
    {
        "prompt": "In the context of regularization, what does dropout do during training?",
        "A": "Increases the learning rate for faster convergence",
        "B": "Randomly sets a fraction of neuron activations to zero during each forward pass",
        "C": "Adds L2 penalty to the loss function",
        "D": "Reduces the size of the training dataset",
        "E": "Freezes certain layers of the network to prevent updates",
    },
    {
        "prompt": "Which loss function is most commonly used for multi-class classification tasks?",
        "A": "Mean Squared Error",
        "B": "Binary Cross-Entropy",
        "C": "Hinge Loss",
        "D": "Categorical Cross-Entropy",
        "E": "Huber Loss",
    },
]


# ---------------------------------------------------------------------------
# UI Layout
# ---------------------------------------------------------------------------

# Header
st.markdown("""
<div class="main-header">
    <h1>Smart MCQ Solver</h1>
    <p>DeBERTa-v3 + RoBERTa Weighted Ensemble | DL & GenAI Project (BSDA2001P)</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### Model Configuration")

    # Load models
    with st.spinner("Loading models..."):
        models, device = load_models()

    # Model status
    for key in ["deberta", "roberta"]:
        info = models.get(key, {})
        name = info.get("name", key)
        status = info.get("status", "error")
        if status == "loaded":
            dev = info.get("device", "cpu")
            badge = "status-loaded" if dev == "cuda" else "status-cpu"
            label = f"GPU ({dev})" if dev.startswith("cuda") else "CPU"
            st.markdown(f"""
            <div class="model-card">
                <h4>{name}</h4>
                <p><span class="status-badge {badge}">{label}</span></p>
            </div>
            """, unsafe_allow_html=True)
        else:
            err = info.get("error", "Unknown error")
            st.markdown(f"""
            <div class="model-card">
                <h4>{name}</h4>
                <p><span class="status-badge status-error">Error</span></p>
                <p style="color:#fc8181; font-size:0.75rem; margin-top:0.3rem;">{err[:80]}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Ensemble Weights")
    w_deberta = st.slider("DeBERTa weight", 0.0, 1.0, 0.70, 0.05)
    w_roberta = round(1.0 - w_deberta, 2)
    st.caption(f"RoBERTa weight: {w_roberta}")

    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    This app uses a **weighted probability ensemble** of two
    LoRA-finetuned transformer models to predict the top 3
    most likely answers for multiple-choice questions.

    **Student:** 23f2004478
    **Course:** BSDA2001P
    **Metric:** MAP@3
    """)

    st.markdown("---")
    st.markdown(
        "[View on GitHub](https://github.com/23f2004478/dl-genai-project-26-t2) | "
        "[W&B Dashboard](https://wandb.ai/krshnndu-indian-institute-of-technology-madras/dlgenai-project-2026-t2)"
    )

# Main content
col_input, col_output = st.columns([3, 2], gap="large")

with col_input:
    st.markdown("### Enter a Question")

    # Sample question selector
    use_sample = st.selectbox(
        "Quick start with a sample question:",
        ["Custom question"] + [f"Sample {i+1}: {q['prompt'][:60]}..." for i, q in enumerate(SAMPLE_QUESTIONS)],
    )

    if use_sample != "Custom question":
        idx = int(use_sample.split(":")[0].split()[-1]) - 1
        sample = SAMPLE_QUESTIONS[idx]
        default_prompt = sample["prompt"]
        default_options = [sample[l] for l in "ABCDE"]
    else:
        default_prompt = ""
        default_options = [""] * 5

    prompt = st.text_area(
        "Question prompt:",
        value=default_prompt,
        height=120,
        placeholder="Enter the question text here...",
    )

    st.markdown("#### Answer Options")
    option_cols = st.columns(5)
    options = []
    for i, col in enumerate(option_cols):
        label = chr(65 + i)  # A-E
        val = col.text_input(
            f"Option {label}:",
            value=default_options[i] if i < len(default_options) else "",
            key=f"opt_{label}",
        )
        options.append(val)

    # Validate
    ready = bool(prompt.strip()) and all(o.strip() for o in options)

    predict_btn = st.button(
        "Predict Top 3",
        type="primary",
        disabled=not ready,
        use_container_width=True,
    )

with col_output:
    st.markdown("### Predictions")

    if predict_btn and ready:
        with st.spinner("Running inference..."):
            start = time.time()
            top3, per_model = ensemble_predict(models, prompt, options, w_deberta, w_roberta)
            elapsed = time.time() - start

        if top3 is None:
            st.error("No models loaded. Check the sidebar for errors.")
        else:
            # Prediction cards
            rank_styles = ["pred-rank1", "pred-rank2", "pred-rank3"]
            rank_icons = ["1st", "2nd", "3rd"]

            for i, (label, conf) in enumerate(top3):
                option_text = options[ord(label) - 65]
                st.markdown(f"""
                <div class="pred-card {rank_styles[i]}">
                    <span class="pred-rank">{rank_icons[i]}</span>
                    <div>
                        <span class="pred-label">{label}: {option_text}</span>
                    </div>
                    <span class="pred-conf">{conf*100:.1f}%</span>
                </div>
                """, unsafe_allow_html=True)

            st.markdown(f"<br>", unsafe_allow_html=True)

            # Per-model breakdown
            st.markdown("#### Per-Model Predictions")
            model_cols = st.columns(2)
            for j, (key, display_name) in enumerate([("deberta", "DeBERTa-v3"), ("roberta", "RoBERTa")]):
                with model_cols[j]:
                    if key in per_model:
                        lbl, c = per_model[key]
                        st.metric(label=display_name, value=f"{lbl}", delta=f"{c*100:.1f}% confidence")
                    else:
                        st.metric(label=display_name, value="N/A", delta="Not loaded")

            # Timing
            st.caption(f"Inference completed in {elapsed:.2f}s on {device.upper()}")

            # Submission format preview
            st.markdown("#### Submission Format")
            pred_str = " ".join([label for label, _ in top3])
            st.code(f"ID,Prediction\n1,{pred_str}", language="csv")
    else:
        st.markdown("""
        <div style="
            text-align: center;
            padding: 4rem 2rem;
            color: #718096;
            border: 2px dashed #2d3748;
            border-radius: 16px;
            margin-top: 1rem;
        ">
            <p style="font-size: 3rem; margin-bottom: 0.5rem;">&#129504;</p>
            <p style="font-size: 1.1rem; font-weight: 500;">Enter a question and click Predict</p>
            <p style="font-size: 0.85rem;">The ensemble will rank the top 3 most likely answers</p>
        </div>
        """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #4a5568; font-size: 0.85rem; padding: 1rem 0;">
    Smart MCQ Solver | DL & GenAI Project | 23f2004478 |
    <a href="https://github.com/23f2004478/dl-genai-project-26-t2" style="color: #63b3ed;">GitHub</a> |
    <a href="https://wandb.ai/krshnndu-indian-institute-of-technology-madras/dlgenai-project-2026-t2" style="color: #63b3ed;">W&B</a>
</div>
""", unsafe_allow_html=True)
