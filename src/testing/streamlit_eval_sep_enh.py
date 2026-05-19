import os
import csv
import streamlit as st
import plotly.graph_objects as go
import numpy as np
import os
import pandas as pd
import plotly.express as px


def read_csv(path):
    lines = []
    with open(path, 'r') as f:
        csv_reader = csv.DictReader(f)
        for l in csv_reader:
            lines.append(l)
    return lines, csv_reader.fieldnames

# --------------------------
# Page configuration
# --------------------------
st.set_page_config(page_title="Speech Separation Comparison", layout="wide")
st.title("🎧 Speech Separation Performance Comparison")
st.markdown(
    "Click on a bar in the plot to select a mixture and listen to all separated sources side by side."
)

# --------------------------
# Example metric results (replace with your computed results)
# --------------------------
n_mixtures = 500

# ---------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------
st.sidebar.header("Options")

sir = st.sidebar.selectbox("Select SIR", [-5, 0, 5], key='sir')
sir_dir = 0 if sir == 0 else 5

methods = ['daps_freq', 'daps_time', 'dps', 'flowavse']
results = {}
for method in methods:
    results_root_dir = f"/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/separation+enhancement/vox2+dns/results"
    results_dir = os.path.join(results_root_dir, f'sir={sir_dir}dB', method)
    if method != 'flowavse':
        results_dir = os.path.join(results_dir, 'speech_prior_vox2_braven__noise_prior_dnsmos')
    results_s1_path = os.path.join(results_dir, "results_s1.csv")
    results_s2_path = os.path.join(results_dir, "results_s2.csv")

    results_s1, fieldnames = read_csv(results_s1_path)
    results_s2, _ = read_csv(results_s2_path)

    results[method] = {}
    for i in range(len(results_s1)):
        for k in fieldnames:
            if 'sig' in k or 'bak' in k or 'ovr' in k:
                continue
            if k not in results[method]:
                 results[method][k] = []
            if sir == 0:
                results[method][k].append((float(results_s1[i][k]) + float(results_s2[i][k])) / 2)
            elif sir == 5:
                results[method][k].append(float(results_s1[i][k]))
            elif sir == -5:
                results[method][k].append(float(results_s2[i][k]))

metrics = list(next(iter(results.values())).keys())
metric = st.sidebar.selectbox("Select metric", metrics)
max_mixtures = st.sidebar.slider("Number of mixtures to display", 10, 500, 100, step=10)

# ---------------------------------------------------
# Summary Statistics
# ---------------------------------------------------
st.subheader(f"Metric: {metric}")
st.markdown("### Summary Statistics")
summary = {}
for method, method_results in results.items():
    values = np.array(method_results.get(metric, []), dtype=float)
    if len(values) > 0:
        summary[method] = {
            "Mean": float(np.nanmean(values)),
            "Std": float(np.nanstd(values)),
            "Samples": int(len(values)),
        }
st.dataframe(summary)

# --------------------------
# Audio paths configuration
# --------------------------

mixture_dir = f"/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/separation+enhancement/vox2+dns/sir={sir_dir}dB"
separated_dir = f"/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/separation+enhancement/vox2+dns/results/sir={sir_dir}dB/placeholder/speech_prior_vox2_braven__noise_prior_dnsmos/separated_files"
n_sources = 2

# ---------------------------------------------------
# Prepare DataFrame for Plotly Express
# ---------------------------------------------------
# Determine min number of mixtures across methods
min_len = min(
    len(m[metric])
    for m in results.values()
    if metric in m and len(m[metric]) > 0
)
n_mixtures_plot = min(min_len, max_mixtures)

data = []
for method, method_results in results.items():
    values = method_results.get(metric, [])
    for idx, val in enumerate(values[:n_mixtures_plot], start=1):
        data.append({"Mixture": idx, "Metric": val, "Method": method})

df = pd.DataFrame(data)

# ---------------------------------------------------
# Create Plotly Express overlayed bar chart
# ---------------------------------------------------
# High-contrast colors
colors = ["#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00", "#FFFF33", "#A65628"]

fig = px.bar(
    df,
    x="Mixture",
    y="Metric",
    color="Method",
    barmode="overlay",
    color_discrete_sequence=colors[:len(results)],
    hover_data={"Mixture": True, "Metric": True, "Method": True},
)

fig.update_layout(
    title=f"{metric} per Mixture (first {n_mixtures_plot} mixtures)",
    xaxis_title="Mixture index",
    yaxis_title=metric,
    width=1100,
    height=600,
)

# ---------------------------------------------------
# Display Plot
# ---------------------------------------------------
event_dict = st.plotly_chart(fig, selection_mode='points', on_select='rerun')

# ------------------------
# Audio players: original + all methods in columns
# ------------------------
selected_mixture = event_dict.selection.points
mixture_idx = selected_mixture[0]["x"] if len(selected_mixture) > 0 else 1
st.markdown(f"### Selected mixture: **{mixture_idx}**")

# --------------------------
# Audio playback in columns
# --------------------------
all_columns = st.columns(len(methods) + 1)

# Original mixture in first column
with all_columns[0]:
    st.markdown("**Original Mixture**")
    mixture_file = os.path.join(mixture_dir, f"mix_{mixture_idx}", "mix.wav")
    if os.path.exists(mixture_file):
        st.audio(mixture_file)
    else:
        st.warning(f"Mixture file not found: {mixture_file}")

# Separated sources for each method in its own column
for col, method in zip(all_columns[1:], methods):
    with col:
        st.markdown(f"**{method}**")
        for src_idx in range(1, n_sources + 1):
            source_file = os.path.join(separated_dir.replace('placeholder', method),
                                       f"mix_{mixture_idx}", f"est{src_idx}.wav")
            if method == 'flowavse':
                source_file = source_file.replace('/speech_prior_vox2_braven__noise_prior_dnsmos', '')
            if os.path.exists(source_file):
                st.audio(source_file, format="audio/wav", start_time=0)
            else:
                st.warning(f"Source file not found: {source_file}")


