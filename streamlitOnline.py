import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import os
import re

# 字体兼容保护
try:
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    pass
plt.rcParams['axes.unicode_minus'] = False

# 脚本根目录，自动适配本地/云端
APP_ROOT = os.path.dirname(os.path.abspath(__file__))

# ---------------------- Model Definition ----------------------
class AlphaMLP(nn.Module):
    def __init__(self, in_dim=18):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 96), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(96, 64), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x)

feat_names = [
    "Al[pph]","B[pph]","C[pph]","Co[pph]","Cr[pph]","Cu[pph]","Mn[pph]","Mo[pph]",
    "N[pph]","Nb[pph]","Ni[pph]","P[pph]","S[pph]","Si[pph]","Ti[pph]","V[pph]","W[pph]","TIn[C]"
]

# session_state 初始化（全部换成相对路径）
if "base_path" not in st.session_state:
    st.session_state.base_path =  os.path.join(APP_ROOT, "nn_alpha_output")
if "alloy_txt_dir" not in st.session_state:
    st.session_state.alloy_txt_dir = os.path.join(APP_ROOT, "alloy_feat_txt")
if "model" not in st.session_state:
    st.session_state.model = None
if "x_mean" not in st.session_state:
    st.session_state.x_mean = None
if "x_scale" not in st.session_state:
    st.session_state.x_scale = None
if "y_mean" not in st.session_state:
    st.session_state.y_mean = None
if "y_scale" not in st.session_state:
    st.session_state.y_scale = None
if "model_ok" not in st.session_state:
    st.session_state.model_ok = False
if "load_err" not in st.session_state:
    st.session_state.load_err = ""
if "msg" not in st.session_state:
    st.session_state.msg = ("", "")
if "selected_alloy_file" not in st.session_state:
    st.session_state.selected_alloy_file = ""
if "auto_pred_result" not in st.session_state:
    st.session_state.auto_pred_result = None

# 全局消息展示
msg_type, msg_text = st.session_state.msg
if msg_type == "success":
    st.success(msg_text)
elif msg_type == "error":
    st.error(msg_text)

def load_sample_feat_file(file_path):
    feat_dict = {}
    if not os.path.exists(file_path):
        return None, "File not found: " + file_path
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                m = re.match(r'"(.*?)",\s*([+-]?\d+(\.\d+)?([eE][+-]?\d+)?)', line)
                if m:
                    k = m.group(1).strip()
                    v = float(m.group(2))
                    feat_dict[k] = v
        out = []
        for name in feat_names:
            if name not in feat_dict:
                return None, f"Missing feature: {name}"
            out.append(feat_dict[name])
        return out, "ok"
    except Exception as e:
        return None, str(e)

def load_model_by_path(path):
    try:
        model_path = os.path.join(path, "alpha_mlp_best.pth")
        x_mean_path = os.path.join(path, "x_mean.txt")
        x_scale_path = os.path.join(path, "x_scale.txt")
        y_mean_path = os.path.join(path, "y_mean.txt")
        y_scale_path = os.path.join(path, "y_scale.txt")

        model = AlphaMLP(18)
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        model.eval()

        x_mean = np.loadtxt(x_mean_path).astype(np.float32)
        x_scale = np.loadtxt(x_scale_path).astype(np.float32)
        y_mean = np.loadtxt(y_mean_path).astype(np.float32)
        y_scale = np.loadtxt(y_scale_path).astype(np.float32)
        return model, x_mean, x_scale, y_mean, y_scale, True, ""
    except Exception as e:
        return None, None, None, None, None, False, str(e)

def get_alloy_file_list(dir_path):
    """扫描钢种txt目录，返回 (钢种名称列表, 文件路径字典)"""
    alloy_list = []
    file_map = {}
    if not os.path.isdir(dir_path):
        return alloy_list, file_map
    for f in os.listdir(dir_path):
        if f.endswith("_sample_feat.txt"):
            alloy_name = f.replace("_sample_feat.txt", "")
            alloy_list.append(alloy_name)
            file_map[alloy_name] = os.path.join(dir_path, f)
    alloy_list.sort()
    return alloy_list, file_map

# 启动自动加载模型
if st.session_state.model_ok is False:
    m, xm, xs, ym, ys, ok, err = load_model_by_path(st.session_state.base_path)
    st.session_state.model = m
    st.session_state.x_mean = xm
    st.session_state.x_scale = xs
    st.session_state.y_mean = ym
    st.session_state.y_scale = ys
    st.session_state.model_ok = ok
    st.session_state.load_err = err

with st.sidebar:
    st.markdown("""
        <style>
        div[data-testid="stTextInput"] input {
            font-size: 0.7rem !important;
        }
        </style>
        """, unsafe_allow_html=True)
    st.header("Model Settings")
    path_input = st.text_input("Model Directory", value=st.session_state.base_path)
    if st.button("Load From Directory"):
        st.session_state.base_path = path_input
        m, xm, xs, ym, ys, ok, err = load_model_by_path(path_input)
        st.session_state.model = m
        st.session_state.x_mean = xm
        st.session_state.x_scale = xs
        st.session_state.y_mean = ym
        st.session_state.y_scale = ys
        st.session_state.model_ok = ok
        st.session_state.load_err = err
        if ok:
            st.session_state.msg = ("success", "Model loaded successfully!")
        else:
            st.session_state.msg = ("error", f"Load failed: {err}")
        st.rerun()

    # 新增：钢种特征文件目录输入
    alloy_dir_input = st.text_input("Alloy Txt Directory", value=st.session_state.alloy_txt_dir)
    if st.button("Refresh Alloy List"):
        st.session_state.alloy_txt_dir = alloy_dir_input
        # 切换目录后清空之前选中的钢种
        st.session_state.selected_alloy_file = ""
        st.session_state.msg = ("success", "Alloy directory updated, list refreshed")
        st.rerun()

    st.info(f"Current alloy dir: {st.session_state.alloy_txt_dir}")
    try:
        st.divider()
    except:
        st.markdown("---")

    # 钢种下拉选择
    st.subheader("Select Alloy")
    alloy_name_list, alloy_file_dict = get_alloy_file_list(st.session_state.alloy_txt_dir)
    if alloy_name_list:
        selected_alloy = st.selectbox("Alloy Code", ["--Please select--"] + alloy_name_list)
        if selected_alloy != "--Please select--":
            target_file = alloy_file_dict[selected_alloy]
            if st.session_state.selected_alloy_file != target_file:
                feat_arr, msg = load_sample_feat_file(target_file)
                if feat_arr is not None:
                    for i, val in enumerate(feat_arr):
                        st.session_state[f"feat_{i}"] = val
                    st.session_state.selected_alloy_file = target_file
                    st.session_state.msg = ("success", f"Loaded alloy: {selected_alloy}")
                    st.rerun()
                else:
                    st.session_state.msg = ("error", f"Load alloy failed: {msg}")
                    st.rerun()
    else:
        st.warning(f"No alloy txt found in {st.session_state.alloy_txt_dir}")

    try:
        st.divider()
    except:
        st.markdown("---")

    st.subheader("Sample Feature File")
    default_txt_path = os.path.join(st.session_state.base_path, "sample_feat.txt")
    load_file_path = st.text_input("sample_feat.txt Path", value=default_txt_path)
    if st.button("Load sample_feat.txt"):
        feat_arr, msg = load_sample_feat_file(load_file_path)
        if feat_arr is not None:
            for i, val in enumerate(feat_arr):
                st.session_state[f"feat_{i}"] = val
            st.session_state.msg = ("success", "Feature values loaded!")
        else:
            st.session_state.msg = ("error", "Load failed: " + msg)
        st.rerun()

st.title("Alpha MLP Model Dashboard")

model = st.session_state.model
x_mean = st.session_state.x_mean
x_scale = st.session_state.x_scale
y_mean = st.session_state.y_mean
y_scale = st.session_state.y_scale
model_ok = st.session_state.model_ok
load_err = st.session_state.load_err

if not model_ok:
    st.warning(f"Model not ready. Error: {load_err}")
else:
    tab1, tab2, tab3 = st.tabs(["Single Sample Prediction", "CSV Batch Evaluation", "Training History"])

    with tab1:
        st.subheader("18-dimensional Input for Alpha Prediction")
        col = st.columns(3)
        inputs = []
        for i, name in enumerate(feat_names):
            with col[i % 3]:
                st.number_input(
                    name,
                    format="%.4f",
                    key=f"feat_{i}"
                )
                inputs.append(st.session_state[f"feat_{i}"])

        # 选中钢种后自动预测
        if st.session_state.selected_alloy_file != "":
            x = np.array(inputs, dtype=np.float32)
            x_norm = (x - x_mean) / x_scale
            tensor_x = torch.from_numpy(x_norm).unsqueeze(0).float()
            with torch.no_grad():
                pred_norm = model(tensor_x)
            pred = pred_norm.numpy()[0, 0] * y_scale + y_mean
            st.session_state.auto_pred_result = pred
            st.success(f"Auto predicted alpha = {pred:.4f}")

        # 保留手动预测按钮
        if st.button("Predict Alpha"):
            x = np.array(inputs, dtype=np.float32)
            x_norm = (x - x_mean) / x_scale
            tensor_x = torch.from_numpy(x_norm).unsqueeze(0).float()
            with torch.no_grad():
                pred_norm = model(tensor_x)
            pred = pred_norm.numpy()[0, 0] * y_scale + y_mean
            st.success(f"Predicted alpha = {pred:.4f}")

    with tab2:
        st.subheader("Batch Evaluation from CSV")
        st.caption("CSV must contain 18 feature columns + 'alpha' as true label")
        file = st.file_uploader("Upload CSV", type="csv")
        if file is not None:
            df = pd.read_csv(file)
            X = df[feat_names].values.astype(np.float32)
            y_true = df["alpha"].values.astype(np.float32)

            X_norm = (X - x_mean) / x_scale
            tensor_x = torch.from_numpy(X_norm).float()
            with torch.no_grad():
                y_pred_norm = model(tensor_x)
            y_pred = y_pred_norm.numpy().ravel() * y_scale + y_mean

            r2 = r2_score(y_true, y_pred)
            mae = mean_absolute_error(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            hit01 = np.mean(np.abs(y_true - y_pred) <= 0.1)
            hit015 = np.mean(np.abs(y_true - y_pred) <= 0.15)
            hit02 = np.mean(np.abs(y_true - y_pred) <= 0.2)

            mask = np.abs(y_true) > 1e-6
            if np.any(mask):
                mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
            else:
                mape = np.nan

            st.metric("R²", f"{r2:.4f}")
            st.metric("MAE", f"{mae:.4f}")
            st.metric("RMSE", f"{rmse:.4f}")
            st.metric("MAPE(%)", f"{mape:.2f}" if not np.isnan(mape) else "NaN")
            st.metric("Hit Rate (±0.1)", f"{hit01:.4f}")
            st.metric("Hit Rate (±0.15)", f"{hit015:.4f}")
            st.metric("Hit Rate (±0.2)", f"{hit02:.4f}")

            fig, ax = plt.subplots()
            ax.scatter(y_true, y_pred, s=12, alpha=0.6)
            ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "r--")
            ax.set_xlabel("True alpha")
            ax.set_ylabel("Predicted alpha")
            ax.set_title("Predicted vs True Alpha")
            st.pyplot(fig)

            err = y_true - y_pred
            fig2, ax2 = plt.subplots()
            ax2.hist(err, bins=30)
            ax2.axvline(-0.1, c="orange", ls="--")
            ax2.axvline(0.1, c="orange", ls="--")
            ax2.set_xlabel("Prediction Error")
            st.pyplot(fig2)

    with tab3:
        st.subheader("Training History Curve")
        hist_file = st.file_uploader("Upload history.csv", type="csv")
        if hist_file:
            hist = pd.read_csv(hist_file)
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
            ax1.plot(hist["epoch"], hist["train_loss"], label="train_loss")
            ax1.plot(hist["epoch"], hist["val_loss"], label="val_loss")
            ax1.set_ylabel("loss")
            ax1.legend()
            ax2.plot(hist["epoch"], hist["val_hit_rate"], label="val_hit_rate", color="green")
            ax2.set_ylabel("Validation Hit Rate")
            ax2.set_xlabel("epoch")
            ax2.legend()
            st.pyplot(fig)