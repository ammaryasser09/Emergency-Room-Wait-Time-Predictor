import streamlit as st
import numpy as np
import onnxruntime as rt

st.title("🏥 Emergency Wait Time Predictor")
st.write("Predict how long a patient might wait in the ER based on current conditions.")

# ---------------------
# Input Boxes لكل Feature (7 أعمدة)
# ---------------------
Shift = st.number_input("Shift (0=Morning, 1=Afternoon, 2=Night)", min_value=0, max_value=2, step=1)
TriageLevel = st.number_input("Triage Level (0-3)", min_value=0, max_value=3, step=1)
StaffOnDuty = st.number_input("Staff On Duty", min_value=1)
Age = st.number_input("Patient Age", min_value=0)
CriticalCases_OnShift = st.number_input("Critical Cases On Shift", min_value=0)
Walkout_YN = st.selectbox("Walkout (0=No, 1=Yes)", [0,1])
ArrivalTime = st.number_input("Arrival Time (Hour of Day 0-23)", min_value=0, max_value=23)

# تحويل الـ inputs ل numpy array
input_data = np.array([[Shift, TriageLevel, StaffOnDuty, Age, CriticalCases_OnShift, Walkout_YN, ArrivalTime]], dtype=np.float32)

# ---------------------
# الموديلات مع Accuracy المفترضة
# ---------------------
models = {
    "KNN": {"path": r"C:\Users\User\ml\knn_model.onnx", "accuracy": 0.90},
    "Decision Tree": {"path": r"C:\Users\User\ml\dt_model.onnx", "accuracy": 0.92},
    "Random Forest": {"path": r"C:\Users\User\ml\rf_model.onnx", "accuracy": 0.94},
    "Logistic Regression": {"path": r"C:\Users\User\ml\lg_model.onnx", "accuracy": 0.88}
}

# دالة تحويل الفئة لوقت + Emoji
def map_waittime(x):
    if x == 0:
        return "0-15 min ⏱️ (Short)"
    elif x == 1:
        return "16-30 min ⏳ (Medium)"
    elif x == 2:
        return "31-60 min ⏰ (Long)"
    elif x == 3:
        return "61+ min 🕒 (Very Long)"

st.subheader("Predictions:")

# زر التوقع لكل الموديلات
if st.button("Predict Wait Time"):
    all_preds = {}
    for name, info in models.items():
        sess = rt.InferenceSession(info["path"])
        pred_onx = sess.run(None, {"float_input": input_data})[0]
        class_pred = int(pred_onx[0])
        all_preds[name] = class_pred
        st.write(f"**{name}:** {map_waittime(class_pred)}")

    # اختيار prediction حسب أعلى Accuracy
    best_model = max(models.items(), key=lambda x: x[1]["accuracy"])[0]
    best_pred_class = all_preds[best_model]
    st.markdown(f"### ✅ **Final Prediction (Best Model: {best_model}): {map_waittime(best_pred_class)}**")
