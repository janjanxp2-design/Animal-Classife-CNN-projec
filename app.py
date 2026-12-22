import os  # File check karne ke liye
import numpy as np  # Math aur arrays ke liye
from PIL import Image  # Tasveer kholne ke liye
import streamlit as st  # Web dashboard banane ke liye
import tensorflow as tf  # AI model chalane ke liye

st.title("Smart Animal AI")  # Dashboard ka main title
classes = [
    "butterfly",
    "cat",
    "chicken",
    "cow",
    "dog",
    "elephant",
    "horse",
    "sheep",
    "spider",
    "squirrel",
]  # 10 janwaron ke naam
MEM = "memory.npz"  # Sikhayi hui yaad-dasht save karne wali file

ANIMAL_EMOJIS = {
    "Butterfly": "🦋",
    "Cat": "🐱",
    "Chicken": "🐔",
    "Cow": "🐮",
    "Dog": "🐶",
    "Elephant": "🐘",
    "Horse": "🐴",
    "Sheep": "🐑",
    "Spider": "🕷️",
    "Squirrel": "🐿️",
}

with st.sidebar:
  st.header("ℹ️ Model Information")
  with st.expander(
      f"🐾 Supported Animals ({len(ANIMAL_EMOJIS)} ANIMAL_EMOJIS)", expanded=True
  ):
    st.write(f"This model can identify **{len(ANIMAL_EMOJIS)} animals**:")
    for idx, animal in enumerate(ANIMAL_EMOJIS, start=1):
      emoji = ANIMAL_EMOJIS.get(animal, "🐾")
      st.markdown(
          f"""
                <div style="display: flex; justify-content: space-between; align-items: center; padding: 4px 2px; border-bottom: 1px solid rgba(255,255,255,0.08);">
                    <span><b>{idx}.</b> {animal}</span>
                    <span style="font-size: 1.2rem;">{emoji}</span>
                </div>
                """,
          unsafe_allow_html=True,
      )


@st.cache_resource  # Model ko memory mein cache rakhne ke liye
def get_models():  # Model load karne ka function
  m = tf.keras.models.load_model("Animal.keras")  # Apna saved model load karna
  return m, tf.keras.Model(
      m.inputs, m.layers[-2].output
  )  # Main model aur feature nikalne wala model wapas karna


model, extractor = get_models()  # Dono models ko variables mein rakhna
feats, labels = (
    (list(d["f"]), list(d["l"]))
    if os.path.exists(MEM) and (d := np.load(MEM, allow_pickle=True))
    else ([], [])
)  # Purani memory load karna

file = st.file_uploader(
    "Upload Image", type=["jpg", "png", "jpeg"]
)  # Tasveer upload karne ka button
if file:  # Agar user ne tasveer upload kar di ho
  img = (
      Image.open(file).convert("RGB").resize((128, 128))
  )  # Tasveer ko RGB aur 128x128 size mein badalna
  st.image(img, width=200)  # Screen par tasveer dikhana
  arr = np.expand_dims(
      np.array(img, dtype=np.float32) / 255.0, 0
  )  # Pixels ko 0-1 range aur batch shape mein badalna
  f = extractor.predict(arr, verbose=0)[
      0
  ]  # Tasveer ka digital fingerprint nikalna
  f /= np.linalg.norm(f) + 1e-8  # Fingerprint ko normalize karna

  sims = [
      np.dot(f, m) for m in feats
  ]  # Nayi tasveer ko purani memory se match karna
  if sims and max(sims) > 0.85:  # Agar memory se 85% se zyada match ho jaye
    st.success(
        f"Prediction: {labels[np.argmax(sims)].upper()}"
    )  # Sikhaya hua naam dikhana
  else:  # Warna main CNN model se poochhna
    p = model.predict(arr, verbose=0)[0]  # Model se prediction lena
    conf, name = (
        np.max(p) * 100,
        classes[np.argmax(p)],
    )  # Confidence percentage aur naam nikalna
    if conf < 70:
        st.error("Woops! I don't know this image 😭😔")
    else:
        st.success(f"Prediction: {name.upper()} ({conf:.1f}%)") # 70% se kam par inkar warna jawab dikhana

  ans = st.selectbox(
      "Agar ghalat ho to sahi naam chunein:", classes
  )  # User se sahi naam poochhne ka dropdown
  if st.button("Sikhayein"):  # Sikhane wala button dabane par
    feats.append(f)  # Naya fingerprint list mein dalna
    labels.append(ans)  # Sahi naam list mein dalna
    np.savez(
        MEM, f=np.array(feats), l=np.array(labels)
    )  # Dono cheezein file mein permanent save karna
    st.success(
        f"I have learned this image \n Thank You for your help 😊😊: {ans.upper()}!"
    )  # Kamyabi ka paigham dikhana
