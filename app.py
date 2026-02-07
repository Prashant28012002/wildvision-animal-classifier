import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os


# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="WildVision",
    page_icon="🐯",
    layout="centered"
)

# ================= CUSTOM CSS =================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #141e30, #243b55);
    color: white;
}

@keyframes glow {
    0% { text-shadow: 0 0 5px #00ffd5; }
    50% { text-shadow: 0 0 20px #00ffd5; }
    100% { text-shadow: 0 0 5px #00ffd5; }
}

.title {
    text-align: center;
    font-size: 48px;
    font-weight: bold;
    animation: glow 2s infinite;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #dcdcdc;
    margin-bottom: 20px;
}

.card {
    background: rgba(255,255,255,0.12);
    padding: 25px;
    border-radius: 20px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.4);
}

div.stButton > button {
    background: linear-gradient(90deg, #ff512f, #dd2476);
    color: white;
    border-radius: 30px;
    padding: 0.6em 2.2em;
    font-size: 18px;
    border: none;
    transition: 0.3s;
}

div.stButton > button:hover {
    transform: scale(1.05);
    box-shadow: 0 0 18px #ff512f;
}

.result {
    background: linear-gradient(90deg, #11998e, #38ef7d);
    padding: 15px;
    border-radius: 15px;
    font-size: 22px;
    font-weight: bold;
    text-align: center;
    margin-top: 20px;
}
</style>
""", unsafe_allow_html=True)

# ================= CONFIG =================
IMAGE_SIZE = 128
DEVICE = torch.device("cpu")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "animal_cnn_cpu.pth")


CLASSES = [
    "Bear","Bird","Cat","Cow","Deer","Dog","Dolphin",
    "Elephant","Giraffe","Horse","Kangaroo","Lion",
    "Panda","Tiger","Zebra"
]

# ================= TRANSFORM =================
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# ================= MODEL =================
class FastAnimalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 256),
            nn.ReLU(),
            nn.Linear(256, 15)
        )

    def forward(self, x):
        return self.net(x)

# ================= LOAD MODEL =================
@st.cache_resource
def load_model():
    model = FastAnimalCNN()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model

model = load_model()

# ================= UI =================
st.markdown('<div class="title">🐾 WildVision</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-Powered Animal Species Recognition</div>', unsafe_allow_html=True)

st.markdown('<div class="card">', unsafe_allow_html=True)

uploaded_file = st.file_uploader("📤 Upload an animal image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    img_tensor = transform(image).unsqueeze(0)

    if st.button("🔮 Predict"):
        with st.spinner("Analyzing image..."):
            with torch.no_grad():
                output = model(img_tensor)
                pred = torch.argmax(output, 1).item()

        st.markdown(
            f'<div class="result">✅ Predicted Animal: {CLASSES[pred]}</div>',
            unsafe_allow_html=True
        )

st.markdown('</div>', unsafe_allow_html=True)
