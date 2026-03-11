import streamlit as st
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

@st.cache_resource
def init_tools():
    model = SentenceTransformer('clip-ViT-B-32')
    client = QdrantClient(host="localhost", port=6333, timeout=60.0)
    return model, client

def get_color_advice(teint):
    if teint == "Foncé / Noir":
        return "Conseil : Le jaune, le blanc et les pastels feront ressortir votre teint !"
    elif teint == "Clair / Pâle":
        return "Conseil : Le bleu marine, le bordeaux et le vert sapin vous iront à ravir."
    return "Conseil : Jouez avec les contrastes selon vos envies !"

def save_profile_to_qdrant(client, model, username, user_data):
    # On transforme les infos en un petit vecteur de préférences
    profile_text = f"{user_data['teint']} {user_data['morpho']}"
    vec = model.encode(profile_text).tolist()
    
    client.upsert(
        collection_name="user_profiles",
        points=[PointStruct(id=hash(username) % 100000, vector=vec, payload=user_data)]
    )