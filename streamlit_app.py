
import streamlit as st
import numpy as np
import librosa
import joblib
from tensorflow.keras.models import load_model


st.title('Voice Emotion Predictor')


uploaded_file = st.file_uploader('Upload a WAV file', type=['wav','mp3'])
if uploaded_file is not None:
# save temporarily
    with open('tmp.wav', 'wb') as f:
        f.write(uploaded_file.getbuffer())
    y, sr = librosa.load('tmp.wav', sr=16000, mono=True)
# preprocess
    if len(y) > 0:
        y = y / (np.max(np.abs(y)) + 1e-9)
# extract mel image
    def make_mel_image_simple(y, sr):
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, hop_length=256)
        S_db = librosa.power_to_db(S, ref=np.max)
        S_db = S_db[:, :128] if S_db.shape[1] >= 128 else np.pad(S_db, ((0,0),(0,128-S_db.shape[1])), mode='constant')
        S_norm = (S_db - S_db.min()) / (S_db.max() - S_db.min() + 1e-6)
        return S_norm
    img = make_mel_image_simple(y, sr)
    st.image(img, caption='Mel-spectrogram', use_column_width=True)
# load models
    clf = joblib.load('models/rf_mfcc_clf.joblib')
    scaler = joblib.load('models/scaler.joblib')
    cnn = load_model('models/cnn_mel_model.h5')
# MFCC features for RF
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_feat = np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)])
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_feat = np.concatenate([np.mean(chroma, axis=1), np.std(chroma, axis=1)])
    feats = np.concatenate([mfcc_feat, chroma_feat]).reshape(1,-1)
    feats_scaled = scaler.transform(feats)
    pred_rf = clf.predict(feats_scaled)
    st.write('RandomForest prediction:', pred_rf)
# CNN prediction
    x = img.reshape(1,128,128,1)
    p = cnn.predict(x)
    st.write('CNN prediction probs:', p)
