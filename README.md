# 🏨 Otel Yorumları Duygu Analizi
 
Otel yorumlarının duygusunu tahmin eden bir derin öğrenme projesi. Model eğitimi, bir API servisi ve Streamlit arayüzü içerir.
 
## 📁 Proje Yapısı
 
| Dosya | Açıklama |
|---|---|
| `1_train_sentiment.py` | Model eğitimi |
| `api.py` | API servisi |
| `3_streamlit.py` | Streamlit arayüzü |
| `model_sentiment.h5` | Eğitilmiş model |
| `tokenizer_sentiment.pkl` | Eğitimde kullanılan tokenizer |
| `requirements.txt` | Gerekli kütüphaneler |
 
## 🚀 Kurulum
 
```bash
git clone https://github.com/fatma258/otel-yorum-duygu-analizi.git
cd otel-yorum-duygu-analizi
pip install -r requirements.txt
```
 
## ▶️ Çalıştırma
 
Eğitilmiş model ve tokenizer repoda bulunur. Modeli yeniden eğitmek isterseniz:
 
```bash
python 1_train_sentiment.py
```
 
**1. API'yi başlatın:**
 
```bash
uvicorn api:app --reload
```
 
**2. Başka bir terminalde arayüzü başlatın:**
 
```bash
streamlit run 3_streamlit.py
```
