# Credit Score Classification — Deep Learning Multi-Class

A deep learning project that classifies individuals' credit scores into three categories (Good, Standard, Poor) based on financial features using a Keras neural network, with a Streamlit web application for real-time credit risk assessment.

> **Note:** All project files (notebook, model, data, app) are located inside the `Credit Score Data/` subdirectory due to the original packaging structure.

---

## English

### About

This project trains a Keras neural network on a credit score dataset to classify a customer's creditworthiness into one of three classes: Good, Standard, or Poor. Features include payment history, outstanding debt, credit utilization, number of accounts, loan types, and payment behavior. Multiple preprocessing artifacts (label encoders, scaler, target encoder) are saved alongside the model for consistent inference.

### Features

- 3-class classification: Good / Standard / Poor credit score
- Input features: annual income, monthly salary, outstanding debt, credit utilization, payment history, number of accounts, loan types, payment behavior, credit age
- Keras neural network (`credit_score_model.h5`, `credit_score_classification_model.h5`)
- Saved encoders: `label_encoders.pkl`, `scaler.pkl`, `target_encoder.pkl`, `type_of_loan_encoder.pkl`
- Streamlit web app for credit score prediction

### Dataset

**Source:** [Kaggle — Credit Score Classification](https://www.kaggle.com/datasets/parisrohan/credit-score-classification)

| File | Size | Status |
|---|---|---|
| `Credit Score Data/train.csv` | 29.33 MB | ✅ Included |

100,000 customer records with 27 financial features and a 3-class credit score label.

### Model Architecture / Tech Stack

```
Customer Financial Profile (27 features)
→ Label Encoding + Scaling
→ Dense Neural Network (Keras)
→ Credit Score: Good / Standard / Poor
```

**Tech Stack:** Python · TensorFlow/Keras · scikit-learn · pandas · NumPy · joblib · Streamlit

### How to Run

```bash
pip install -r requirements.txt
cd "Credit Score Data"
streamlit run app.py
```

### Requirements

```
tensorflow
numpy
pandas
scikit-learn
matplotlib
streamlit
joblib
```

---

## Türkçe

### Hakkında

Bu proje, bir müşterinin kredi itibarını üç sınıftan birine sınıflandırmak için kredi skoru veri seti üzerinde Keras sinir ağı eğitir: İyi, Standart veya Kötü. Özellikler arasında ödeme geçmişi, mevcut borç, kredi kullanımı, hesap sayısı, kredi türleri ve ödeme davranışı yer alır.

> **Not:** Tüm proje dosyaları (notebook, model, veri, uygulama) orijinal paketleme yapısı nedeniyle `Credit Score Data/` alt dizininde bulunmaktadır.

### Özellikler

- 3 sınıflı sınıflandırma: İyi / Standart / Kötü kredi skoru
- Giriş özellikleri: yıllık gelir, aylık maaş, mevcut borç, kredi kullanımı, ödeme geçmişi, hesap sayısı, kredi türleri, ödeme davranışı, kredi yaşı
- Keras sinir ağı (`credit_score_model.h5`, `credit_score_classification_model.h5`)
- Kaydedilen kodlayıcılar: `label_encoders.pkl`, `scaler.pkl`, `target_encoder.pkl`, `type_of_loan_encoder.pkl`
- Kredi skoru tahmini için Streamlit web uygulaması

### Veri Seti

**Kaynak:** [Kaggle — Kredi Skoru Sınıflandırması](https://www.kaggle.com/datasets/parisrohan/credit-score-classification)

| Dosya | Boyut | Durum |
|---|---|---|
| `Credit Score Data/train.csv` | 29,33 MB | ✅ Dahil |

27 finansal özellik ve 3 sınıflı kredi skoru etiketiyle 100.000 müşteri kaydı.

### Model Mimarisi / Teknoloji Yığını

```
Müşteri Finansal Profili (27 özellik)
→ Etiket Kodlama + Ölçeklendirme
→ Yoğun Sinir Ağı (Keras)
→ Kredi Skoru: İyi / Standart / Kötü
```

**Teknoloji Yığını:** Python · TensorFlow/Keras · scikit-learn · pandas · NumPy · joblib · Streamlit

### Nasıl Çalıştırılır

```bash
pip install -r requirements.txt
cd "Credit Score Data"
streamlit run app.py
```

### Gereksinimler

```
tensorflow
numpy
pandas
scikit-learn
matplotlib
streamlit
joblib
```
