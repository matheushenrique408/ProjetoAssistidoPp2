# streamlit_app.py
"""
Streamlit app para reconhecimento de letras manuscritas (EMNIST Letters).
Funcionalidades:
 - Visualizar dataset EMNIST Letters
 - Treinar DNN ou CNN com parâmetros ajustáveis
 - Mostrar gráficos de treino (accuracy/loss)
 - Avaliar no teste (matriz de confusão, relatório)
 - Fazer upload de uma imagem para predizer a letra
 - Salvar / baixar os modelos treinados
"""

import streamlit as st
st.set_page_config(page_title="Reconhecimento de Letras (EMNIST)", layout="wide")

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import io, os
from PIL import Image, ImageOps

# ---------------------------
# Utilitários (pré-processamento, mapeamento)
# ---------------------------
NUM_CLASSES = 26
LABELS = [chr(ord("A") + i) for i in range(NUM_CLASSES)]
DEFAULT_MODEL_DIR = "modelos_streamlit"
os.makedirs(DEFAULT_MODEL_DIR, exist_ok=True)

@st.cache_resource
def load_emnist_letters():
    """Carrega EMNIST (letters) via tensorflow_datasets. Retorna arrays numpy."""
    (ds_train, ds_test), ds_info = tfds.load(
        "emnist/letters",
        split=["train", "test"],
        as_supervised=True,
        with_info=True,
        shuffle_files=False,
    )
    def ds_to_arrays(ds):
        imgs = []
        labels = []
        for img, lab in tfds.as_numpy(ds):
            imgs.append(img)
            labels.append(lab)
        return np.array(imgs), np.array(labels)
    x_train, y_train = ds_to_arrays(ds_train)
    x_test, y_test = ds_to_arrays(ds_test)

    # Ajuste rótulos (1..26 → 0..25)
    y_train = y_train - 1
    y_test = y_test - 1

    # Normalizar para [0,1]
    x_train = x_train.astype("float32") / 255.0
    x_test  = x_test.astype("float32") / 255.0

    return x_train, y_train, x_test, y_test, ds_info

def build_dnn(input_dim, num_classes=NUM_CLASSES):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(512, activation="relu"),
        layers.Dense(256, activation="relu"),
        layers.Dense(128, activation="relu"),
        layers.Dense(num_classes, activation="softmax")
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

def build_cnn(input_shape=(28,28,1), num_classes=NUM_CLASSES):
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, kernel_size=5, padding="same", activation="relu"),
        layers.MaxPool2D(2),
        layers.Conv2D(64, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPool2D(2),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax")
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

def preprocess_user_image(img: Image.Image):
    """
    Recebe PIL Image, converte para grayscale 28x28 e retorna array shape (28,28,1) normalizado.
    Ajustes: centraliza e inverte se necessário.
    """
    # Converter para grayscale e 28x28
    img = img.convert("L")
    img = ImageOps.invert(img)  # EMNIST é fundo preto + escrita branca; inverter aumenta chance
    img = img.resize((28,28), Image.ANTIALIAS)
    arr = np.array(img).astype("float32") / 255.0
    # Caso precise, normalizar contraste: opcional (não aplicado por default)
    arr = arr.reshape(28,28,1)
    return arr

# ---------------------------
# Layout do app
# ---------------------------
st.title("🔤 Reconhecimento de Letras Manuscritas — EMNIST (Site Streamlit)")
st.write("Projeto assistido convertido para um app. Treine DNN/CNN, avalie e preveja letras (A–Z).")

# Sidebar: controles
st.sidebar.header("Controles")
load_data_btn = st.sidebar.button("Carregar dataset EMNIST")
if "data_loaded" not in st.session_state:
    st.session_state["data_loaded"] = False
if load_data_btn:
    st.session_state["data_loaded"] = True

model_type = st.sidebar.selectbox("Tipo de modelo", ["CNN", "DNN"])
epochs = st.sidebar.slider("Épocas", min_value=1, max_value=30, value=8)
batch_size = st.sidebar.selectbox("Batch size", [32, 64, 128, 256], index=2)
train_button = st.sidebar.button("Iniciar Treino")
eval_button = st.sidebar.button("Avaliar modelo salvo")
uploaded_file = st.sidebar.file_uploader("Enviar imagem (.png, .jpg) para prever", type=["png","jpg","jpeg"])

# Área principal composta: dataset / treino / avaliação / predição
col1, col2 = st.columns([1,1])

# ---------------------------
# Painel 1: Dataset
# ---------------------------
with col1:
    st.header("📚 Dataset")
    if not st.session_state["data_loaded"]:
        st.info("Clique em 'Carregar dataset EMNIST' na barra lateral para baixar e preparar os dados (uma vez).")
    else:
        # load dataset (cached)
        x_train, y_train, x_test, y_test, ds_info = load_emnist_letters()
        st.success("Dataset carregado com sucesso!")
        st.write(f"Treino: {x_train.shape[0]} imagens — Teste: {x_test.shape[0]} imagens")
        st.write("Formato das imagens:", x_train.shape[1:], " — Rótulos: 0..25 (A..Z)")
        # Mostrar amostras
        st.subheader("Amostras (9 primeiras do treino)")
        fig, ax = plt.subplots(3,3, figsize=(5,5))
        for i in range(9):
            r = i//3; c = i%3
            ax[r,c].imshow(x_train[i], cmap="gray")
            ax[r,c].set_title(LABELS[int(y_train[i])])
            ax[r,c].axis("off")
        st.pyplot(fig)

# ---------------------------
# Painel 2: Treino / Avaliação / Predição
# ---------------------------
with col2:
    st.header("⚙️ Treino / Avaliação / Predição")

    # Checar carregamento
    if not st.session_state["data_loaded"]:
        st.warning("Dataset não carregado. Carregue o dataset para treinar/avaliar.")
    else:
        # Carregar arrays
        x_train, y_train, x_test, y_test, _ = load_emnist_letters()

        # Botão de treinar
        if train_button:
            st.info(f"Iniciando treino: modelo = {model_type}, epochs = {epochs}, batch = {batch_size}")
            # Construir modelo
            if model_type == "DNN":
                x_train_flat = x_train.reshape(x_train.shape[0], -1)
                x_test_flat  = x_test.reshape(x_test.shape[0], -1)
                model = build_dnn(x_train_flat.shape[1])
                # Callback simples para atualizar progresso (texto)
                progress_text = st.empty()
                history = model.fit(
                    x_train_flat, y_train,
                    validation_data=(x_test_flat, y_test),
                    epochs=epochs,
                    batch_size=batch_size,
                    verbose=0,
                    callbacks=[keras.callbacks.ProgbarLogger(count_mode="steps")]
                )
                # Salvar modelo
                model_path = os.path.join(DEFAULT_MODEL_DIR, f"dnn_emnist_epochs{epochs}.h5")
                model.save(model_path)
                st.success(f"Treinamento concluído. Modelo salvo em `{model_path}`")
                st.session_state["last_model_path"] = model_path
                st.session_state["last_model_type"] = "DNN"
                st.session_state["history"] = history.history
            else:  # CNN
                x_train_cnn = x_train.reshape(-1,28,28,1)
                x_test_cnn  = x_test.reshape(-1,28,28,1)
                model = build_cnn((28,28,1))
                # Treino
                history = model.fit(
                    x_train_cnn, y_train,
                    validation_data=(x_test_cnn, y_test),
                    epochs=epochs,
                    batch_size=batch_size,
                    verbose=0,
                    callbacks=[keras.callbacks.ProgbarLogger(count_mode="steps")]
                )
                model_path = os.path.join(DEFAULT_MODEL_DIR, f"cnn_emnist_epochs{epochs}.h5")
                model.save(model_path)
                st.success(f"Treinamento concluído. Modelo salvo em `{model_path}`")
                st.session_state["last_model_path"] = model_path
                st.session_state["last_model_type"] = "CNN"
                st.session_state["history"] = history.history

            # Mostrar gráficos do histórico
            hist = st.session_state.get("history", None)
            if hist:
                fig, ax = plt.subplots(1,2, figsize=(10,4))
                ax[0].plot(hist.get("accuracy", []), label="treino")
                ax[0].plot(hist.get("val_accuracy", []), label="val")
                ax[0].set_title("Acurácia")
                ax[0].legend()
                ax[1].plot(hist.get("loss", []), label="treino")
                ax[1].plot(hist.get("val_loss", []), label="val")
                ax[1].set_title("Loss")
                ax[1].legend()
                st.pyplot(fig)

        # Avaliar modelo salvo
        if eval_button:
            # verificar se há modelo salvo
            model_path = st.session_state.get("last_model_path", None)
            if not model_path or not os.path.exists(model_path):
                st.error("Nenhum modelo salvo foi encontrado. Treine um modelo antes de avaliar.")
            else:
                st.info(f"Avaliando modelo salvo: {model_path}")
                model = keras.models.load_model(model_path)
                if model_type == "DNN" or st.session_state.get("last_model_type") == "DNN":
                    x_test_eval = x_test.reshape(x_test.shape[0], -1)
                else:
                    x_test_eval = x_test.reshape(-1,28,28,1)
                preds = model.predict(x_test_eval, verbose=0)
                y_pred = np.argmax(preds, axis=1)
                y_true = y_test

                acc = accuracy_score(y_true, y_pred)
                st.write(f"**Acurácia (teste):** {acc:.4f}")

                # Matriz de confusão (plot)
                cm = confusion_matrix(y_true, y_pred)
                fig, ax = plt.subplots(figsize=(8,6))
                im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
                ax.figure.colorbar(im, ax=ax)
                ax.set(xticks=np.arange(len(LABELS)),
                       yticks=np.arange(len(LABELS)),
                       xticklabels=LABELS, yticklabels=LABELS,
                       title="Matriz de Confusão (teste)",
                       ylabel="Rótulo verdadeiro",
                       xlabel="Rótulo previsto")
                plt.setp(ax.get_xticklabels(), rotation=90, ha="right", rotation_mode="anchor")
                # Anotações
                thresh = cm.max() / 2.
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        ax.text(j, i, format(cm[i, j], "d"),
                                ha="center", va="center",
                                color="white" if cm[i, j] > thresh else "black")
                st.pyplot(fig)

                # Relatório resumido por classes (apenas primeiras 26 linhas)
                report = classification_report(y_true, y_pred, target_names=LABELS, zero_division=0, output_dict=True)
                st.subheader("Relatório por classe (exemplo)")
                # Mostrar tabela simples com precision/recall/f1-support para cada letra
                import pandas as pd
                df_report = pd.DataFrame(report).transpose()
                st.dataframe(df_report.loc[LABELS])  # só as classes A..Z

                # Botão para baixar modelo
                with open(model_path, "rb") as f:
                    bytes_data = f.read()
                    st.download_button(
                        label="📥 Baixar modelo salvo (.h5)",
                        data=bytes_data,
                        file_name=os.path.basename(model_path),
                        mime="application/octet-stream"
                    )

        # Previsão por upload do usuário
        if uploaded_file is not None:
            try:
                user_img = Image.open(uploaded_file).convert("RGB")
                st.subheader("Imagem enviada")
                st.image(user_img, width=200)

                arr = preprocess_user_image(user_img)  # 28x28x1 normalized
                # Precisamos carregar modelo salvo para predizer
                model_path = st.session_state.get("last_model_path", None)
                if not model_path or not os.path.exists(model_path):
                    st.warning("Nenhum modelo treinado encontrado para previsão. Treine um modelo primeiro.")
                else:
                    model = keras.models.load_model(model_path)
                    # Ajustar formato de entrada conforme tipo do modelo
                    if st.session_state.get("last_model_type") == "DNN":
                        inp = arr.reshape(1, -1)
                    else:
                        inp = arr.reshape(1,28,28,1)
                    probs = model.predict(inp, verbose=0)[0]
                    pred_idx = int(np.argmax(probs))
                    st.success(f"Predição: **{LABELS[pred_idx]}** (confiança: {probs[pred_idx]:.2f})")

                    # Mostrar barras de probabilidade (top 5)
                    top5_idx = np.argsort(probs)[-5:][::-1]
                    st.write("Top 5 predições:")
                    prob_table = {LABELS[i]: float(probs[i]) for i in top5_idx}
                    st.table(prob_table)
            except Exception as e:
                st.error("Erro ao processar imagem: " + str(e))

# ---------------------------
# Rodapé / dicas
# ---------------------------
st.markdown("---")
st.markdown(
    """
    **Dicas / Observações**:
    - O EMNIST é relativamente grande; o download pode demorar na primeira execução.
    - Se as letras previstas parecerem erradas, tente enviar imagens com contraste alto (fundo escuro e letra clara),
      ou desenhe a letra de forma centralizada.
    - Para usar GPU no treinamento, rode o Streamlit em uma máquina com GPU e TensorFlow com suporte a CUDA.
    """
)
