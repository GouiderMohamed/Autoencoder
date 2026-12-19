import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

tf.keras.utils.set_random_seed(42)

# --- PARAMÈTRES ---------------------------------------------------------
# Le signal normal est périodique : un cycle ≈ 68 échantillons.
# La fenêtre doit contenir AU MOINS un cycle complet, sinon le modèle ne voit
# qu'un bout de cycle (avec 50 échantillons, il manquait ~25 % de la forme).
WINDOW_SIZE = 68
STEP = 2               # Pas de glissement (plus petit = plus de fenêtres, car peu de données)
EPOCHS = 150           # Max, l'EarlyStopping arrêtera avant si besoin
BATCH_SIZE = 32
SEUIL_K = 3            # seuil = moyenne + K * écart-type des erreurs normales
# ------------------------------------------------------------------------


def creer_fenetres(data, window_size=WINDOW_SIZE, step=STEP):
    """Découpe un signal 1D en fenêtres glissantes."""
    return np.array([data[i:i + window_size]
                     for i in range(0, len(data) - window_size + 1, step)])


# 1. Chargement
df_norm = pd.read_csv("normal.csv")
df_anom = pd.read_csv("anomalie.csv")
sig_norm = df_norm["valeur_adc"].values.astype(float).reshape(-1, 1)   # TOUT le signal normal (6000 pts)
sig_anom = df_anom["valeur_adc"].values.astype(float).reshape(-1, 1)

# 2. Séparation train / validation AVANT le fenêtrage (sinon des fenêtres qui se
#    chevauchent se retrouvent des deux côtés => validation trop optimiste)
cut = int(0.8 * len(sig_norm))
sig_train, sig_val = sig_norm[:cut], sig_norm[cut:]

# 3. Normalisation 0-1 ajustée UNIQUEMENT sur le train normal
scaler = MinMaxScaler()
tr = scaler.fit_transform(sig_train).flatten()
va = scaler.transform(sig_val).flatten()
an = scaler.transform(sig_anom).flatten()

# 4. Fenêtrage
X_train = creer_fenetres(tr)
X_val = creer_fenetres(va)
X_anom = creer_fenetres(an)

print(f"Fenêtres entraînement (normal) : {X_train.shape}")
print(f"Fenêtres validation   (normal) : {X_val.shape}")
print(f"Fenêtres test       (anomalie) : {X_anom.shape}")

# 5. Autoencodeur (reste léger pour ESP32)
autoencoder = models.Sequential([
    layers.Input(shape=(WINDOW_SIZE,)),
    layers.Dense(32, activation="relu"),
    layers.Dense(8, activation="relu"),      # goulot d'étranglement
    layers.Dense(32, activation="relu"),
    layers.Dense(WINDOW_SIZE, activation="linear"),
])
autoencoder.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
autoencoder.summary()

# 6. Entraînement sur le normal uniquement
history = autoencoder.fit(
    X_train, X_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_val, X_val),
    callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=15,
                                       restore_best_weights=True)],
    verbose=2,
)

# 7. Erreurs de reconstruction
def mse_par_fenetre(X):
    return np.mean(np.square(X - autoencoder.predict(X, verbose=0)), axis=1)

mse_train = mse_par_fenetre(X_train)
mse_val = mse_par_fenetre(X_val)
mse_anom = mse_par_fenetre(X_anom)

# Seuil calculé sur train + val (normal) : plus d'échantillons => seuil plus stable
mse_normal = np.concatenate([mse_train, mse_val])
seuil = np.mean(mse_normal) + SEUIL_K * np.std(mse_normal)

print("\n=== RÉSULTATS ===")
print(f"MSE Normal (moyenne / max)   : {mse_val.mean():.5f} / {mse_val.max():.5f}")
print(f"MSE Anomalie (moyenne / max) : {mse_anom.mean():.5f} / {mse_anom.max():.5f}")
print(f"Seuil d'alerte calculé       : {seuil:.5f}")
print(f"Fenêtres anomalie signalées  : {np.mean(mse_anom > seuil) * 100:.1f} %")
print(f"Taux de faux positifs (val)  : {np.mean(mse_val > seuil) * 100:.1f} %")

# 8. Export TFLite (float32 + int8 pour l'ESP32)
converter = tf.lite.TFLiteConverter.from_keras_model(autoencoder)
tflite_fp32 = converter.convert()
open("autoencodeur_moteur.tflite", "wb").write(tflite_fp32)

def repr_data():
    for x in X_train[::5]:
        yield [x.reshape(1, -1).astype(np.float32)]

conv8 = tf.lite.TFLiteConverter.from_keras_model(autoencoder)
conv8.optimizations = [tf.lite.Optimize.DEFAULT]
conv8.representative_dataset = repr_data
tflite_int8 = conv8.convert()
open("autoencodeur_moteur_int8.tflite", "wb").write(tflite_int8)
print(f"\nTFLite float32 : {len(tflite_fp32)} octets | int8 : {len(tflite_int8)} octets")

# Paramètres à recopier côté ESP32 (normalisation + seuil)
with open("params_esp32.h", "w") as f:
    f.write(f"#define WINDOW_SIZE {WINDOW_SIZE}\n")
    f.write(f"#define ADC_MIN {scaler.data_min_[0]:.1f}f\n")
    f.write(f"#define ADC_MAX {scaler.data_max_[0]:.1f}f\n")
    f.write(f"#define SEUIL_MSE {seuil:.6f}f\n")
print("Paramètres exportés : params_esp32.h")

# 9. Visualisation
fig, axes = plt.subplots(3, 1, figsize=(13, 11))

axes[0].plot(history.history["loss"], label="Train MSE")
axes[0].plot(history.history["val_loss"], label="Val MSE")
axes[0].set_title("Courbe d'entraînement"); axes[0].set_xlabel("Époque")
axes[0].set_ylabel("MSE"); axes[0].set_yscale("log"); axes[0].legend(); axes[0].grid(alpha=.3)

bins = np.linspace(0, max(mse_anom.max(), mse_val.max()), 60)
axes[1].hist(mse_val, bins=bins, alpha=.7, color="tab:blue", label="Normal (validation)")
axes[1].hist(mse_anom, bins=bins, alpha=.7, color="tab:red", label="Anomalie")
axes[1].axvline(seuil, color="black", ls="--", lw=2, label=f"Seuil ({seuil:.4f})")
axes[1].set_title("Distribution des erreurs MSE"); axes[1].set_xlabel("Erreur MSE")
axes[1].set_ylabel("Nombre de fenêtres"); axes[1].legend(); axes[1].grid(alpha=.3)

# Erreur dans le temps sur le signal anormal (montre OÙ l'anomalie est détectée)
t_win = np.arange(len(mse_anom)) * STEP
axes[2].plot(sig_anom.flatten(), color="gray", lw=.8, label="Signal anomalie (ADC)")
ax2 = axes[2].twinx()
ax2.plot(t_win + WINDOW_SIZE // 2, mse_anom, color="tab:red", lw=1, label="MSE")
ax2.axhline(seuil, color="black", ls="--")
ax2.set_ylabel("MSE")
axes[2].set_title("Détection dans le temps (anomalie.csv)"); axes[2].set_xlabel("Échantillon")
axes[2].grid(alpha=.3)

plt.tight_layout()
plt.savefig("resultats_autoencodeur.png", dpi=150)