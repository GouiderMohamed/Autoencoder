# Détection d'anomalies sur moteur DC par TinyML (ESP32)

Un système embarqué de **maintenance prédictive en temps réel** fonctionnant de manière 100 % autonome sur un microcontrôleur **ESP32**. Il utilise un réseau de neurones **autoencodeur** (TensorFlow Lite Micro) pour surveiller la rotation d'un moteur DC équipé d'une roue à rayons à l'aide d'un simple capteur optique (LDR), sans connexion Internet ni serveur externe.

---

## 🎯 Principe de fonctionnement

1. **Acquisition optique (100 Hz)** : Une photorésistance (LDR) placée face à une source lumineuse mesure en continu les variations d'intensité créées par le passage des rayons de la roue (100 mesures/seconde, soit une mesure toutes les 10 ms).
2. **Fenêtrage glissant** : Les valeurs ADC brutes sont normalisées à l'aide des bornes d'entraînement (`ADC_MIN`, `ADC_MAX`) et stockées dans un tampon circulaire de **68 échantillons** (~0,68 s).
3. **Inférence TinyML embarquée** : Toutes les 10 nouvelles mesures (~100 ms), l'autoencodeur (`float32`) tente de reconstruire la fenêtre de signal.
   * **Rotation normale** : Le signal est bien reconnu → l'erreur de reconstruction (**MSE**) reste basse (`~0.001` à `0.005`).
   * **Anomalie (freinage, frottement, blocage)** : Le signal diverge de la normale → la **MSE** augmente fortement (pics à `0.010` – `0.025+`, et jusqu'à `0.20` lors d'un blocage complet).
4. **Alerte avec anti-rebond** : Si la MSE dépasse le seuil défini pendant **3 fenêtres consécutives**, l'ESP32 allume la LED d'alerte (`GPIO2`) et signale `[ANOMALIE !]` sur le port série.

---

## 🛠️ Matériel et câblage

* **Microcontrôleur** : ESP32
* **Actionneur** : Moteur DC avec roue à rayons
* **Driver moteur** : L298N
* **Capteur** : Photorésistance (LDR) en pont diviseur de tension + source lumineuse (torche)

| Composant | Broche ESP32 | Rôle |
| :--- | :--- | :--- |
| LDR | `GPIO34` | Entrée analogique (lecture du signal optique) |
| LED d'alerte | `GPIO2` | LED intégrée (allumée si anomalie confirmée) |
| L298N — `IN3` | `GPIO16` | Sens de rotation du moteur |
| L298N — `IN4` | `GPIO17` | Sens de rotation du moteur |
| L298N — `ENB` | `GPIO18` | Contrôle de vitesse (PWM, 0–255) |

---

## 📁 Structure du dépôt

```text
├── Firmware/
│   ├── Firmware.ino          # Code Arduino principal (moteur + inférence TinyML)
│   ├── model_data.h          # Modèle autoencodeur TFLite converti en tableau C++
│   └── params_esp32.h        # Paramètres (WINDOW_SIZE, ADC_MIN, ADC_MAX, SEUIL_MSE)
├── data/
│   ├── normal.csv            # Données d'entraînement (rotation normale, ~60 s)
│   └── anomalie.csv          # Données de test (freinages / blocages, ~30 s)
├── scripts/
│   ├── collecte_donnees.py   # Script Python pour enregistrer les CSV via le port série
│   └── train_autoencoder.py  # Entraînement Keras, évaluation et export TFLite
├── resultats_autoencodeur.png
└── README.md
```

---

## ⚙️ Prérequis logiciels

### Côté ESP32 (Arduino IDE)
* Package de cartes **esp32** installé via le Gestionnaire de cartes.
* Bibliothèque **`Chirale_TensorFlowLite`** (utilisée pour éviter les erreurs de compilation de `TensorFlowLite_ESP32@1.0.0` avec les versions récentes du compilateur GCC ESP32).

### Côté PC (Python)
```bash
pip install numpy pandas matplotlib tensorflow pyserial
```

---

## 🚀 Installation et utilisation

### 1. Collecte des données
1. Téléversez un croquis Arduino simple qui fait tourner le moteur et envoie uniquement `analogRead(34)` toutes les 10 ms via `Serial.println()`.
2. Fermez le Moniteur Série d'Arduino IDE.
3. Exécutez `collecte_donnees.py` (adaptez le port `COM`) pour enregistrer :
   * `normal.csv` (60 secondes de rotation normale),
   * `anomalie.csv` (30 secondes avec des freinages/blocages manuels).

### 2. Entraînement et export du modèle
Lancez le script d'entraînement sur PC pour générer :
* `autoencodeur_moteur.tflite` (`float32`),
* `model_data.h` (tableau C++ prêt à embarquer),
* `params_esp32.h` (paramètres de normalisation et seuil MSE),
* `resultats_autoencodeur.png` (courbe de perte, distribution MSE et détection temporelle).

### 3. Déploiement sur l'ESP32
1. Placez `Firmware.ino`, `model_data.h` et `params_esp32.h` dans le même dossier Arduino.
2. Téléversez le code sur l'ESP32.
3. Ouvrez le **Moniteur Série à 115200 bauds** :
   ```text
   === DEMARRAGE TINYML ESP32 ===
   Modele charge ! Fenetre = 68
   Seuil MSE = 0.006000
   Arena utilisee (octets) = 1224
   MSE:0.002154 | Seuil:0.006000 -> OK
   MSE:0.014955 | Seuil:0.006000 -> suspect
   MSE:0.018929 | Seuil:0.006000 -> [ANOMALIE !]
   ```

---

## 📊 Résultats

![Résultats de l'autoencodeur](resultats_autoencodeur.png)

* **Apprentissage** : La `Train MSE` et la `Val MSE` convergent proprement jusqu'à `~0.0014` en 150 époques sans surapprentissage.
* **Empreinte mémoire** : Seulement **1 224 octets** utilisés dans le `tensor_arena` (alloué à 16 Ko).
* **Seuil retenu en temps réel** : `SEUIL_MSE = 0.0060f` afin d'éviter les fausses alertes dues aux micro-variations de lumière tout en détectant instantanément chaque ralentissement ou blocage.

---

## ⚠️ Remarque pratique
La photorésistance (LDR) étant très sensible à l'éclairage ambiant, veillez à **fixer solidement la source lumineuse et la LDR** par rapport à la roue avant la collecte de données et à conserver le même alignement lors de l'inférence.