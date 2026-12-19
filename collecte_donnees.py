import csv
import time
import serial

# --- PARAMÈTRES À ADAPTER ---
PORT = "COM6"        # Remplacez par votre port ESP32 (ex: COM4, /dev/ttyUSB0)
BAUDRATE = 115200    # Doit correspondre au Serial.begin() dans Arduino
# ----------------------------

def enregistrer_csv(nom_fichier, duree_secondes):
    print(f"\nConnexion au port {PORT}...")
    with serial.Serial(PORT, BAUDRATE, timeout=1) as ser:
        time.sleep(2)  # Laisse l'ESP32 redémarrer proprement
        ser.reset_input_buffer()  # Vide les anciennes données en mémoire

        print(f"Enregistrement de '{nom_fichier}' pendant {duree_secondes} secondes...")
        debut = time.time()
        nb_lignes = 0

        with open(nom_fichier, mode="w", newline="", encoding="utf-8") as fichier:
            writer = csv.writer(fichier)
            writer.writerow(["valeur_adc"])  # En-tête de la colonne

            while (time.time() - debut) < duree_secondes:
                ligne = ser.readline().decode("utf-8", errors="ignore").strip()
                # On garde uniquement les nombres valides envoyés par l'ESP32
                if ligne.isdigit():
                    writer.writerow([int(ligne)])
                    nb_lignes += 1

    print(f"Terminé ! {nb_lignes} valeurs enregistrées dans '{nom_fichier}'.")

if __name__ == "__main__":
    print("=== COLLECTE DES DONNÉES TINYML ===")
    print("1 : Enregistrer normal.csv (60 secondes)")
    print("2 : Enregistrer anomalie.csv (30 secondes)")
    choix = input("Votre choix (1 ou 2) : ").strip()

    if choix == "1":
        input("Vérifiez que le moteur tourne LIBREMENT, puis appuyez sur Entrée...")
        enregistrer_csv("normal.csv", 60)
    elif choix == "2":
        input("Préparez-vous à FREINER légèrement la roue, puis appuyez sur Entrée...")
        enregistrer_csv("anomalie.csv", 30)
    else:
        print("Choix invalide. Relancez le script et tapez 1 ou 2.")