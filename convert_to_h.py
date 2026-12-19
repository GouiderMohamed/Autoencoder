nom_tflite = "autoencodeur_moteur.tflite" # remplacez par le nom exact de votre fichier
nom_h = "model_data.h"

with open(nom_tflite, "rb") as f:
    data = f.read()

with open(nom_h, "w") as f:
    f.write("const unsigned char model_data[] = {\n")
    for i, b in enumerate(data):
        f.write(f"0x{b:02x}, ")
        if (i + 1) % 12 == 0:
            f.write("\n")
    f.write(f"\n}};\nconst int model_data_len = {len(data)};\n")
print(f"Généré : {nom_h} ({len(data)} octets)")