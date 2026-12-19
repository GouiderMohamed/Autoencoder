#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "params_esp32.h"   // WINDOW_SIZE, ADC_MIN, ADC_MAX, SEUIL_MSE
#include "model_data.h"     // model_data[] (issu du .tflite FLOAT32)

// --- BROCHES CAPTEUR & LED ---
const int LDR_PIN = 34;
const int LED_ALERTE = 2;

// --- BROCHES MOTEUR (L298N) ---
const int IN3 = 16;
const int IN4 = 17;
const int ENB = 18;
const int VITESSE_MOTEUR = 255;                // 0 à 255 (255 = vitesse max)

const unsigned long SAMPLE_INTERVAL_MS = 10;   // 100 Hz
const int INFER_EVERY = 10;                    // inférence toutes les 10 mesures (~100 ms)
const int ALERTE_CONSECUTIVES = 3;             // fenêtres anormales de suite avant alerte

constexpr int kTensorArenaSize = 16 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

tflite::AllOpsResolver resolver;
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

float window_buffer[WINDOW_SIZE];   // tampon circulaire
float window_copy[WINDOW_SIZE];     // copie chronologique, sert au calcul du MSE
int sample_index = 0;
int samples_since_infer = 0;
bool buffer_full = false;
int anomalies_consecutives = 0;
unsigned long last_sample_time = 0;

void setup() {
  Serial.begin(115200);
  pinMode(LED_ALERTE, OUTPUT);
  digitalWrite(LED_ALERTE, LOW);

  // Configuration et démarrage du moteur
  pinMode(IN3, OUTPUT);
  pinMode(IN4, OUTPUT);
  pinMode(ENB, OUTPUT);
  digitalWrite(IN3, HIGH);
  digitalWrite(IN4, LOW);
  analogWrite(ENB, VITESSE_MOTEUR);

  delay(1000);

  Serial.println("=== DEMARRAGE TINYML ESP32 ===");

  model = tflite::GetModel(model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("ERREUR : version du schema TFLite incompatible !");
    while (1);
  }

  static tflite::MicroInterpreter static_interpreter(
    model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("ERREUR : AllocateTensors() a echoue !");
    while (1);
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

  if (input->type != kTfLiteFloat32) {
    Serial.println("ERREUR : le modele n'est pas float32 !");
    while (1);
  }

  Serial.print("Modele charge ! Fenetre = "); Serial.println(WINDOW_SIZE);
  Serial.print("Seuil MSE = "); Serial.println(SEUIL_MSE, 6);
  Serial.print("Arena utilisee (octets) = "); Serial.println(interpreter->arena_used_bytes());

  last_sample_time = millis();
}

void loop() {
  unsigned long now = millis();
  if (now - last_sample_time < SAMPLE_INTERVAL_MS) return;
  last_sample_time += SAMPLE_INTERVAL_MS;   // pas de dérive

  // 1. Lecture + normalisation (SANS clamp, comme à l'entraînement)
  int raw_adc = analogRead(LDR_PIN);
  window_buffer[sample_index] = (raw_adc - ADC_MIN) / (ADC_MAX - ADC_MIN);

  sample_index++;
  if (sample_index >= WINDOW_SIZE) {
    sample_index = 0;
    buffer_full = true;
  }
  samples_since_infer++;

  // 2. Inférence toutes les INFER_EVERY mesures, une fois la fenêtre pleine
  if (!buffer_full || samples_since_infer < INFER_EVERY) return;
  samples_since_infer = 0;

  // Fenêtre dans l'ordre chronologique (le plus ancien est à sample_index)
  for (int i = 0; i < WINDOW_SIZE; i++) {
    window_copy[i] = window_buffer[(sample_index + i) % WINDOW_SIZE];
    input->data.f[i] = window_copy[i];
  }

  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("ERREUR : Invoke() a echoue !");
    return;
  }

  // 3. MSE : on compare la SORTIE à notre copie, pas au tenseur d'entrée
  float mse = 0.0f;
  for (int i = 0; i < WINDOW_SIZE; i++) {
    float diff = window_copy[i] - output->data.f[i];
    mse += diff * diff;
  }
  mse /= WINDOW_SIZE;

  // 4. Décision avec anti-rebond
  if (mse > SEUIL_MSE) {
    if (anomalies_consecutives < ALERTE_CONSECUTIVES) anomalies_consecutives++;
  } else {
    anomalies_consecutives = 0;
  }
  bool alerte = (anomalies_consecutives >= ALERTE_CONSECUTIVES);
  digitalWrite(LED_ALERTE, alerte ? HIGH : LOW);

  Serial.print("MSE:"); Serial.print(mse, 6);
  Serial.print(" | Seuil:"); Serial.print(SEUIL_MSE, 6);
  Serial.println(alerte ? " -> [ANOMALIE !]" : (mse > SEUIL_MSE ? " -> suspect" : " -> OK"));
}