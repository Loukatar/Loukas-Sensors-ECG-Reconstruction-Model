// ============================================================================
// AD8232 single-lead ECG -> 10 s at 500 Hz -> USB serial (to the Jetson)
// ============================================================================
// Wiring (SparkFun-style AD8232 board):
//   OUTPUT -> A0      LO+ -> D10      LO- -> D11      3.3V -> 3.3V      GND -> GND
// Electrodes:  Lead I : RA (right arm) + LA (left arm),  RL = reference
//              Lead II: RA (right arm) + LL (left leg),  RL = reference  (stronger signal)
//
// Protocol: the Jetson sends 'R' -> the board streams exactly N_SAMPLES lines
//   "<adc>,<leadoff>\n"   (adc = raw ADC count, leadoff = 1 if an electrode is off)
// followed by "END". Sampling is paced with micros() at exactly 500 Hz.
// Upload with the Arduino IDE, then CLOSE the Serial Monitor (the Python script
// needs the port).

const int ECG_PIN       = A0;
const int LO_PLUS_PIN   = 10;
const int LO_MINUS_PIN  = 11;
const unsigned long FS  = 500;                    // Hz - the model's training rate
const unsigned long N_SAMPLES = 10UL * FS;        // 10 seconds
const unsigned long PERIOD_US = 1000000UL / FS;   // 2000 us

void setup() {
  Serial.begin(115200);
  pinMode(LO_PLUS_PIN, INPUT);
  pinMode(LO_MINUS_PIN, INPUT);
  Serial.println("READY");
}

void record() {
  unsigned long next = micros();
  for (unsigned long i = 0; i < N_SAMPLES; i++) {
    while ((long)(micros() - next) < 0) { }       // wait for the next 2 ms tick
    next += PERIOD_US;
    int adc = analogRead(ECG_PIN);
    int leadoff = (digitalRead(LO_PLUS_PIN) == HIGH || digitalRead(LO_MINUS_PIN) == HIGH) ? 1 : 0;
    Serial.print(adc);
    Serial.print(',');
    Serial.println(leadoff);
  }
  Serial.println("END");
}

void loop() {
  if (Serial.available() > 0) {
    char c = Serial.read();
    if (c == 'R') record();
  }
}
