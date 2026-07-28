/*
 * Edge AI Spatial Hazard Detector — Phase 2 Haptic Feedback Firmware
 * =================================================================
 *
 * Receives spatial hazard packets from the Python vision engine over USB
 * serial and drives three vibration motors corresponding to the LEFT, CENTER
 * and RIGHT spatial channels.
 *
 *   host -> mcu   $HZ,<seq>,<L>,<C>,<R>*<CK>          zone severities
 *   host -> mcu   $MT,<seq>,<dist_m>,<bearing>*<CK>   DC throttle (Phase 4)
 *   mcu  -> host  $RDY,<version>*<CK>   once at boot
 *                 $OK,<seq>*<CK>        packet applied
 *                 $ERR,<code>*<CK>      packet rejected
 *
 * Severity levels 0..3 map to CLEAR / FAR / MID / NEAR.
 *
 * Phase 4 — single-DC-motor throttle. $MT carries the distance (decimal
 * metres) and bearing (signed integer degrees, informational) of the single
 * closest hazard. Distance maps to PWM on D3: 0 duty at or beyond 3.0 m,
 * then a linear ramp to 255 at contact. Both packet types may share the
 * wire; a build wired for only one simply never sees the other's effect.
 *
 * SAFETY — the failsafe is the most important behaviour in this file.
 * If no valid packet arrives for FAILSAFE_MS, every motor is driven to zero —
 * the three zone channels and the DC throttle alike.
 * A silent host must never leave a stale "path is clear" indication asserted,
 * and it must never leave a motor latched on. The failure mode has to be
 * "no information", never "wrong information".
 *
 * Wiring (Arduino Uno / Nano)
 * ---------------------------
 *   D3  -> single DC motor driver input (PWM, timer2) — Phase 4 throttle
 *   D9  -> LEFT   motor driver input   (PWM, timer1)
 *   D10 -> CENTER motor driver input   (PWM, timer1)
 *   D11 -> RIGHT  motor driver input   (PWM, timer2)
 *   D13 -> onboard LED, lit while any channel is active
 *
 * Drive each motor through a transistor/MOSFET (e.g. 2N2222 or a DRV2605L
 * breakout) with a flyback diode across the motor. An ERM/LRA pulls well over
 * the 40 mA an ATmega pin can source — driving one directly from a GPIO will
 * damage the pin.
 */

#include <Arduino.h>

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

static const char    FW_VERSION[]   = "1.1.0";
static const long    BAUD_RATE      = 115200;

static const uint8_t PIN_LEFT       = 9;
static const uint8_t PIN_CENTER     = 10;
static const uint8_t PIN_RIGHT      = 11;
static const uint8_t PIN_DC_MOTOR   = 3;    // Phase 4 single-motor throttle
static const uint8_t PIN_STATUS     = 13;

// Phase 4 throttle curve: rest at or beyond FULL_SCALE metres, linear ramp
// to 255 duty at contact. Must match throttle_pwm() in edge_detector.py —
// the host self-test asserts that reference implementation at the same
// boundaries (3.0 m -> 0, 1.5 m -> 128, 0.0 m -> 255).
static const float THROTTLE_FULL_SCALE_M = 3.0f;

// Kill all output if the host goes quiet for this long. Must exceed the host
// keepalive interval (500 ms) with margin, or a healthy link trips the failsafe.
static const unsigned long FAILSAFE_MS = 1000;

// PWM duty per severity level. Values are not linear in level: perceived
// vibration intensity is roughly logarithmic in amplitude, and most ERM motors
// will not overcome static friction below ~25% duty, so CLEAR jumps straight
// from 0 to a duty that can actually be felt.
static const uint8_t DUTY_FOR_SEVERITY[4] = {
  0,     // 0 CLEAR — off
  70,    // 1 FAR   — gentle awareness pulse
  140,   // 2 MID   — clearly perceptible
  255    // 3 NEAR  — maximum urgency
};

// Pulse cadence per severity, in milliseconds (0 = continuous). Distinct
// rhythms let the wearer tell urgency apart without interpreting amplitude,
// which is much harder to judge through clothing and while moving.
static const unsigned int PULSE_PERIOD_MS[4] = { 0, 900, 400, 0 };

static const uint8_t MAX_LINE = 48;

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

static const uint8_t PINS[3] = { PIN_LEFT, PIN_CENTER, PIN_RIGHT };

static uint8_t       gSeverity[3]  = { 0, 0, 0 };
static uint8_t       gDcDuty       = 0;      // Phase 4 DC motor duty
static unsigned long gLastPacketMs = 0;
static bool          gFailsafe     = true;   // start safe: nothing heard yet

static char    gLine[MAX_LINE];
static uint8_t gLineLen = 0;

// ---------------------------------------------------------------------------
// Protocol helpers
// ---------------------------------------------------------------------------

/* XOR of every character between '$' and '*', NMEA-0183 style. */
static uint8_t checksumOf(const char *payload, uint8_t len) {
  uint8_t acc = 0;
  for (uint8_t i = 0; i < len; i++) {
    acc ^= (uint8_t)payload[i];
  }
  return acc;
}

static void sendFramed(const char *payload) {
  uint8_t ck = checksumOf(payload, (uint8_t)strlen(payload));
  Serial.print('$');
  Serial.print(payload);
  Serial.print('*');
  if (ck < 0x10) {
    Serial.print('0');
  }
  Serial.println(ck, HEX);
}

static void sendAck(unsigned int seq) {
  char buf[16];
  snprintf(buf, sizeof(buf), "OK,%u", seq);
  sendFramed(buf);
}

static void sendError(uint8_t code) {
  char buf[12];
  snprintf(buf, sizeof(buf), "ERR,%u", code);
  sendFramed(buf);
}

// ---------------------------------------------------------------------------
// Motor output
// ---------------------------------------------------------------------------

/*
 * Apply the current severities to the motors. Called every loop iteration so
 * that pulse cadence is generated continuously rather than only on packet
 * arrival — otherwise a steady hazard state would produce one pulse and then
 * sit silent.
 */
static void driveMotors() {
  bool anyActive = false;
  unsigned long now = millis();

  for (uint8_t i = 0; i < 3; i++) {
    uint8_t sev = gFailsafe ? 0 : gSeverity[i];
    uint8_t duty = DUTY_FOR_SEVERITY[sev];

    unsigned int period = PULSE_PERIOD_MS[sev];
    if (duty > 0 && period > 0) {
      // Square-wave gate: on for the first half of each period.
      if ((now % period) >= (period / 2)) {
        duty = 0;
      }
    }
    analogWrite(PINS[i], duty);
    if (sev > 0) {
      anyActive = true;
    }
  }

  // Phase 4 single DC motor: continuous throttle, no pulse gating — the
  // rev speed itself is the signal.
  uint8_t dc = gFailsafe ? 0 : gDcDuty;
  analogWrite(PIN_DC_MOTOR, dc);
  if (dc > 0) {
    anyActive = true;
  }

  digitalWrite(PIN_STATUS, anyActive ? HIGH : LOW);
}

static void allStop() {
  for (uint8_t i = 0; i < 3; i++) {
    gSeverity[i] = 0;
    analogWrite(PINS[i], 0);
  }
  gDcDuty = 0;
  analogWrite(PIN_DC_MOTOR, 0);
  digitalWrite(PIN_STATUS, LOW);
}

/* Distance (metres) -> PWM duty. Mirrors throttle_pwm() on the host. */
static uint8_t dutyForDistance(float d_m) {
  if (d_m >= THROTTLE_FULL_SCALE_M || d_m < 0.0f) {
    return 0;
  }
  float duty = 255.0f * (THROTTLE_FULL_SCALE_M - d_m) / THROTTLE_FULL_SCALE_M;
  if (duty < 0.0f)   duty = 0.0f;
  if (duty > 255.0f) duty = 255.0f;
  return (uint8_t)(duty + 0.5f);
}

// ---------------------------------------------------------------------------
// Packet parsing
// ---------------------------------------------------------------------------

/*
 * Parse and apply one complete line. Returns true if the packet was valid.
 *
 * Every field is validated before anything reaches a motor: a corrupt packet
 * must never be able to latch an output on.
 */
static bool handleLine(char *line, uint8_t len) {
  if (len < 8 || line[0] != '$') {
    sendError(1);                       // framing
    return false;
  }

  char *star = strchr(line, '*');
  if (star == NULL || (star - line) < 2) {
    sendError(2);                       // no checksum delimiter
    return false;
  }

  *star = '\0';
  const char *payload = line + 1;
  const char *ckText  = star + 1;

  uint8_t expected = checksumOf(payload, (uint8_t)strlen(payload));
  uint8_t received = (uint8_t)strtol(ckText, NULL, 16);
  if (expected != received) {
    sendError(3);                       // checksum mismatch
    return false;
  }

  if (strncmp(payload, "HZ,", 3) == 0) {
    unsigned int seq = 0, l = 0, c = 0, r = 0;
    if (sscanf(payload + 3, "%u,%u,%u,%u", &seq, &l, &c, &r) != 4) {
      sendError(5);                     // malformed fields
      return false;
    }
    if (l > 3 || c > 3 || r > 3) {
      sendError(6);                     // severity out of range
      return false;
    }

    gSeverity[0] = (uint8_t)l;
    gSeverity[1] = (uint8_t)c;
    gSeverity[2] = (uint8_t)r;
    gLastPacketMs = millis();
    gFailsafe = false;

    sendAck(seq);
    return true;
  }

  if (strncmp(payload, "MT,", 3) == 0) {
    // Phase 4 throttle: $MT,<seq>,<dist_m>,<bearing>. Parsed field by field
    // with strtoul/strtod because floating-point sscanf is compiled out of
    // avr-libc by default.
    char *p = (char *)payload + 3;
    char *end = NULL;

    unsigned long seq = strtoul(p, &end, 10);
    if (end == p || *end != ',') {
      sendError(5);
      return false;
    }
    p = end + 1;
    float dist = (float)strtod(p, &end);
    if (end == p || *end != ',') {
      sendError(5);
      return false;
    }
    p = end + 1;
    long bearing = strtol(p, &end, 10);
    if (end == p || *end != '\0') {
      sendError(5);
      return false;
    }
    if (dist < 0.0f || bearing < -180 || bearing > 180) {
      sendError(6);                     // fields out of range
      return false;
    }
    (void)bearing;                      // informational for a single motor

    gDcDuty = dutyForDistance(dist);
    gLastPacketMs = millis();
    gFailsafe = false;

    sendAck((unsigned int)seq);
    return true;
  }

  sendError(4);                         // unknown message type
  return false;
}

/* Accumulate serial bytes into a line buffer without ever blocking. */
static void pumpSerial() {
  while (Serial.available() > 0) {
    char ch = (char)Serial.read();

    if (ch == '\r') {
      continue;
    }
    if (ch == '\n') {
      if (gLineLen > 0) {
        gLine[gLineLen] = '\0';
        handleLine(gLine, gLineLen);
        gLineLen = 0;
      }
      continue;
    }
    if (gLineLen < (MAX_LINE - 1)) {
      gLine[gLineLen++] = ch;
    } else {
      // Overlong line: drop it rather than let it wrap into the next packet.
      gLineLen = 0;
      sendError(7);
    }
  }
}

// ---------------------------------------------------------------------------
// Arduino entry points
// ---------------------------------------------------------------------------

void setup() {
  for (uint8_t i = 0; i < 3; i++) {
    pinMode(PINS[i], OUTPUT);
    analogWrite(PINS[i], 0);
  }
  pinMode(PIN_DC_MOTOR, OUTPUT);
  analogWrite(PIN_DC_MOTOR, 0);
  pinMode(PIN_STATUS, OUTPUT);
  digitalWrite(PIN_STATUS, LOW);

  Serial.begin(BAUD_RATE);
  while (!Serial && millis() < 3000) {
    ;  // wait for USB CDC on native-USB boards, but never hang forever
  }

  char banner[24];
  snprintf(banner, sizeof(banner), "RDY,%s", FW_VERSION);
  sendFramed(banner);

  gLastPacketMs = millis();
  gFailsafe = true;   // remain silent until the host actually says something
}

void loop() {
  pumpSerial();

  // Failsafe: the host has gone quiet, so stop asserting anything.
  if (!gFailsafe && (millis() - gLastPacketMs) > FAILSAFE_MS) {
    gFailsafe = true;
    allStop();
    sendError(8);     // host timeout
  }

  driveMotors();
}
