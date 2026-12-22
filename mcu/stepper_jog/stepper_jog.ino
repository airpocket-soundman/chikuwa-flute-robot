// Bench test of the stepper actuator (NEMA11, 12 mm lead) on a TB6600 at 1/4 step, wired to the B board's J4:
//   PA0 -> PUL+   PA1 -> DIR+   PA3 -> ENA+   GND -> PUL- / DIR- / ENA-   (3V3 not used)
// Nothing moves until a line arrives on Serial1 (/dev/ttyHS1, 921600 baud):
//   ?                    who are you
//   J steps vel accel    move by `steps` microsteps (800 = one turn = 12 mm), top speed [steps/s], accel [steps/s^2]
//   O pos                this place is `pos` microsteps from the low end of the range (forgotten at a reset)
//   G pos vel accel      go to `pos`, cut to 0..STROKE; refused until O has been given.  Up = the high notes
//   R steps n vel accel  n round trips of `steps` from here without a rest, inside 0..STROKE (needs O)
//   D steps vel accel    the same train with the motor let go: checks the timing, nothing moves
//   W                    are the three wires on? (no motion, see wires())
//   S pul dir ena        hold the three outputs at 0 / 1, for a meter at the driver's terminals
//   X                    stop (during a move: down its ramp) and let the motor go
// A move is cut to MAX_STEPS and MAX_VEL.  TB6600: ENA with current through it lets the motor go, so PA3 low = on.
// The fan, the valve and the DC driver are held off: this sketch makes no sound but the motor's own.
#include <Arduino.h>
#include <stm32u5xx.h>

#define MAX_STEPS 9000L          // 135 mm
#define STROKE 8667L             // 130 mm: the range in use (RANGE_MM of scripts/yamabiko_stepper_web.py)
#define MAX_VEL 10000L           // 150 mm/s (750 rpm); the slide is rated for 80 mm/s = 5333

static uint32_t cyc_us;             // CPU cycles a microsecond, measured: micros() is too slow for 10000 steps/s
static long pos;                 // counted steps, not measured: a stall is not seen
static bool pos_known;

static void pin(uint8_t n, bool on) { GPIOA->BSRR = on ? (1u << n) : (1u << (n + 16)); }
static void enable(bool on) { pin(3, !on); }

static void mode(uint8_t n, uint8_t m) { GPIOA->MODER = (GPIOA->MODER & ~(3u << (2 * n))) | ((uint32_t)m << (2 * n)); }
static void pull(uint8_t n, uint8_t p) { GPIOA->PUPDR = (GPIOA->PUPDR & ~(3u << (2 * n))) | ((uint32_t)p << (2 * n)); }
static int level(uint8_t n) { return (GPIOA->IDR >> n) & 1; }

// Each pin is driven high and read (0: shorted to GND), then discharged and left on the 40 k pull-up: an open
// wire rises to 3.3 V and reads 1, the driver's opto-coupler LED to GND holds it near 1.1 V and it reads 0.
static void wires() {
  static const uint8_t pins[] = {0, 1, 3};
  static const char *const names[] = {"PUL", "DIR", "ENA"};
  char s[120];
  int k = 0;
  for (uint8_t i = 0; i < 3; i++) {
    uint8_t n = pins[i];
    pin(n, true);
    delay(2);
    int driven = level(n);
    pin(n, false);
    delay(2);
    int low = level(n);
    pull(n, 1);
    mode(n, 0);
    delay(5);
    int open = level(n);
    pull(n, 0);
    mode(n, 1);
    k += snprintf(s + k, sizeof(s) - k, "%s high:%d low:%d pullup:%d %s  ", names[i], driven, low, open,
                  !driven ? "SHORT-GND" : low ? "SHORT-3V3" : open ? "OPEN" : "connected");
  }
  enable(false);
  Serial1.println(s);
}

static bool jog(long steps, long vel, long accel, bool power, bool lone = true) {   // false: stopped by X
  bool up = steps > 0;
  long n = labs(steps);
  if (n > MAX_STEPS) n = MAX_STEPS;
  vel = constrain(vel, 50L, MAX_VEL);
  accel = constrain(accel, 100L, 3200000L);
  enable(power);
  pin(1, up);
  if (lone) delay(200);          // the driver wakes up and the rotor settles on a pole
  uint32_t t0 = millis(), next = DWT->CYCCNT, worst = 0;
  long i = 0;
  bool stopped = false;
  for (; i < n; i++) {
    long k = min(i, n - 1 - i) + 1;              // steps from the nearer end: v = sqrt(2 a k)
    float v = sqrtf(2.0f * accel * k);
    if (v > vel) v = vel;
    while ((int32_t)(DWT->CYCCNT - next) < 0) {}
    uint32_t late = DWT->CYCCNT - next;
    if (late > worst) worst = late;
    pin(0, true);
    uint32_t up_at = DWT->CYCCNT;
    while (DWT->CYCCNT - up_at < 10 * cyc_us) {}
    pin(0, false);
    next += (uint32_t)(1e6f * cyc_us / v);                // from the last step's due time, so delays do not add up
    if (!stopped && (i & 31) == 0 && Serial1.available() && Serial1.read() == 'X') {
      stopped = true;                            // down the ramp, not dead: a dead stop loses steps
      long left = (long)(v * v / (2.0f * accel));
      if (i + 1 + left < n) n = i + 1 + left;
    }
  }
  if (power) pos += up ? i : -i;
  if (!lone) return !stopped;
  char s[128];
  snprintf(s, sizeof(s), "DONE %ld of %ld in %lu ms, worst late %lu us, pos %ld%s", up ? i : -i, up ? n : -n,
           (unsigned long)(millis() - t0), (unsigned long)(worst / cyc_us), pos, pos_known ? "" : " (unknown)");
  Serial1.println(s);
  delay(200);
  enable(false);
  return !stopped;
}

void setup() {
  RCC->AHB2ENR1 |= RCC_AHB2ENR1_GPIOAEN;
  (void)RCC->AHB2ENR1;
  pin(0, false); pin(1, false); enable(false);
  static const uint8_t outs[] = {0, 1, 3}, off[] = {3, 6, 9, 10};    // PA0 / PA1 / PA3; D3 D6 D9 D10
  for (uint8_t n : outs) GPIOA->MODER = (GPIOA->MODER & ~(3u << (2 * n))) | (1u << (2 * n));
  for (uint8_t p : off) { pinMode(p, OUTPUT); digitalWrite(p, LOW); }
  Serial1.begin(921600);
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
  uint32_t m = millis();
  while (millis() == m) {}
  uint32_t c = DWT->CYCCNT;
  m = millis();
  while (millis() - m < 100) {}
  cyc_us = (DWT->CYCCNT - c + 50000) / 100000;
}

void loop() {
  static char line[64];
  static uint8_t len;
  while (Serial1.available()) {
    char c = Serial1.read();
    if (c != '\n') { if (len < sizeof(line) - 1) line[len++] = c; else len = 0; continue; }
    line[len] = 0;
    len = 0;
    long s, n, v, a;
    int p, d, e;
    if (line[0] == '?') { Serial1.print("stepper_jog, cycles/us "); Serial1.println(cyc_us); }
    else if (line[0] == 'X') { enable(false); Serial1.println("OFF"); }
    else if (line[0] == 'W') wires();
    else if (sscanf(line, "O %ld", &s) == 1) { pos = s; pos_known = true; Serial1.println("ORIGIN SET"); }
    else if (sscanf(line, "G %ld %ld %ld", &s, &v, &a) == 3) {
      s = constrain(s, 0L, STROKE);
      if (!pos_known) Serial1.println("NO ORIGIN");
      else if (s == pos) Serial1.println("THERE");
      else jog(s - pos, v, a, true);
    }
    else if (sscanf(line, "S %d %d %d", &p, &d, &e) == 3) { pin(0, p); pin(1, d); pin(3, e); Serial1.println("HELD"); }
    else if (sscanf(line, "J %ld %ld %ld", &s, &v, &a) == 3 && s != 0) jog(s, v, a, true);
    else if (sscanf(line, "R %ld %ld %ld %ld", &s, &n, &v, &a) == 4) {
      if (!pos_known || pos + s < 0 || pos + s > STROKE || n < 1 || n > 50) { Serial1.println("OUT OF RANGE"); continue; }
      enable(true);
      delay(200);
      uint32_t t = millis();
      for (long k = 0; k < n; k++) if (!jog(s, v, a, true, false) || !jog(-s, v, a, true, false)) break;
      t = millis() - t;
      delay(200);
      enable(false);
      char o[80];
      snprintf(o, sizeof(o), "DONE %ld round trips, %lu ms one way, pos %ld", n, (unsigned long)(t / (2 * n)), pos);
      Serial1.println(o);
    }
    else if (sscanf(line, "D %ld %ld %ld", &s, &v, &a) == 3 && s != 0) jog(s, v, a, false);
    else Serial1.println("BAD");
  }
}
