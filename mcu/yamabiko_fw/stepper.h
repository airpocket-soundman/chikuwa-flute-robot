// Stepper actuator of Yamabiko No.1, prepared 2026-12-14, on the bench without the plunger 2026-12-22
// (a TB6600 at 1/4 step, 0.5 A; where the text below says TMC2209, see the top of docs/stepper.md): the brushed DC linear
// actuator wears out from the repeated direction reversals a play is made of, so it is to be replaced by
// a NEMA11 on a 12 mm pitch trapezoidal screw (T-type CNC slide, MGN8H block, 6.5 Ncm holding torque).
//
// Nothing here runs unless ACT_STEPPER is defined: the file is included, compiled and reviewed while the
// DC motor is still the one fitted, so that the switch is a one-line change and not a rewrite.
//
// Pins (the B board's J4, an XH 5-way already brought out to the MCU side at 3.3 V, no shield rework):
//   J4-1  +3V3                        the driver's logic supply
//   J4-2  GND
//   J4-3  PA0   TIM2 CH1 (AF1)        STEP, a 50 % PWM train.  The frequency is the velocity
//   J4-4  PA1   GPIO out              DIR
//   J4-5  PA3   GPIO out              nEN, active low (TMC2209 / A4988 / DRV8825 alike)
// The motor's own 12 V comes straight from the barrel jack, not through the A board, so the TB6643KQ and
// its current sense stay where they are (and read zero: see "Losing steps" below).
// MS1 / MS2 are set on the driver module itself, to 1/4.  Higher division buys nothing at the speeds a
// play needs -- the winding cannot follow the sine wave up there anyway -- and the TMC2209 interpolates
// whatever it is given to 1/256 internally (intpol = 1), so 1/4 in is already smooth out.
//
// Step generation costs no CPU per pulse.  TIM2 emits the train in hardware; TIM5, which is free, counts
// it through the internal trigger, so the position is read out of TIM5->CNT once a millisecond instead of
// in an interrupt per step.  That also keeps the handler table clear of the Arduino core, which defines
// TIM2_IRQHandler itself.  At the top speed a tick covers at most ten microsteps, 1.4 cent of pitch at the
// low end of the flute, and the ramp has the velocity low again before the target is reached.
//
// Homing without a limit switch.  There is none on the rig, so home is found by driving into the
// mechanical stop and letting the motor stall there: the steps are lost against the stop, harmlessly, and
// the position is defined as zero once the budget runs out.  The speed is held down to HOME_VEL for that
// (24 mm/s against a slide rated for 5 kg), and when the position is already known the approach is made at
// full speed to HOME_APPROACH microsteps above home and only the last stretch is crawled, so a home
// between songs takes about 0.7 s instead of the 4.4 s of the first one after power-up.
// StallGuard would be gentler and is the next step, but it wants the TMC2209's UART and its DIAG line,
// which is two more signals than J4 carries -- see docs/stepper.md for the shield pins to tap for it.
//
// Losing steps.  A stepper draws its current whether it turns or not, so the 0.1 ohm sense that found the
// end stop for the DC motor says nothing here (session.home_rig's MOVING_MV must not be used in this
// mode).  Three things stand in for it, in order of how much they are relied on:
//   - not stalling in the first place: the soft limits below never let a command drive into the far stop
//     at speed, the ramp never asks for a velocity step, and STEP_MAX_VEL is set below the speed at which
//     the winding stops following, not at it;
//   - the flute itself: the ear hears what is sounding every control step and the plant's model inverts a
//     pitch to a position exactly, so a persistent gap between the position commanded and the position
//     heard is steps lost.  That costs nothing -- the signal is already there -- and it is handled on the
//     Linux side, not here;
//   - homing again between songs, which is cheap once the position is roughly known.
// Mid-play the position is never re-homed: that would end the performance.  It is corrected from the
// heard pitch instead, which is what a closed loop would do.

#ifndef YAMABIKO_STEPPER_H
#define YAMABIKO_STEPPER_H

#include <stdint.h>
#include <stdbool.h>

// 105 mm of stroke, 12 mm a turn, 200 full steps a turn, quarter stepping.
#define STEP_STROKE_DEFAULT  7000u      // microsteps over the whole stroke
#define STEP_MAX_VEL_DEFAULT 7000u      // microsteps/s: 525 rpm, the stroke in 1.0 s
#define STEP_ACCEL_DEFAULT    400u      // microsteps/s added per millisecond (400000 microsteps/s^2): the
                                        // rotor and the carriage together need about 0.5 Ncm of the 6.5 Ncm
                                        // to be accelerated that hard, and the load force takes most of the
                                        // rest, so this stays modest until that force has been measured
#define STEP_MIN_VEL          200u      // below this the train is simply gated off
#define HOME_VEL             1600u      // microsteps/s while driving into the stop: 24 mm/s
#define HOME_APPROACH         800        // microsteps above home the crawl starts from: 12 mm
#define HOME_MARGIN_PERMILLE  200u      // extra budget over the travel, against a wrong estimate

// TIM5 counts TIM2's output through the internal trigger.  The number below selects TIM2 as TIM5's
// trigger: 1, tried out on the UNO Q 2026-12-22 (of 0..15 only 1 counts, one for one with the edges on PA0).  Where the connection turns out not to
// exist, drop STEP_COUNT_TIM5 and the position falls back to the integral of the commanded velocity,
// which differs from the pulses actually emitted by at most one a tick.
#define STEP_COUNT_TIM5 1
#define STEP_COUNT_TS   1u              // TIM5 slave-mode TS[4:0] for ITR(TIM2)
#define STEP_LEAD_US    20u             // from DIR (or a start) to the first pulse: the driver's set-up time
// STEP_DRY: everything runs but the driver is never switched on, to check the pulses and the count

#ifdef STEP_DRY
static const int step_dry = 1;
#else
static const int step_dry = 0;
#endif

enum { HOME_IDLE = 0, HOME_APPROACHING, HOME_CRAWLING };

static uint32_t step_stroke = STEP_STROKE_DEFAULT;
static uint32_t step_max_vel = STEP_MAX_VEL_DEFAULT;
static uint32_t step_accel = STEP_ACCEL_DEFAULT;
static int32_t step_pos;                 // microsteps from home, 0..step_stroke
static int32_t step_target;              // where the Linux side asked for
static int32_t step_vel;                 // microsteps/s, signed
static uint32_t step_crawl_until;         // millisecond the crawl into the stop gives up at
static uint8_t step_homing;              // HOME_IDLE / HOME_APPROACHING / HOME_CRAWLING
static bool step_homed;                  // home has been found since power-up
static bool step_enabled;                // nEN is asserted (the driver holds the motor)
static bool step_running;                // the pulse train is gated on
static int8_t step_dir = 1;              // the direction the driver is set to
static uint32_t step_clamped;            // commands cut by the soft limits, for the status
static uint32_t step_homes;              // times home has been found
static uint32_t step_timer_clk;

// The counter itself is stopped, not only its output: TRGO goes on at every update, so a running TIM2 would
// have TIM5 count steps that never left the pin.  A start is made STEP_LEAD_US before an update, so the first
// rising edge comes with an update like all the others and is counted.
static void step_gate(bool on) {
  if (on == step_running) return;
  step_running = on;
  if (on) {
    TIM2->CNT = TIM2->ARR - step_timer_clk / 1000000u * STEP_LEAD_US;
    TIM2->CCER |= TIM_CCER_CC1E;
    TIM2->CR1 |= TIM_CR1_CEN;
  } else {
    TIM2->CR1 &= ~TIM_CR1_CEN;
    TIM2->CCER &= ~TIM_CCER_CC1E;
  }
}

static void step_period(uint32_t speed) {
  uint32_t arr = step_timer_clk / speed;
  if (!step_running) TIM2->CR1 &= ~TIM_CR1_ARPE;       // standing: the new period counts from the start
  TIM2->ARR = arr;
  TIM2->CR1 |= TIM_CR1_ARPE;
  TIM2->CCR1 = arr / 2;
}

static void step_set_dir(int8_t dir) {
  if (dir == step_dir) return;
  step_gate(false);                      // never flip DIR under a running train
  step_dir = dir;
  if (dir > 0) GPIOA->BSRR = (1u << 1);
  else         GPIOA->BSRR = (1u << (1 + 16));
}

static void step_enable(bool on) {       // nEN is active low
  step_enabled = on;
#ifdef STEP_DRY
  on = false;
#endif
  if (on) GPIOA->BSRR = (1u << (3 + 16));
  else    GPIOA->BSRR = (1u << 3);
}

static void step_setup() {
  RCC->APB1ENR1 |= RCC_APB1ENR1_TIM2EN | RCC_APB1ENR1_TIM5EN;
  (void)RCC->APB1ENR1;
  step_timer_clk = timer_clk(false);

  TIM2->CR1 = TIM_CR1_ARPE;              // a velocity written mid-period takes effect at the next one
  TIM2->PSC = 0;
  TIM2->ARR = step_timer_clk / STEP_MIN_VEL;
  TIM2->CCMR1 = (6u << TIM_CCMR1_OC1M_Pos) | TIM_CCMR1_OC1PE;    // PWM mode 1
  TIM2->CCR1 = TIM2->ARR / 2;            // a square wave: every driver takes it, and the edge is clean
  TIM2->CCER = 0;                        // gated off until there is somewhere to go
  TIM2->CR2 = (2u << TIM_CR2_MMS_Pos);   // TRGO on update, for TIM5 to count
  TIM2->EGR = TIM_EGR_UG;
  TIM2->CNT = 0;                         // it runs only while there are steps to make (step_gate)

#ifdef STEP_COUNT_TIM5
  TIM5->PSC = 0;                         // count TIM2's pulses in hardware, read once a millisecond
  TIM5->ARR = 0xFFFFFFFFu;
  TIM5->EGR = TIM_EGR_UG;                // take the prescaler in now: the core leaves TIM5 dividing by 5
  TIM5->SMCR = (STEP_COUNT_TS << TIM_SMCR_TS_Pos) | (7u << TIM_SMCR_SMS_Pos);   // external clock mode 1
  TIM5->CNT = 0;
  TIM5->CR1 = TIM_CR1_CEN;
#endif

  GPIOA->MODER = (GPIOA->MODER & ~(3u << (1 * 2))) | (1u << (1 * 2));   // PA1 DIR, output
  GPIOA->MODER = (GPIOA->MODER & ~(3u << (3 * 2))) | (1u << (3 * 2));   // PA3 nEN, output
  step_enable(false);                    // the driver stays limp until a play asks for it
  step_dir = 0;
  step_set_dir(1);
  pin_af(GPIOA, 0, 1);                   // PA0 TIM2_CH1
}

// How many microsteps TIM5 has seen since the last read, taken with the direction they were driven in.
static int32_t step_pulses_since_last() {
#ifdef STEP_COUNT_TIM5
  static uint32_t last;
  uint32_t now = TIM5->CNT;
  uint32_t d = now - last;               // unsigned, so a wrap of the 32-bit counter comes out right
  last = now;
  return step_dir * (int32_t)d;
#else
  return 0;
#endif
}

static void step_command(int32_t target) {
  if (!step_homed || step_homing) return;   // the place is not known (yet): nothing to aim from
  if (target < 0) { target = 0; step_clamped++; }
  if (target > (int32_t)step_stroke) { target = (int32_t)step_stroke; step_clamped++; }
  step_target = target;                  // the soft limits: a bad command cannot drive into the far stop
  if (!step_enabled) step_enable(true);
}

// How long a crawl of so many microsteps is given, with the margin that covers a wrong estimate.
static void step_crawl_ms(uint32_t microsteps) {
  uint32_t travel = microsteps + microsteps * HOME_MARGIN_PERMILLE / 1000u;
  step_crawl_until = millis() + travel * 1000u / HOME_VEL;
}

static void step_home() {
  if (step_homing) return;               // sent again while under way
  step_enable(true);
  if (step_homed && step_pos > HOME_APPROACH) {
    step_homing = HOME_APPROACHING;      // the position is known: run down at speed, crawl the last 12 mm
    step_target = HOME_APPROACH;
  } else {
    step_homing = HOME_CRAWLING;         // nothing is known: crawl the whole stroke into the stop
    step_crawl_ms(step_stroke);
  }
  step_homed = false;
}

static int32_t isqrt32(int32_t v) {
  if (v <= 0) return 0;
  int32_t x = v, y = (x + 1) / 2;
  while (y < x) { x = y; y = (x + v / x) / 2; }
  return x;
}

// Every millisecond: take in the pulses that went out, work out the velocity the ramp allows, and set it.
static void step_tick() {
  step_pos += step_pulses_since_last();
  if (!step_homed && !step_homing) {       // nowhere to go before home is found
    step_vel = 0;
    step_gate(false);
    return;
  }

  if (step_homing == HOME_CRAWLING) {
    if ((int32_t)(millis() - step_crawl_until) >= 0) {   // stalled against the stop: here is home
      step_vel = 0;
      step_gate(false);
      step_pos = 0;
      step_homed = true;
      step_homing = HOME_IDLE;
      step_homes++;
      step_target = 0;
      return;
    }
    step_set_dir(-1);
    step_vel = -(int32_t)HOME_VEL;
    step_period(HOME_VEL);
    step_gate(true);
    return;
  }

  int32_t d = step_target - step_pos;
  int32_t away = d < 0 ? -d : d;
  if (step_homing == HOME_APPROACHING && away <= 2) {
    step_homing = HOME_CRAWLING;         // at the approach point: crawl the rest into the stop
    step_crawl_ms(HOME_APPROACH);
    step_vel = 0;
    return;
  }

  if (away <= 1 && step_vel < 1000 && step_vel > -1000) {   // there, to a step: no hunting about it
    step_vel = 0;
    step_gate(false);
    return;
  }

  // The fastest we may still be going and be able to stop in what is left: v = sqrt(2 a d).
  // What goes out before the next look is taken off first.
  int32_t ahead = away - (step_vel < 0 ? -step_vel : step_vel) / 1000;
  if (ahead < 1) ahead = 1;
  int64_t square = 2ll * (int64_t)step_accel * 1000ll * ahead;
  int32_t ceiling = square >= (int64_t)step_max_vel * step_max_vel
                      ? (int32_t)step_max_vel : isqrt32((int32_t)square);
  int32_t want = d > 0 ? ceiling : -ceiling;

  int32_t slew = (int32_t)step_accel;    // microsteps/s a millisecond may add
  if (want > step_vel + slew) step_vel += slew;
  else if (want < step_vel - slew) step_vel -= slew;
  else step_vel = want;

  int32_t speed = step_vel < 0 ? -step_vel : step_vel;
  if (speed < (int32_t)STEP_MIN_VEL) {
    step_vel = 0;
    step_gate(false);
    return;
  }
  step_set_dir(step_vel > 0 ? 1 : -1);
  step_period((uint32_t)speed);
  step_gate(true);
}

// What the watchdog does when the controller goes quiet: stop where we stand.  The driver is only let go
// once home has been found and we are sitting on the stop, where nothing can fall -- a 12 mm lead does not
// hold itself (25.5 degrees of lead angle), so letting go anywhere else would drop the plunger.
// It stops down the ramp: a dead stop from speed would lose steps and with them the position.
static void step_safe() {
  if (step_homing) {                     // broken off: the position stays unknown
    step_homing = HOME_IDLE;
    step_vel = 0;
    step_gate(false);
    step_enable(false);
    return;
  }
  int32_t run = (int32_t)((int64_t)step_vel * step_vel / (2ll * step_accel * 1000ll));
  step_target = step_pos + (step_vel < 0 ? -run : run);
  if (step_homed && step_vel == 0 && step_pos <= HOME_APPROACH) step_enable(false);
}

#endif  // YAMABIKO_STEPPER_H
