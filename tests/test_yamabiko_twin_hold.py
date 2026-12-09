"""Fitting a twin with some of its values held: a motor changed on an unchanged flute (2026-12-09)."""
import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from flute_rl.yamabiko.device import PlayLog
from flute_rl.yamabiko.fitting import FITTED, TwinFitter, calibration_pwm
from flute_rl.yamabiko.physical_plant import DifferentiableMotorFlute, PhysicalPlantConfig

FLUTE = ("tube_offset_m", "temp_offset_c", "flute_offset_cents")


def a_log(fitter, pwm):
    """What a rig a little away from nominal would have been heard playing the calibration."""
    params = fitter.plant.parameters(1, pwm.device, pwm.dtype)
    params.max_velocity_strokes_s = params.max_velocity_strokes_s * 1.4
    with torch.no_grad():
        heard = fitter.predict(params, pwm, 0)
    return PlayLog(target_cents=heard, target_voice=torch.ones_like(heard, dtype=torch.bool), pwm=pwm,
                   valve=torch.ones_like(heard, dtype=torch.bool), heard=heard,
                   valid=torch.ones_like(heard, dtype=torch.bool))


def test_held_values_come_out_as_given_and_the_rest_is_still_fitted():
    fitter = TwinFitter(DifferentiableMotorFlute(PhysicalPlantConfig.realistic()))
    pwm = calibration_pwm(1, "cpu", torch.float32)
    log = a_log(fitter, pwm)
    hold = {"tube_offset_m": 0.00741, "temp_offset_c": 9.6976, "flute_offset_cents": 24.2952}
    fit = fitter.fit(log, delays=(0,), steps=12, hold=hold)
    for name, value in hold.items():
        assert float(getattr(fit.parameters, name).reshape(-1)[0]) == pytest.approx(value, abs=1e-4)
    free = fitter.fit(log, delays=(0,), steps=12)
    moved = float(getattr(fit.parameters, "max_velocity_strokes_s").reshape(-1)[0])
    nominal = float(fitter.plant.parameters(1, "cpu", torch.float32).max_velocity_strokes_s.reshape(-1)[0])
    assert moved != pytest.approx(nominal, rel=1e-6)          # the motor is still learnt with the flute held
    assert float(getattr(free.parameters, "tube_offset_m").reshape(-1)[0]) != pytest.approx(hold["tube_offset_m"],
                                                                                            abs=1e-9)


def test_holding_a_name_that_is_not_fitted_says_so():
    fitter = TwinFitter(DifferentiableMotorFlute(PhysicalPlantConfig.realistic()))
    pwm = calibration_pwm(1, "cpu", torch.float32)
    with pytest.raises(ValueError, match="cannot hold"):
        fitter.fit(a_log(fitter, pwm), delays=(0,), steps=2, hold={"inertia": 1.0})
    assert set(FLUTE) <= set(FITTED)
