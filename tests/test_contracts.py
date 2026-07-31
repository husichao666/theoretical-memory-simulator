from dataclasses import FrozenInstanceError

import pytest

from theoretical_memory_sim.contracts import (
    AllocatorConfig,
    HardwareConfig,
    OffloadPolicy,
    OptimizerConfig,
    ParallelConfig,
    RecomputePolicy,
    ScheduleConfig,
    SimulationConfig,
    SwapPolicy,
)


def test_minimal_simulation_config_is_immutable():
    config = SimulationConfig(
        parallel=ParallelConfig(),
        schedule=ScheduleConfig(),
        recompute=RecomputePolicy(),
        swap=SwapPolicy(),
        offload=OffloadPolicy(),
        optimizer=OptimizerConfig(),
        hardware=HardwareConfig(device_capacity_bytes=64 * 2**30),
        allocator=AllocatorConfig(),
    )

    with pytest.raises(FrozenInstanceError):
        config.strict = False


def test_default_scope_is_theoretical_and_sequential():
    config = SimulationConfig(
        parallel=ParallelConfig(),
        schedule=ScheduleConfig(),
        recompute=RecomputePolicy(),
        swap=SwapPolicy(),
        offload=OffloadPolicy(),
        optimizer=OptimizerConfig(),
        hardware=HardwareConfig(device_capacity_bytes=64 * 2**30),
        allocator=AllocatorConfig(),
    )

    assert config.schedule.name == "sequential"
    assert config.recompute.mode == "none"
    assert not config.swap.enabled
    assert config.allocator.name == "aligned"

