"""Ramulator 2 configuration for the BitGS 204.8 GB/s LPDDR5 interface."""

import ramulator


CHANNELS = 16


def make_controller():
    dram = ramulator.dram.LPDDR5(
        org_preset="LPDDR5_8Gb_x16",
        timing_preset="LPDDR5_6400",
        rank=1,
    )
    return ramulator.controller.LPDDR5(
        dram=dram,
        scheduler=ramulator.scheduler.FRFCFS(),
        refresh_manager=ramulator.refresh_manager.AllBank(),
        row_policy=ramulator.row_policy.Open(),
        addr_mapper=ramulator.addr_mapper.RoBaRaCoCh(),
        wck_sync_mode="always_on",
    )


frontend = ramulator.frontend.External(clock_ratio=1)
memory_system = ramulator.memory_system.GenericDRAM(
    clock_ratio=1,
    controllers=[make_controller() for _ in range(CHANNELS)],
    channel_mapper=ramulator.channel_mapper.CacheLineInterleave(),
)

simulation = ramulator.Simulation(frontend, memory_system)
