#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Cohorra contributors
"""spark-clock-control v11.2 — Zero-spawn NVML GB10 thermal & clock governor.

Maintains a monotonic GB10 GPU frequency ladder with active-band decode boost,
proactive heavy-prefill V^2*f thermal knee, fast decode-transition recovery,
60 s CSV fdatasync cadence (eliminating 1 Hz NVMe flush storms), partner GB10
(ASUS Ascent GX10 / Acer Veriton GN100) >= 2200 MHz warm floor unless NVML
hw_thermal is active, and Founders Edition (`NVIDIA_DGX_Spark`) idle->prefill
dI/dt protection.

Design summary (calibrated on multi-day 1 Hz NVML GB10 thermal telemetry):
  - Active-band GPU 'boost' (2520 MHz default; opt-out via `--boost-mhz 2400`):
    enters ONLY after 1.0 s (2 ticks) of steady active low-power load
    (22..56 W, |dP| <= 15 W, gpu <= 75 C, gpu_z <= 83 C, no thermal flags) and
    drops in 1 tick back to 'stock' (2400 MHz) when idle (< 20 W, re-arming the
    FE idle->prefill dI/dt shield) or when heavy prefill starts (>= 60 W).
  - Proactive heavy-prefill knee (stock -> warm 2200 MHz after 1.0 s at
    >= 68 W & gpu >= 79 C / gpu_z >= 87.5 C) sheds ~20 W before Founders Edition
    nodes reach hw_thermal (86 C / TGPU 96.5 C).
  - Fast decode-transition recovery (warm -> stock in 3.0 s at < 55 W &
    <= 75 C / 83 C) and fast emerg -> hot step-up (5.0 s at <= 76 C / 84 C).
  - Decoupled Grace CPU thermal ladder: X925 stock cap 3.60 GHz (opt-in
    `--cpu-turbo` 3.90 GHz / A725 2.81 GHz) with `caps=2.60 GHz` at >= 90 C.

CLI Usage:
  # Run offline self-tests (no GPU / root required):
  python3 scripts/spark-clock-control.py --self-test

  # Run foreground daemon (requires root for NVML locked clocks & cpufreq):
  sudo python3 scripts/spark-clock-control.py --ceiling 2400 --boost-mhz 2520

  # Disable active-band boost (strict 2400 MHz ceiling):
  sudo python3 scripts/spark-clock-control.py --ceiling 2400 --boost-mhz 2400

Systemd Unit Example (`/etc/systemd/system/spark-clock-control.service`):
  [Unit]
  Description=GB10 / DGX Spark NVML Thermal & Clock Governor
  After=multi-user.target

  [Service]
  Type=simple
  ExecStart=/usr/bin/python3 /usr/local/bin/spark-clock-control.py --ceiling 2400 --boost-mhz 2520
  Restart=always
  RestartSec=2

  [Install]
  WantedBy=multi-user.target
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import json
import os
import pathlib
import signal
import socket
import subprocess
import time

R = pathlib.Path('/var/lib/spark-clock-guard')
THERMAL_DIR = pathlib.Path(os.environ.get('SPARK_THERMAL_DIR', '/var/log/spark-thermal'))
THERMAL_KEEP_DAYS = int(os.environ.get('SPARK_THERMAL_KEEP_DAYS', '14'))
THERMAL_FSYNC_SECS = float(os.environ.get('SPARK_THERMAL_FSYNC_SECS', '60.0'))
CPUFREQ = pathlib.Path('/sys/devices/system/cpu/cpufreq')
CEILING_FILE = pathlib.Path('/etc/spark-clock-ceiling-mhz')
BOOST_FILE = pathlib.Path('/etc/spark-clock-boost-mhz')
CPU_TURBO_FILE = pathlib.Path('/etc/spark-cpu-turbo')

CPU_ORDER = ['stock', 'caps', 'hot', 'emerg']
GPU_ORDER = ['boost', 'stock', 'warm', 'caps', 'hot', 'emerg']

CPU_KHZ = {'stock': None, 'caps': 2600000, 'hot': 2000000, 'emerg': 1500000}

CPU_TRIG = {'caps': 90.0, 'hot': 93.0, 'emerg': 96.0}
GPU_TRIG = {'warm': 80.0, 'caps': 82.0, 'hot': 84.0, 'emerg': 85.5}
GPU_ZONE_TRIG = {'warm': 88.0, 'caps': 91.0, 'hot': 93.5, 'emerg': 95.5}

RECOVER_MARGIN_GPU = {'warm': 4.0, 'caps': 4.5, 'hot': 5.0, 'emerg': 5.5}
RECOVER_SECS_GPU = {'warm': 4.0, 'caps': 4.0, 'hot': 5.0, 'emerg': 10.0}
RECOVER_MARGIN_CPU = 5.0
RECOVER_SECS_CPU = 8.0
FAST_RECOVER_SECS = 5.0
FAST_RECOVER_GPU_C = 72.0
FAST_RECOVER_ZONE_C = 82.0
WARM_DECODE_RECOVER_SECS = 3.0
EMERG_STEPUP_SECS = 5.0
EMERG_STEPUP_GPU_C = 76.0
EMERG_STEPUP_ZONE_C = 84.0
BOOST_ENTER_TICKS = 2
BOOST_MIN_POWER_W = 22.0
BOOST_MAX_POWER_W = 56.0
BOOST_MAX_DP_W = 15.0
BOOST_ENTER_GPU_C = 75.0
BOOST_ENTER_ZONE_C = 83.0
BOOST_EXIT_IDLE_W = 20.0
BOOST_EXIT_PREFILL_W = 60.0
BOOST_EXIT_GPU_C = 78.0
BOOST_EXIT_ZONE_C = 86.0
PROACTIVE_PREFILL_W = 68.0
PROACTIVE_PREFILL_GPU_C = 79.0
PROACTIVE_PREFILL_ZONE_C = 87.5
PROACTIVE_PREFILL_TICKS = 2
POLL_SECS = 0.5
DOWN_DEBOUNCE_TICKS_GPU = {'stock': 1, 'warm': 4, 'caps': 4, 'hot': 2, 'emerg': 1}
DOWN_DEBOUNCE_TICKS_CPU = {'caps': 4, 'hot': 2, 'emerg': 1}
HW_TH_DEBOUNCE_TICKS = 2
FAN_HOLD_SECS = 30.0
FAN_STATE_IDLE = 0
FAN_STATE_WARM = 50
FAN_STATE_BURST = 80

NVML_REASON_SW_POWER_CAP = 0x04
NVML_REASON_HW_SLOWDOWN = 0x08
NVML_REASON_SW_THERMAL = 0x20
NVML_REASON_HW_THERMAL = 0x40


def make_gpu_ladder(ceiling_mhz: int, boost_mhz: int = 2520) -> dict[str, int]:
    """Build monotonic GB10 GPU frequency ladder anchored on 2,400 MHz stock + 2,200 MHz V^2*f knee."""
    c = max(1800, min(2500, int(ceiling_mhz)))
    b = max(c, min(2600, int(boost_mhz)))
    if c >= 2350:
        return {'boost': b, 'stock': c, 'warm': 2200, 'caps': 2000, 'hot': 1750, 'emerg': 1350}
    if c >= 2250:
        return {'boost': b, 'stock': c, 'warm': 2150, 'caps': 1975, 'hot': 1725, 'emerg': 1350}
    return {'boost': b, 'stock': c, 'warm': min(c - 100, 2100), 'caps': 1950, 'hot': 1700, 'emerg': 1350}


def resolve_boost_mhz(cli_boost: int | None, ceiling_mhz: int) -> int:
    if cli_boost is not None:
        return max(ceiling_mhz, min(2600, int(cli_boost)))
    env_v = os.environ.get('SPARK_GPU_BOOST_MHZ', '').strip()
    if env_v:
        try:
            return max(ceiling_mhz, min(2600, int(env_v)))
        except ValueError:
            pass
    try:
        if BOOST_FILE.is_file():
            return max(ceiling_mhz, min(2600, int(BOOST_FILE.read_text().strip())))
    except Exception:
        pass
    return max(ceiling_mhz, 2520)


def resolve_ceiling_mhz(cli_ceiling: int | None) -> int:
    if cli_ceiling is not None:
        return max(1800, min(2500, int(cli_ceiling)))
    env_v = os.environ.get('SPARK_GPU_CEILING_MHZ', '').strip()
    if env_v:
        try:
            return max(1800, min(2500, int(env_v)))
        except ValueError:
            pass
    try:
        if CEILING_FILE.is_file():
            return max(1800, min(2500, int(CEILING_FILE.read_text().strip())))
    except Exception:
        pass
    return 2400


GPU_MHZ = make_gpu_ladder(2400)


def set_process_comm(name: str) -> None:
    try:
        libc = ctypes.CDLL('libc.so.6')
        libc.prctl(15, ctypes.c_char_p(name.encode('ascii')[:15]), 0, 0, 0)
    except Exception:
        pass


class NvmlHandle:
    def __init__(self) -> None:
        self.lib = None
        self.dev = ctypes.c_void_p()
        self._init()

    def _init(self) -> None:
        lib = ctypes.CDLL('libnvidia-ml.so.1')
        rc = lib.nvmlInit_v2()
        if rc != 0:
            raise RuntimeError(f'nvmlInit_v2 rc={rc}')
        dev = ctypes.c_void_p()
        rc = lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(dev))
        if rc != 0:
            raise RuntimeError(f'nvmlDeviceGetHandleByIndex_v2 rc={rc}')
        self.lib = lib
        self.dev = dev

    def query(self) -> tuple[float, int, float, int]:
        if self.lib is None:
            self._init()
        temp = ctypes.c_uint()
        sm = ctypes.c_uint()
        pwr = ctypes.c_uint()
        reasons = ctypes.c_ulonglong()
        rc1 = self.lib.nvmlDeviceGetTemperature(self.dev, 0, ctypes.byref(temp))
        rc2 = self.lib.nvmlDeviceGetClockInfo(self.dev, 1, ctypes.byref(sm))
        rc3 = self.lib.nvmlDeviceGetPowerUsage(self.dev, ctypes.byref(pwr))
        rc4 = self.lib.nvmlDeviceGetCurrentClocksThrottleReasons(self.dev, ctypes.byref(reasons))
        if rc1 != 0 or rc2 != 0 or rc3 != 0 or rc4 != 0:
            self.lib = None
            raise RuntimeError(f'nvml query rc={(rc1, rc2, rc3, rc4)}')
        return float(temp.value), int(sm.value), round(pwr.value / 1000.0, 2), int(reasons.value)

    def set_gpu_cap(self, mhz: int | None) -> None:
        if self.lib is not None:
            if mhz is None:
                rc = self.lib.nvmlDeviceResetGpuLockedClocks(self.dev)
            else:
                rc = self.lib.nvmlDeviceSetGpuLockedClocks(self.dev, ctypes.c_uint(300), ctypes.c_uint(mhz))
            if rc == 0:
                return
        cmd = ['nvidia-smi', '-rgc'] if mhz is None else ['nvidia-smi', '-lgc', f'300,{mhz}']
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=5)


def cpu_need(r):
    _gpu, _gpu_z, cpu_z, _sw_th, _hw_th, error = r
    if error:
        return 'caps'
    if cpu_z >= CPU_TRIG['emerg']:
        return 'emerg'
    if cpu_z >= CPU_TRIG['hot']:
        return 'hot'
    if cpu_z >= CPU_TRIG['caps']:
        return 'caps'
    return 'stock'


def resolve_cpu_turbo(cli_turbo: bool) -> bool:
    if cli_turbo:
        return True
    env_v = os.environ.get('SPARK_CPU_TURBO', '').strip().lower()
    if env_v in ('1', 'true', 'yes', 'on'):
        return True
    try:
        if CPU_TURBO_FILE.is_file() and CPU_TURBO_FILE.read_text().strip().lower() in ('1', 'true', 'yes', 'on'):
            return True
    except Exception:
        pass
    return False


def gpu_need(r, non_fe: bool = False):
    gpu, gpu_z, _cpu_z, _sw_th, hw_th, error = r
    if error:
        return 'caps'
    if non_fe:
        # Non-FE GB10 partner systems (e.g., ASUS Ascent GX10, Acer Veriton GN100):
        # keep >= 2200 MHz ('warm') floor unless NVML hw_thermal is actually active.
        if hw_th:
            if gpu >= 90.0 or gpu_z >= 96.5:
                return 'emerg'
            return 'hot'
        if gpu >= GPU_TRIG['warm'] or gpu_z >= GPU_ZONE_TRIG['warm']:
            return 'warm'
        return 'stock'
    if gpu >= GPU_TRIG['emerg'] or gpu_z >= GPU_ZONE_TRIG['emerg']:
        return 'emerg'
    if gpu >= GPU_TRIG['hot'] or gpu_z >= GPU_ZONE_TRIG['hot'] or hw_th:
        return 'hot'
    if gpu >= GPU_TRIG['caps'] or gpu_z >= GPU_ZONE_TRIG['caps']:
        return 'caps'
    if gpu >= GPU_TRIG['warm'] or gpu_z >= GPU_ZONE_TRIG['warm']:
        return 'warm'
    return 'stock'


def cpu_cool(level, r):
    return not r[5] and r[2] <= CPU_TRIG[level] - RECOVER_MARGIN_CPU


def cpu_fast_cool(r):
    return not r[5] and r[2] <= FAST_RECOVER_ZONE_C


def gpu_cool(level, r):
    gpu, gpu_z, _cpu_z, _sw_th, hw_th, error = r
    if error or hw_th:
        return False
    m = RECOVER_MARGIN_GPU[level]
    return gpu <= GPU_TRIG[level] - m and gpu_z <= GPU_ZONE_TRIG[level] - m


def gpu_fast_cool(r):
    gpu, gpu_z, _cpu_z, _sw_th, hw_th, error = r
    return not error and not hw_th and gpu <= FAST_RECOVER_GPU_C and gpu_z <= FAST_RECOVER_ZONE_C


def step(
    order,
    level,
    need,
    cool,
    cool_since,
    now,
    recover_secs,
    fast_cool=False,
    fast_since=None,
    down_streak=0,
    down_debounce_map=None,
):
    cur_idx = order.index(level)
    need_idx = order.index(need)
    if need_idx > cur_idx:
        # Step down one ladder rung at a time (e.g., stock -> warm 2200 MHz before caps 2000 MHz)
        # unless 'emerg' is triggered.
        target = need if need == 'emerg' else order[cur_idx + 1]
        req = (down_debounce_map or {}).get(target, 1)
        new_streak = down_streak + 1
        if new_streak >= req:
            return target, None, None, 0
        return level, None, None, new_streak
    down_streak = 0
    if level == 'stock':
        return level, None, None, 0
    if need == 'stock' and fast_cool:
        if fast_since is None:
            fast_since = now
        elif now - fast_since >= FAST_RECOVER_SECS:
            return 'stock', None, None, 0
    else:
        fast_since = None
    if not cool:
        return level, None, fast_since, 0
    if cool_since is None:
        return level, now, fast_since, 0
    if now - cool_since >= recover_secs:
        return order[order.index(level) - 1], None, None, 0
    return level, cool_since, fast_since, 0


def gpu_boost_enter_ok(r, power_w: float, prev_power_w: float | None, boost_enabled: bool) -> bool:
    if not boost_enabled or prev_power_w is None:
        return False
    gpu, gpu_z, _cpu_z, sw_th, hw_th, error = r
    if error or sw_th or hw_th:
        return False
    return (
        BOOST_MIN_POWER_W <= power_w <= BOOST_MAX_POWER_W
        and abs(power_w - prev_power_w) <= BOOST_MAX_DP_W
        and gpu <= BOOST_ENTER_GPU_C
        and gpu_z <= BOOST_ENTER_ZONE_C
    )


def gpu_boost_must_exit(r, need: str, power_w: float) -> bool:
    gpu, gpu_z, _cpu_z, sw_th, hw_th, error = r
    return (
        error
        or sw_th
        or hw_th
        or need != 'stock'
        or power_w < BOOST_EXIT_IDLE_W
        or power_w >= BOOST_EXIT_PREFILL_W
        or gpu >= BOOST_EXIT_GPU_C
        or gpu_z >= BOOST_EXIT_ZONE_C
    )


def gpu_step_v11(
    level: str,
    r,
    power_w: float,
    prev_power_w: float | None,
    cool_since,
    fast_since,
    now: float,
    down_streak: int,
    boost_streak: int,
    prefill_streak: int,
    boost_enabled: bool,
    non_fe: bool = False,
):
    """v11.2 GPU state machine: active-band boost + proactive prefill knee + fast warm/emerg recovery + non-FE 2200 MHz floor."""
    gpu, gpu_z, _cpu_z, _sw_th, hw_th, error = r
    need = gpu_need(r, non_fe=non_fe)

    # 1. Active-band boost exit is always 1-tick instant (re-arms idle dI/dt shield or yields to prefill).
    if level == 'boost':
        if gpu_boost_must_exit(r, need, power_w):
            nxt = 'emerg' if need == 'emerg' else 'stock'
            return nxt, None, None, 0, 0, 0
        return 'boost', None, None, 0, 0, 0

    # 2. From stock: check proactive heavy-prefill knee and active-band boost entry.
    if level == 'stock':
        if need in ('stock', 'warm'):
            proactive_hit = (
                not error
                and power_w >= PROACTIVE_PREFILL_W
                and (gpu >= PROACTIVE_PREFILL_GPU_C or gpu_z >= PROACTIVE_PREFILL_ZONE_C)
            )
            if proactive_hit:
                new_pf = prefill_streak + 1
                if new_pf >= PROACTIVE_PREFILL_TICKS:
                    return 'warm', None, None, 0, 0, 0
                return 'stock', None, None, 0, 0, new_pf
            prefill_streak = 0
        if need == 'stock':
            if gpu_boost_enter_ok(r, power_w, prev_power_w, boost_enabled):
                new_bs = boost_streak + 1
                if new_bs >= BOOST_ENTER_TICKS:
                    return 'boost', None, None, 0, 0, 0
                return 'stock', None, None, 0, new_bs, 0
            return 'stock', None, None, 0, 0, 0
        boost_streak = 0
        if need != 'warm':
            prefill_streak = 0

    # 3. Fast decode-transition recovery (warm -> stock in 3.0 s) and emerg -> hot step-up (5.0 s).
    if level == 'warm' and need == 'stock' and not error and not hw_th:
        if power_w < 55.0 and gpu <= 75.0 and gpu_z <= 83.0:
            if cool_since is None:
                cool_since = now
            elif now - cool_since >= WARM_DECODE_RECOVER_SECS:
                return 'stock', None, None, 0, 0, 0
            return 'warm', cool_since, None, 0, 0, 0

    if level == 'emerg' and need != 'emerg' and not error and not hw_th:
        if gpu <= EMERG_STEPUP_GPU_C and gpu_z <= EMERG_STEPUP_ZONE_C:
            if fast_since is None:
                fast_since = now
            elif now - fast_since >= EMERG_STEPUP_SECS:
                return 'hot', None, None, 0, 0, 0
            return 'emerg', cool_since, fast_since, 0, 0, 0

    if level == 'caps' and need in ('stock', 'warm') and not error and not hw_th:
        if power_w < 58.0 and gpu <= 77.0 and gpu_z <= 85.0:
            if cool_since is None:
                cool_since = now
            elif now - cool_since >= WARM_DECODE_RECOVER_SECS:
                return 'warm', None, None, 0, 0, 0
            return 'caps', cool_since, None, 0, 0, 0

    # 4. Standard graduated step-down / recovery across stock..emerg.
    cool = level != 'stock' and gpu_cool(level, r)
    fcool = level != 'stock' and gpu_fast_cool(r)
    rec_s = RECOVER_SECS_GPU.get(level, 8.0)
    nxt, cs, fs, ds = step(
        GPU_ORDER, level, need, cool, cool_since, now, rec_s, fcool, fast_since, down_streak, DOWN_DEBOUNCE_TICKS_GPU
    )
    return nxt, cs, fs, ds, 0, 0


def cpu_stock_khz(hw: int, cpu_turbo: bool = False) -> int:
    """Grace GB10 stock CPU cap: 3.60 GHz X925 / 2.60 GHz A725 (opt-in turbo: 3.90 / 2.81 GHz w/ WFET)."""
    if cpu_turbo:
        if hw >= 3500000:
            return min(hw, 3900000)
        if hw >= 2700000:
            return min(hw, 2808000)
        return hw
    if hw >= 3500000:
        return min(hw, 3600000)
    if hw >= 2700000:
        return min(hw, 2600000)
    return hw


def apply_cpu(level: str, cpu_turbo: bool = False) -> None:
    for d in CPUFREQ.glob('policy*'):
        hw = int((d / 'cpuinfo_max_freq').read_text())
        k = CPU_KHZ[level]
        (d / 'scaling_max_freq').write_text(f'{cpu_stock_khz(hw, cpu_turbo=cpu_turbo) if k is None else min(hw, k)}\n')


def atomic(p: pathlib.Path, x: dict, do_fsync: bool = False) -> None:
    t = p.with_suffix('.tmp')
    with t.open('w') as h:
        h.write(json.dumps(x))
        h.flush()
        if do_fsync:
            os.fsync(h.fileno())
    t.replace(p)


def discover_zones() -> list[tuple[str, str, str, pathlib.Path]]:
    """Return (zone_name, ztype, acpi_tag, temp_path) sorted by zone index."""
    out = []
    for z in sorted(pathlib.Path('/sys/class/thermal').glob('thermal_zone*')):
        tp = z / 'temp'
        if not tp.exists():
            continue
        try:
            ztype = (z / 'type').read_text().strip()
        except Exception:
            ztype = z.name
        try:
            acpi = (z / 'device' / 'path').read_text().strip().rsplit('.', 1)[-1]
        except Exception:
            acpi = z.name
        out.append((z.name, ztype, acpi, tp))
    return out


def discover_acpi_fans() -> list[tuple[pathlib.Path, int]]:
    out = []
    for d in sorted(pathlib.Path('/sys/class/thermal').glob('cooling_device*')):
        tp, cur, mx = d / 'type', d / 'cur_state', d / 'max_state'
        if not (tp.is_file() and cur.is_file() and mx.is_file()):
            continue
        try:
            if tp.read_text().strip() == 'Fan':
                out.append((cur, int(mx.read_text().strip())))
        except Exception:
            pass
    return out


def compute_fan_target(power_w: float, gpu_c: float, gpu_z_c: float, cur_state: int, hold_until: float, now: float) -> tuple[int, float]:
    """Feedforward acpi_fan floor: pre-spins on power/heat BEFORE die hotspots climb."""
    if power_w >= 45.0 or gpu_c >= 72.0 or gpu_z_c >= 80.0:
        return FAN_STATE_BURST, now + FAN_HOLD_SECS
    if power_w >= 18.0 or gpu_c >= 60.0 or gpu_z_c >= 70.0:
        if cur_state >= FAN_STATE_BURST and now < hold_until:
            return FAN_STATE_BURST, hold_until
        return FAN_STATE_WARM, max(hold_until, now + FAN_HOLD_SECS)
    if cur_state > FAN_STATE_IDLE and now < hold_until:
        return cur_state, hold_until
    return FAN_STATE_IDLE, 0.0


def apply_acpi_fans(acpi_fans: list[tuple[pathlib.Path, int]], target: int) -> int:
    applied = 0
    for cur_path, max_st in acpi_fans:
        val = max(0, min(max_st, int(target)))
        try:
            cur_path.write_text(f'{val}\n')
            applied = val
        except Exception:
            pass
    return applied


def discover_fans() -> list[pathlib.Path]:
    out = []
    for f in sorted(pathlib.Path('/sys/class/hwmon').glob('hwmon*/fan*_input')):
        if f.is_file():
            out.append(f)
    return out


def read_fans(fan_paths: list[pathlib.Path]) -> list[int]:
    vals = []
    for p in fan_paths:
        try:
            vals.append(int(p.read_text().strip()))
        except Exception:
            pass
    return vals


def read_meminfo_kb() -> tuple[int, int]:
    avail = swap_free = 0
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    avail = int(line.split()[1])
                elif line.startswith('SwapFree:'):
                    swap_free = int(line.split()[1])
    except Exception:
        pass
    return avail, swap_free


def read_all(
    nvml: NvmlHandle,
    zone_defs: list[tuple[str, str, str, pathlib.Path]],
    fan_paths: list[pathlib.Path],
):
    zones = {}
    gpu_zone_vals = []
    cpu_zone_vals = []
    zone_vals_int = []
    for zname, _ztype, acpi, zpath in zone_defs:
        try:
            raw = int(zpath.read_text())
            c = raw / 1000.0
            zones[zname] = c
            zone_vals_int.append(raw // 1000)
            if acpi in ('TGPU', 'TUNC'):
                gpu_zone_vals.append(c)
            elif acpi in ('TS0E', 'TS0P', 'TS1E', 'TS1P'):
                cpu_zone_vals.append(c)
            elif acpi != 'TSOC':
                # Fallback for non-standard boards lacking TS* tags; never bucket TSOC (= max(CPU, TGPU)) into CPU
                cpu_zone_vals.append(c)
        except Exception:
            zone_vals_int.append(None)
    if not zones:
        raise RuntimeError('no host thermal sensors')
    all_max = max(zones.values())
    gpu_z = max(gpu_zone_vals) if gpu_zone_vals else all_max
    cpu_z = max(cpu_zone_vals) if cpu_zone_vals else all_max
    temp, sm_mhz, power_w, reasons = nvml.query()
    sw_th = bool(reasons & NVML_REASON_SW_THERMAL)
    hw_th = bool(reasons & NVML_REASON_HW_THERMAL)
    sw_pwr = bool(reasons & NVML_REASON_SW_POWER_CAP)
    hw_slow = bool(reasons & NVML_REASON_HW_SLOWDOWN)
    extra = dict(
        sm_mhz=sm_mhz,
        power_w=power_w,
        zones=zones,
        gpu_zone_max_c=round(gpu_z, 1),
        cpu_zone_max_c=round(cpu_z, 1),
        fan_rpm=read_fans(fan_paths),
        sw_thermal='Active' if sw_th else 'Not Active',
        hw_thermal='Active' if hw_th else 'Not Active',
        sw_power_cap='Active' if sw_pwr else 'Not Active',
        hw_slowdown='Active' if hw_slow else 'Not Active',
        _zone_ints=zone_vals_int,
    )
    return temp, gpu_z, cpu_z, all_max, sw_th, hw_th, extra


class ThermalCsvLogger:
    """1 Hz thermal telemetry CSV logger with 60 s fdatasync cadence (avoids 1 Hz NVMe flush storms)."""
    def __init__(self, zone_defs: list[tuple[str, str, str, pathlib.Path]]) -> None:
        self.host = socket.gethostname()
        self.zone_names = [zt for _, zt, _, _ in zone_defs]
        self.day = ''
        self.fh = None
        self.last_write = 0.0
        self.last_fsync = 0.0
        try:
            THERMAL_DIR.mkdir(parents=True, exist_ok=True)
            self.enabled = True
        except Exception:
            self.enabled = False

    def _rotate_if_needed(self, now: float) -> None:
        today = datetime.datetime.fromtimestamp(now, datetime.timezone.utc).strftime('%Y-%m-%d')
        if today == self.day and self.fh is not None:
            return
        if self.fh is not None:
            try:
                self.fh.close()
            except Exception:
                pass
            self.fh = None
        self.day = today
        out = THERMAL_DIR / f'thermal-{self.host}-{today}.csv'
        need_hdr = not out.exists() or out.stat().st_size == 0
        self.fh = out.open('a', buffering=1)
        if need_hdr:
            hdr = 'ts,gpu_temp_c,gpu_power_w,gpu_sm_mhz,sw_thermal,hw_thermal,sw_power_cap,hw_slowdown,cpu0_khz,mem_avail_kb,swap_free_kb'
            for n in self.zone_names:
                hdr += f',zone_{n}'
            self.fh.write(hdr + '\n')
            self.fh.flush()
            os.fdatasync(self.fh.fileno())
        cutoff = now - THERMAL_KEEP_DAYS * 86400
        for p in THERMAL_DIR.glob('thermal-*.csv'):
            try:
                if p.stat().st_mtime < cutoff:
                    p.unlink()
            except Exception:
                pass

    def maybe_write(self, now: float, temp: float | None, extra: dict | None) -> None:
        if not self.enabled or now - self.last_write < 0.95:
            return
        self.last_write = now
        try:
            self._rotate_if_needed(now)
            ts = datetime.datetime.fromtimestamp(now, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
            try:
                cpu0 = (CPUFREQ / 'policy0/scaling_cur_freq').read_text().strip()
            except Exception:
                cpu0 = ''
            mem_avail, swap_free = read_meminfo_kb()
            if temp is not None and extra is not None:
                sw_t = extra['sw_thermal'].replace(' ', '')
                hw_t = extra['hw_thermal'].replace(' ', '')
                sw_p = extra['sw_power_cap'].replace(' ', '')
                hw_s = extra['hw_slowdown'].replace(' ', '')
                gpu_part = f"{int(round(temp))},{extra['power_w']:.2f},{extra['sm_mhz']},{sw_t},{hw_t},{sw_p},{hw_s}"
                zpart = ''.join(f",{'' if v is None else v}" for v in extra.get('_zone_ints', []))
            else:
                gpu_part = ',,,,,,'
                zpart = ',' * len(self.zone_names)
            self.fh.write(f'{ts},{gpu_part},{cpu0},{mem_avail},{swap_free}{zpart}\n')
            self.fh.flush()
            if now - self.last_fsync >= THERMAL_FSYNC_SECS:
                os.fdatasync(self.fh.fileno())
                self.last_fsync = now
        except Exception:
            pass


def read_dmi_product_name(path: pathlib.Path = pathlib.Path('/sys/class/dmi/id/product_name')) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ''


def detect_non_fe(acpi_fans: list[pathlib.Path] | None = None, dmi_product: str | None = None) -> bool:
    """Detect partner GB10 systems (ASUS Ascent GX10 / Acer Veriton GN100) via DMI product_name.

    NVIDIA Founders Edition reports `NVIDIA_DGX_Spark` (contains `DGX_Spark`) and keeps
    strict VRM/thermal protection (`non_fe=False`). Fails CLOSED (`False`, safe Founders
    Edition thresholds) whenever DMI is unreadable or empty.
    """
    _ = acpi_fans
    prod = read_dmi_product_name() if dmi_product is None else dmi_product.strip()
    if not prod:
        return False
    return 'DGX_Spark' not in prod


def restore_default_clocks(
    nvml: object | None,
    cpu_turbo: bool = False,
    acpi_fans: list[tuple[pathlib.Path, int]] | None = None,
    apply_cpu_fn=None,
) -> None:
    """Best-effort restoration of stock GPU/CPU/fan clock policy on clean shutdown."""
    if nvml is not None and hasattr(nvml, 'set_gpu_cap'):
        try:
            nvml.set_gpu_cap(None)
        except Exception:
            pass
    cpu_fn = apply_cpu if apply_cpu_fn is None else apply_cpu_fn
    try:
        cpu_fn('stock', cpu_turbo=cpu_turbo)
    except Exception:
        pass
    if acpi_fans:
        try:
            apply_acpi_fans(acpi_fans, FAN_STATE_IDLE)
        except Exception:
            pass


def test() -> None:
    ok = lambda g, gz, cz=75.0, sw=False, hw=False: (g, gz, cz, sw, hw, False)
    err = (0.0, 0.0, 0.0, False, False, True)
    # Decoupled: hot CPU (90 C TS0P) must NOT throttle GPU when GPU=74 C & TGPU=82 C
    assert (cpu_need(ok(74, 82.0, 90.0)), gpu_need(ok(74, 82.0, 90.0))) == ('caps', 'stock')
    # Hot TGPU (88 C) steps GPU to warm while cool CPU stays stock
    assert (cpu_need(ok(74, 88.0, 78.0)), gpu_need(ok(74, 88.0, 78.0))) == ('stock', 'warm')
    assert gpu_need(ok(79.9, 87.9, 87.9)) == 'stock'
    assert gpu_need(ok(80.0, 80.0)) == 'warm'
    assert gpu_need(ok(82.0, 80.0)) == 'caps'
    assert gpu_need(ok(84.0, 80.0)) == 'hot'
    assert gpu_need(ok(85.5, 80.0)) == 'emerg'
    assert gpu_need(ok(70.0, 91.0)) == 'caps'
    assert gpu_need(ok(70.0, 93.5)) == 'hot'
    assert gpu_need(ok(70.0, 95.5)) == 'emerg'
    assert cpu_need(ok(60.0, 60.0, 89.9)) == 'stock'
    assert cpu_need(ok(60.0, 60.0, 90.0)) == 'caps'
    assert cpu_need(ok(60.0, 60.0, 93.0)) == 'hot'
    assert cpu_need(ok(60.0, 60.0, 96.0)) == 'emerg'
    assert gpu_need(ok(60, 70, 70, sw=True)) == 'stock'
    assert gpu_need(ok(60, 70, 70, hw=True)) == 'hot'
    assert (cpu_need(err), gpu_need(err)) == ('caps', 'caps')
    l22 = make_gpu_ladder(2200, 2200)
    l24 = make_gpu_ladder(2400, 2520)
    assert l22['stock'] == 2200 and l22['stock'] > l22['warm'] > l22['caps'] > l22['hot'] > l22['emerg']
    assert l24['boost'] == 2520 and l24['stock'] == 2400 and l24['warm'] == 2200 and l24['warm'] > l24['caps'] > l24['hot'] > l24['emerg']
    # Graduated 1-step-at-a-time down-ladder (3x warm + 1x caps -> warm, not caps)
    lvl, cs, fs, ds = 'stock', None, None, 0
    for _ in range(3):
        lvl, cs, fs, ds = step(GPU_ORDER, lvl, 'warm', False, cs, 0.0, 8.0, False, fs, ds, DOWN_DEBOUNCE_TICKS_GPU)
        assert lvl == 'stock'
    lvl, cs, fs, ds = step(GPU_ORDER, lvl, 'caps', False, cs, 0.0, 8.0, False, fs, ds, DOWN_DEBOUNCE_TICKS_GPU)
    assert lvl == 'warm' and ds == 0
    for _ in range(3):
        lvl, cs, fs, ds = step(GPU_ORDER, lvl, 'caps', False, cs, 0.0, 8.0, False, fs, ds, DOWN_DEBOUNCE_TICKS_GPU)
        assert lvl == 'warm'
    lvl, cs, fs, ds = step(GPU_ORDER, lvl, 'caps', False, cs, 0.0, 8.0, False, fs, ds, DOWN_DEBOUNCE_TICKS_GPU)
    assert lvl == 'caps' and ds == 0
    lvl_h1, _, _, ds_h1 = step(GPU_ORDER, 'caps', 'hot', False, None, 0.0, 10.0, False, None, 0, DOWN_DEBOUNCE_TICKS_GPU)
    assert lvl_h1 == 'caps' and ds_h1 == 1
    lvl_h2, _, _, ds_h2 = step(GPU_ORDER, 'caps', 'hot', False, None, 0.0, 10.0, False, None, ds_h1, DOWN_DEBOUNCE_TICKS_GPU)
    assert lvl_h2 == 'hot' and ds_h2 == 0
    lvl_e, _, _, _ = step(GPU_ORDER, 'stock', 'emerg', False, None, 0.0, 15.0, False, None, 0, DOWN_DEBOUNCE_TICKS_GPU)
    assert lvl_e == 'emerg'
    # Active-band boost never arms at idle (< 22 W), arms after 2 steady decode ticks (22..56 W),
    # and drops in 1 tick on idle (< 20 W) or prefill (>= 60 W).
    g_lvl, g_cs, g_fs, g_ds, g_bs, g_pf = 'stock', None, None, 0, 0, 0
    for _ in range(5):
        g_lvl, g_cs, g_fs, g_ds, g_bs, g_pf = gpu_step_v11(g_lvl, ok(55, 60), 14.0, 14.0, g_cs, g_fs, 1.0, g_ds, g_bs, g_pf, True)
        assert g_lvl == 'stock' and g_bs == 0
    g_lvl, g_cs, g_fs, g_ds, g_bs, g_pf = gpu_step_v11('stock', ok(68, 74), 42.0, 40.0, None, None, 2.0, 0, 0, 0, True)
    assert g_lvl == 'stock' and g_bs == 1
    g_lvl, g_cs, g_fs, g_ds, g_bs, g_pf = gpu_step_v11(g_lvl, ok(69, 75), 43.0, 42.0, g_cs, g_fs, 2.5, g_ds, g_bs, g_pf, True)
    assert g_lvl == 'boost'
    g_lvl2, *_ = gpu_step_v11('boost', ok(62, 66), 15.0, 43.0, None, None, 3.0, 0, 0, 0, True)
    assert g_lvl2 == 'stock'
    g_lvl3, *_ = gpu_step_v11('boost', ok(70, 76), 65.0, 43.0, None, None, 3.0, 0, 0, 0, True)
    assert g_lvl3 == 'stock'
    g_lvl, g_cs, g_fs, g_ds, g_bs, g_pf = gpu_step_v11('stock', ok(79.0, 86.0), 75.0, 72.0, None, None, 4.0, 0, 0, 0, True)
    assert g_lvl == 'stock' and g_pf == 1
    g_lvl, g_cs, g_fs, g_ds, g_bs, g_pf = gpu_step_v11(g_lvl, ok(79.5, 87.0), 76.0, 75.0, g_cs, g_fs, 4.5, g_ds, g_bs, g_pf, True)
    assert g_lvl == 'warm'
    g_lvl, g_cs, g_fs, g_ds, g_bs, g_pf = gpu_step_v11('warm', ok(74.0, 81.0), 42.0, 44.0, None, None, 10.0, 0, 0, 0, True)
    assert g_lvl == 'warm' and g_cs == 10.0
    g_lvl, g_cs, g_fs, g_ds, g_bs, g_pf = gpu_step_v11('warm', ok(74.0, 81.0), 42.0, 42.0, g_cs, g_fs, 13.0, 0, 0, 0, True)
    assert g_lvl == 'stock'
    g_lvl, g_cs, g_fs, g_ds, g_bs, g_pf = gpu_step_v11('emerg', ok(74.0, 80.0), 38.0, 38.0, None, None, 20.0, 0, 0, 0, True)
    assert g_lvl == 'emerg' and g_fs == 20.0
    g_lvl, g_cs, g_fs, g_ds, g_bs, g_pf = gpu_step_v11('emerg', ok(74.0, 80.0), 38.0, 38.0, g_cs, g_fs, 25.0, 0, 0, 0, True)
    assert g_lvl == 'hot'
    st, hu = compute_fan_target(55.0, 62.0, 70.0, 0, 0.0, 10.0)
    assert st == FAN_STATE_BURST and hu == 40.0
    st2, _ = compute_fan_target(12.0, 55.0, 60.0, st, hu, 20.0)
    assert st2 == FAN_STATE_BURST
    st3, _ = compute_fan_target(12.0, 55.0, 60.0, st, hu, 41.0)
    assert st3 == FAN_STATE_IDLE
    assert step(GPU_ORDER, 'warm', 'stock', gpu_cool('warm', ok(76, 84)), None, 0, RECOVER_SECS_GPU['warm'], False, None, 0, DOWN_DEBOUNCE_TICKS_GPU) == ('warm', 0, None, 0)
    assert step(GPU_ORDER, 'warm', 'stock', gpu_cool('warm', ok(76, 84)), 0, 6.0, RECOVER_SECS_GPU['warm'], False, None, 0, DOWN_DEBOUNCE_TICKS_GPU) == ('stock', None, None, 0)
    cool_r = ok(71, 80, 80)
    assert gpu_fast_cool(cool_r) and cpu_fast_cool(cool_r)
    lvl, cs, fs, ds = step(GPU_ORDER, 'hot', 'stock', gpu_cool('hot', cool_r), None, 0.0, RECOVER_SECS_GPU['hot'], True, None, 0, DOWN_DEBOUNCE_TICKS_GPU)
    assert lvl == 'hot'
    lvl, cs, fs, ds = step(GPU_ORDER, 'hot', 'stock', gpu_cool('hot', cool_r), cs, 5.0, RECOVER_SECS_GPU['hot'], True, fs, ds, DOWN_DEBOUNCE_TICKS_GPU)
    assert (lvl, cs, fs, ds) == ('stock', None, None, 0)
    assert cpu_stock_khz(2808000) == 2600000 and cpu_stock_khz(3900000) == 3600000
    assert cpu_stock_khz(2808000, cpu_turbo=True) == 2808000 and cpu_stock_khz(3900000, cpu_turbo=True) == 3900000
    # Non-FE GB10 partners keep >= 2200 MHz ('warm') floor at 86 C unless hw_thermal active;
    # Founders Edition (non_fe=False) preserves strict 85.5 C -> 'emerg' protection.
    assert gpu_need(ok(86.0, 91.5), non_fe=True) == 'warm'
    assert gpu_need(ok(86.0, 91.5), non_fe=False) == 'emerg'
    assert gpu_need(ok(86.0, 91.5, hw=True), non_fe=True) == 'hot'
    assert gpu_need(ok(90.5, 91.5, hw=True), non_fe=True) == 'emerg'
    g_nfe, *_ = gpu_step_v11('warm', ok(86.0, 91.5), 65.0, 65.0, None, None, 10.0, 0, 0, 0, True, non_fe=True)
    assert g_nfe == 'warm'
    assert THERMAL_FSYNC_SECS >= 30.0
    assert detect_non_fe([], dmi_product='NVIDIA_DGX_Spark') is False
    assert detect_non_fe([], dmi_product='GX10') is True
    assert detect_non_fe([], dmi_product='Acer Veriton GN100') is True
    # Fail CLOSED (safe FE thresholds) whenever DMI is unreadable, empty, or whitespace-only
    assert detect_non_fe([], dmi_product='') is False
    assert detect_non_fe([], dmi_product='   ') is False
    assert detect_non_fe([pathlib.Path('/fake')], dmi_product='') is False
    # Clean shutdown restoration restores default GPU & CPU clock policy without raising
    restored: list[tuple[str, object]] = []
    class _MockNvml:
        def set_gpu_cap(self, mhz: int | None) -> None:
            restored.append(('gpu', mhz))
    restore_default_clocks(
        _MockNvml(),
        cpu_turbo=False,
        acpi_fans=None,
        apply_cpu_fn=lambda lvl, cpu_turbo=False: restored.append(('cpu', (lvl, cpu_turbo))),
    )
    assert restored == [('gpu', None), ('cpu', ('stock', False))]
    print('61 decoupled CPU/GPU, active-band boost, fail-closed DMI/2200MHz floor, graceful shutdown, 60s CSV fsync tests passed (v11.2 NVML)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(
        description='Zero-spawn NVML GB10 / DGX Spark thermal & GPU/CPU clock governor (v11.2).'
    )
    ap.add_argument('--self-test', action='store_true', help='Run offline state-machine unit tests and exit')
    ap.add_argument('--ceiling', type=int, default=None, help='GPU stock ceiling MHz (1800..2500; default 2400 or /etc/spark-clock-ceiling-mhz)')
    ap.add_argument('--boost-mhz', type=int, default=None, help='Active-band steady decode boost MHz (ceiling..2600; default 2520, set =ceiling to disable)')
    ap.add_argument('--cpu-turbo', action='store_true', help='Opt-in CPU turbo lift (X925 3.90 GHz / A725 2.81 GHz; pair with DS41_HOST_WFET=1)')
    a = ap.parse_args()
    if a.self_test:
        test()
        raise SystemExit

    ceiling_mhz = resolve_ceiling_mhz(a.ceiling)
    boost_mhz = resolve_boost_mhz(a.boost_mhz, ceiling_mhz)
    boost_enabled = boost_mhz > ceiling_mhz
    cpu_turbo = resolve_cpu_turbo(a.cpu_turbo)
    GPU_MHZ = make_gpu_ladder(ceiling_mhz, boost_mhz)

    set_process_comm('spark-clock')
    R.mkdir(exist_ok=True)
    zone_defs = discover_zones()
    fan_paths = discover_fans()
    acpi_fans = discover_acpi_fans()
    dmi_product = read_dmi_product_name()
    non_fe = detect_non_fe(acpi_fans, dmi_product=dmi_product)
    nvml = NvmlHandle()
    csv_log = ThermalCsvLogger(zone_defs)

    now = time.monotonic()
    try:
        g0, gz0, cz0, _am0, sw0, hw0, _ = read_all(nvml, zone_defs, fan_paths)
        init_r = (g0, gz0, cz0, sw0, hw0, False)
        cpu = 'stock' if cpu_need(init_r) == 'stock' and cz0 < 85.0 else max(cpu_need(init_r), 'caps', key=CPU_ORDER.index)
        gpu = 'stock' if gpu_need(init_r, non_fe=non_fe) == 'stock' and g0 < 76.0 and gz0 < 84.0 else max(gpu_need(init_r, non_fe=non_fe), 'caps', key=GPU_ORDER.index)
    except Exception:
        cpu, gpu = 'caps', 'caps'
    cpu_since = now if cpu != 'stock' else None
    gpu_since = now if gpu != 'stock' else None
    cpu_fast_since = None
    gpu_fast_since = None
    cpu_down_streak = 0
    gpu_down_streak = 0
    gpu_boost_streak = 0
    gpu_prefill_streak = 0
    prev_power_w: float | None = None
    hw_th_streak = 0
    acpi_fan_state = 0
    acpi_fan_hold_until = 0.0
    seq = 0
    apply_cpu(cpu, cpu_turbo=cpu_turbo)
    nvml.set_gpu_cap(GPU_MHZ[gpu])
    print(f'guard v11.2 (NVML active-band boost={boost_mhz if boost_enabled else "off"} dmi="{dmi_product or "unknown"}" non_fe={non_fe} cpu_turbo={cpu_turbo} csv_fsync={THERMAL_FSYNC_SECS:.0f}s) start: cpu={cpu} gpu={gpu} ({GPU_MHZ[gpu]} MHz, ceiling={ceiling_mhz}) fans={len(fan_paths)} acpi_fans={len(acpi_fans)} poll={POLL_SECS}s', flush=True)

    shutdown_signal: list[int] = []

    def _on_shutdown(signum: int, _frame: object) -> None:
        shutdown_signal.append(signum)

    signal.signal(signal.SIGTERM, _on_shutdown)
    signal.signal(signal.SIGINT, _on_shutdown)

    log = (R / 'clock-control-v3.jsonl').open('a', buffering=1)
    last_log_fsync = now
    try:
        while not shutdown_signal:
            start = time.monotonic()
            wall = time.time()
            x: dict = {'time': wall, 'seq': seq}
            seq += 1
            g_val = None
            extra_raw = None
            cur_power_w = 0.0
            try:
                g, gz, cz, am, sw_th, hw_th, extra = read_all(nvml, zone_defs, fan_paths)
                g_val = g
                extra_raw = extra
                cur_power_w = float(extra.get('power_w', 0.0))
                hw_th_streak = (hw_th_streak + 1) if hw_th else 0
                eff_hw_th = hw_th_streak >= HW_TH_DEBOUNCE_TICKS
                r = (g, gz, cz, sw_th, eff_hw_th, False)
                extra_pub = {k: v for k, v in extra.items() if not k.startswith('_')}
                x.update(temp=g, zone_max_c=round(am, 1), thermal=(sw_th or hw_th), **extra_pub)
                if acpi_fans:
                    tgt_fan, acpi_fan_hold_until = compute_fan_target(cur_power_w, g, gz, acpi_fan_state, acpi_fan_hold_until, start)
                    if tgt_fan != acpi_fan_state:
                        acpi_fan_state = apply_acpi_fans(acpi_fans, tgt_fan)
                x['acpi_fan_state'] = acpi_fan_state
            except Exception as e:
                hw_th_streak = 0
                r = (0.0, 0.0, 0.0, False, False, True)
                x['error'] = repr(e)

            changed = False
            for side in ('cpu', 'gpu'):
                if side == 'cpu':
                    cur, since, fsince, dstreak, order = cpu, cpu_since, cpu_fast_since, cpu_down_streak, CPU_ORDER
                    need = cpu_need(r)
                    cool = cur != 'stock' and cpu_cool(cur, r)
                    fcool = cur != 'stock' and cpu_fast_cool(r)
                    rec_s = RECOVER_SECS_CPU
                    dmap = DOWN_DEBOUNCE_TICKS_CPU
                    new, since, fsince, dstreak = step(order, cur, need, cool, since, start, rec_s, fcool, fsince, dstreak, dmap)
                else:
                    cur = gpu
                    new, since, fsince, dstreak, gpu_boost_streak, gpu_prefill_streak = gpu_step_v11(
                        gpu, r, cur_power_w, prev_power_w, gpu_since, gpu_fast_since, start,
                        gpu_down_streak, gpu_boost_streak, gpu_prefill_streak, boost_enabled, non_fe=non_fe
                    )
                if new != cur:
                    try:
                        if side == 'cpu':
                            apply_cpu(new, cpu_turbo=cpu_turbo)
                        else:
                            nvml.set_gpu_cap(GPU_MHZ[new])
                        print(f'{side} {cur} -> {new}: gpu {x.get("temp")} C gpu_z {x.get("gpu_zone_max_c")} C cpu_z {x.get("cpu_zone_max_c")} C pwr {cur_power_w:.1f} W error {x.get("error")}', flush=True)
                        x[f'{side}_change'] = f'{cur}->{new}'
                        cur = new
                        changed = True
                        atomic(R / 'last-change.json', x, do_fsync=True)
                    except Exception as e:
                        x[f'{side}_apply_error'] = repr(e)
                if side == 'cpu':
                    cpu, cpu_since, cpu_fast_since, cpu_down_streak = cur, since, fsince, dstreak
                else:
                    gpu, gpu_since, gpu_fast_since, gpu_down_streak = cur, since, fsince, dstreak
            prev_power_w = None if r[5] else cur_power_w

            x['cpu_level'], x['gpu_level'] = cpu, gpu
            x['gpu_cap_mhz'] = GPU_MHZ[gpu]
            x['cap_mhz'] = GPU_MHZ[gpu]
            x['ceiling_mhz'] = ceiling_mhz
            x['boost_mhz'] = boost_mhz if boost_enabled else ceiling_mhz
            x['non_fe'] = non_fe
            x['cpu_turbo'] = cpu_turbo
            x['cpu_max_khz'] = sorted({int(p.read_text()) for p in CPUFREQ.glob('policy*/scaling_max_freq')})
            atomic(R / 'clock-status.json', x, do_fsync=False)
            log.write(json.dumps(x) + '\n')
            if changed or (start - last_log_fsync >= THERMAL_FSYNC_SECS):
                log.flush()
                os.fsync(log.fileno())
                last_log_fsync = start
            csv_log.maybe_write(wall, g_val, extra_raw)

            if log.tell() > 16 * 1024 * 1024:
                log.close()
                for i in range(3, 0, -1):
                    src = R / ('clock-control-v3.jsonl' + (f'.{i - 1}' if i > 1 else ''))
                    if src.exists():
                        src.replace(R / f'clock-control-v3.jsonl.{i}')
                log = (R / 'clock-control-v3.jsonl').open('a', buffering=1)
            if not shutdown_signal:
                time.sleep(max(0.05, POLL_SECS - (time.monotonic() - start)))
    finally:
        sig_label = signal.Signals(shutdown_signal[0]).name if shutdown_signal else 'EXIT'
        print(f'guard v11.2 shutdown ({sig_label}): restoring default GPU/CPU clock policy', flush=True)
        restore_default_clocks(nvml, cpu_turbo=cpu_turbo, acpi_fans=acpi_fans)
        try:
            log.flush()
            os.fsync(log.fileno())
            log.close()
        except Exception:
            pass
        if csv_log.fh is not None:
            try:
                csv_log.fh.flush()
                os.fdatasync(csv_log.fh.fileno())
                csv_log.fh.close()
            except Exception:
                pass
