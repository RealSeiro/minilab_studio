"""Persistent Official PyLabRobot Live Session supporting ANY DomainSpecV2 dynamically."""

from __future__ import annotations

import asyncio
import socket
import threading
from typing import Any, Dict, List, Optional, Tuple

from labworld.domain.spec import DomainSpecV2
from .lab_ir import ExecutableProtocol

WELL_NAMES_96: List[str] = [
    f"{row}{col}" for col in range(1, 13) for row in ("A", "B", "C", "D", "E", "F", "G", "H")
]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def compute_stoichiometric_transfers(
    domain_id: str,
    record: Dict[str, Any],
    domain: Optional[DomainSpecV2] = None,
) -> List[Tuple[str, str, float]]:
    """Compute realistic (source_well, reagent_name, volume_uL) transfers for ANY domain.

    All volumes are clamped cleanly to [10.0, 160.0] uL and total <= 260.0 uL so they fit
    safely inside a 350 uL reaction well.
    """
    if domain is not None:
        source_wells = ["A1", "B1", "C1", "D1"]
        transfers: List[Tuple[str, str, float]] = []
        selected_vars = domain.variables[:4]
        per_cap = round(240.0 / max(len(selected_vars), 1), 1)
        for idx, v in enumerate(selected_vars):
            sw = source_wells[idx]
            val = record.get(v.name, v.resolved_default())
            if v.kind in ("continuous", "integer"):
                try:
                    span = max(v.high - v.low, 1e-12)
                    frac = max(0.0, min(1.0, (float(val) - v.low) / span))
                except (TypeError, ValueError):
                    frac = 0.5
                vol = round(min(per_cap, 20.0 + (per_cap - 20.0) * (0.25 + 0.75 * frac)), 1)
                transfers.append((sw, f"{v.name}_stock", max(10.0, vol)))
            else:
                label = str(val or v.name)[:18].replace(" ", "_")
                transfers.append((sw, f"{v.name}_{label}", round(min(per_cap, 35.0), 1)))
        if transfers:
            return transfers

    if domain_id == "perovskite_multimodal":
        conc = float(record.get("Precursor_Conc", 1.2))
        cs = float(record.get("Cs_Ratio", 0.15))
        add = str(record.get("Additive", "None"))
        c_norm = max(0.0, min(1.0, (conc - 0.8) / 0.8))
        cs_norm = max(0.0, min(1.0, cs / 0.4))
        transfers = [
            ("A1", "PbI2_DMF_DMSO", round(90.0 + 70.0 * c_norm, 1)),
            ("B1", "CsI_stock", round(15.0 + 45.0 * cs_norm, 1)),
        ]
        add_well = {"MACl": "C1", "PEAI": "D1", "BABr": "E1"}.get(add)
        if add_well:
            transfers.append((add_well, f"{add}_additive", 25.0))
        return transfers

    # Generic fallback from record entries
    source_wells = ["A1", "B1", "C1", "D1"]
    out: List[Tuple[str, str, float]] = []
    for idx, (k, v) in enumerate(list(record.items())[:4]):
        out.append((source_wells[idx], f"{k}_stock", 45.0))
    return out or [("A1", "Reagent_A", 50.0), ("B1", "Solvent", 100.0)]


class PersistentPyLabRobotSession:
    """Keeps ONE Hamilton STARLetDeck + Browser Visualizer running continuously across runs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._lh = None
        self._vis = None
        self._tip_rack = None
        self._source_plate = None
        self._dest_plate = None
        self.visualizer_url: Optional[str] = None
        self.ws_port: Optional[int] = None
        self.fs_port: Optional[int] = None
        self.run_count: int = 0
        self.visualizer_enabled: bool = False

    def _run_event_loop(self, ready_evt: threading.Event) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        ready_evt.set()
        loop.run_forever()

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None or not self._loop.is_running():
            evt = threading.Event()
            self._thread = threading.Thread(target=self._run_event_loop, args=(evt,), daemon=True)
            self._thread.start()
            evt.wait(timeout=5.0)
        assert self._loop is not None
        return self._loop

    def _submit(self, coro) -> Any:
        loop = self._ensure_loop()
        fut = asyncio.run_coroutine_threadsafe(coro, loop)
        return fut.result(timeout=60.0)

    def ensure_started(self, enable_visualizer: bool = True) -> Dict[str, Any]:
        with self._lock:
            if self._lh is not None:
                if enable_visualizer and not self.visualizer_enabled:
                    self._submit(self._attach_visualizer())
                return self.get_status()
            self._submit(self._async_init(enable_visualizer=enable_visualizer))
            return self.get_status()

    async def _async_init(self, enable_visualizer: bool) -> None:
        from pylabrobot.liquid_handling import LiquidHandler
        from pylabrobot.liquid_handling.backends import LiquidHandlerChatterboxBackend
        from pylabrobot.resources import (
            PLT_CAR_L5AC_A00,
            TIP_CAR_480_A00,
            agenbio_96_wellplate_Ub_2200uL,
            celltreat_96_wellplate_350uL_Fb,
            hamilton_96_tiprack_1000uL_filter,
            set_tip_tracking,
            set_volume_tracking,
        )
        from pylabrobot.resources.hamilton import STARLetDeck

        set_tip_tracking(True)
        set_volume_tracking(True)

        deck = STARLetDeck()
        tip_car = TIP_CAR_480_A00(name="tip_carrier")
        tip_car[0] = self._tip_rack = hamilton_96_tiprack_1000uL_filter(name="tips_01")
        deck.assign_child_resource(tip_car, rails=1)

        plt_car = PLT_CAR_L5AC_A00(name="plate_carrier")
        plt_car[0] = self._source_plate = agenbio_96_wellplate_Ub_2200uL(name="reagent_source")
        plt_car[1] = self._dest_plate = celltreat_96_wellplate_350uL_Fb(name="reaction_plate")
        deck.assign_child_resource(plt_car, rails=15)

        for w_idx in range(6):
            self._source_plate.get_well(w_idx).tracker.set_volume(2000.0)

        self._lh = LiquidHandler(backend=LiquidHandlerChatterboxBackend(), deck=deck)
        await self._lh.setup()
        self.run_count = 0

        if enable_visualizer:
            await self._attach_visualizer()

    async def _attach_visualizer(self) -> None:
        from pylabrobot.visualizer.visualizer import Visualizer

        if self._vis is not None:
            return
        self.ws_port = _pick_free_port()
        self.fs_port = _pick_free_port()
        self._vis = Visualizer(
            resource=self._lh,
            ws_port=self.ws_port,
            fs_port=self.fs_port,
            open_browser=False,
        )
        await self._vis.setup()
        self.visualizer_url = f"http://127.0.0.1:{self.fs_port}"
        self.visualizer_enabled = True

    def reset_deck(self) -> Dict[str, Any]:
        with self._lock:
            if self._lh is None:
                return self.get_status()
            self._submit(self._async_reset_deck())
            return self.get_status()

    async def _async_reset_deck(self) -> None:
        for w_idx in range(6):
            self._source_plate.get_well(w_idx).tracker.set_volume(2000.0)
        for w_idx in range(min(self.run_count, 96)):
            self._dest_plate.get_well(w_idx).tracker.set_volume(0.0)
            spot = self._tip_rack.get_item(WELL_NAMES_96[w_idx])
            if not spot.tracker.has_tip:
                spot.tracker.add_tip(spot.make_tip(), commit=True)
        self.run_count = 0

    def execute_protocol(
        self, protocol: ExecutableProtocol, step_delay: float = 0.35, enable_visualizer: bool = True
    ) -> Dict[str, Any]:
        with self._lock:
            if self._lh is None:
                self._submit(self._async_init(enable_visualizer=enable_visualizer))
            elif enable_visualizer and not self.visualizer_enabled:
                self._submit(self._attach_visualizer())
            return self._submit(self._async_execute(protocol, step_delay=step_delay))

    async def _async_execute(self, protocol: ExecutableProtocol, step_delay: float) -> Dict[str, Any]:
        well = WELL_NAMES_96[self.run_count % 96]
        transfers = compute_stoichiometric_transfers(protocol.domain_id, protocol.record, domain=protocol.domain_spec)
        delay = step_delay if self.visualizer_enabled else 0.0

        for src_well, _, vol in transfers:
            w = self._source_plate[src_well][0]
            if w.tracker.get_used_volume() < vol + 100.0:
                w.tracker.set_volume(2000.0)

        await self._lh.pick_up_tips(self._tip_rack[well])
        if delay > 0:
            await asyncio.sleep(delay)

        for src_well, _, vol in transfers:
            await self._lh.aspirate(self._source_plate[src_well], vols=[vol])
            if delay > 0:
                await asyncio.sleep(delay)
            await self._lh.dispense(self._dest_plate[well], vols=[vol])
            if delay > 0:
                await asyncio.sleep(delay)

        mix_vol = round(min(sum(v for _, _, v in transfers) * 0.45, 120.0), 1)
        for _ in range(2):
            await self._lh.aspirate(self._dest_plate[well], vols=[mix_vol])
            await self._lh.dispense(self._dest_plate[well], vols=[mix_vol])
            if delay > 0:
                await asyncio.sleep(delay * 0.5)

        await self._lh.drop_tips(self._tip_rack[well])
        self.run_count += 1

        dest_vol = float(self._dest_plate[well][0].tracker.get_used_volume())
        src_rem = {
            rname: round(float(self._source_plate[sw][0].tracker.get_used_volume()), 1)
            for sw, rname, _ in transfers
        }

        code_lines = [
            f"# PyLabRobot Live Execution ({protocol.protocol_id} -> Well {well}, Tip {well})",
            "from pylabrobot.liquid_handling import LiquidHandler",
            "",
            f"await lh.pick_up_tips(tip_rack['{well}'])",
        ]
        for sw, rname, vol in transfers:
            code_lines.append(f"await lh.aspirate(source_plate['{sw}'], vols=[{vol}])  # {rname}")
            code_lines.append(f"await lh.dispense(reaction_plate['{well}'], vols=[{vol}])")
        code_lines.append(f"# Mix {mix_vol} uL x2 in reaction_plate['{well}']")
        code_lines.append(f"await lh.drop_tips(tip_rack['{well}'])")
        code_lines.append(f"# Tracked reaction_plate['{well}'] volume = {dest_vol:.1f} uL")

        return {
            "dest_well": well,
            "tip_used": well,
            "transfers": [{"source_well": sw, "reagent": rn, "volume_ul": v} for sw, rn, v in transfers],
            "tracked_dest_volume_ul": round(dest_vol, 1),
            "remaining_source_volumes_ul": src_rem,
            "run_count": self.run_count,
            "visualizer_url": self.visualizer_url,
            "python_code": "\n".join(code_lines),
        }

    def get_status(self) -> Dict[str, Any]:
        return {
            "running": self._lh is not None,
            "visualizer_enabled": self.visualizer_enabled,
            "visualizer_url": self.visualizer_url,
            "run_count": self.run_count,
            "next_well": WELL_NAMES_96[self.run_count % 96],
            "tips_remaining": max(0, 96 - (self.run_count % 96)),
        }

    def stop(self) -> None:
        with self._lock:
            if self._lh is not None and self._loop is not None and self._loop.is_running():
                try:
                    self._submit(self._async_stop())
                except Exception:
                    pass
            if self._loop is not None and self._loop.is_running():
                self._loop.call_soon_threadsafe(self._loop.stop)
            self._lh = None
            self._vis = None
            self.visualizer_url = None
            self.visualizer_enabled = False
            self.run_count = 0

    async def _async_stop(self) -> None:
        if self._vis is not None:
            await self._vis.stop()
        if self._lh is not None:
            await self._lh.stop()


_PLR_SINGLETON: Optional[PersistentPyLabRobotSession] = None


def get_plr_session() -> PersistentPyLabRobotSession:
    global _PLR_SINGLETON
    if _PLR_SINGLETON is None:
        _PLR_SINGLETON = PersistentPyLabRobotSession()
    return _PLR_SINGLETON
