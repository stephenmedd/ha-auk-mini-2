"""Coordinator for the Auk Mini 2.

Keeps one connection open (like the Homey app's AukController): reconnects with
backoff, polls as a fallback for changes the device does not announce, and keeps
the device clock in step with local time (it has no time zone and drifts).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
import logging
import time

from homeassistant.components import bluetooth
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import CALLBACK_TYPE, HomeAssistant, callback
from homeassistant.helpers.event import async_call_later
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed
from homeassistant.util import dt as dt_util

from .ble import (
    AukConnectionError,
    AukError,
    AukLink,
    AukSession,
    async_open_link,
)
from .const import (
    BOUNDARY_REFRESH_DELAY,
    CLOCK_SYNC_INTERVAL,
    DOMAIN,
    FULL_POLL_INTERVAL,
    MODE_POLL_INTERVAL,
    RECONNECT_MAX,
    RECONNECT_MIN,
    UNAVAILABLE_GRACE,
)
from .protocol import AukState, GrowthMode, LightMode, Observation, wall_seconds_at

_LOGGER = logging.getLogger(__name__)

type AukConfigEntry = ConfigEntry[AukCoordinator]


class AukCoordinator(DataUpdateCoordinator[AukState]):
    """Manage the connection and state of one Auk Mini 2."""

    config_entry: AukConfigEntry

    def __init__(self, hass: HomeAssistant, entry: AukConfigEntry, address: str) -> None:
        """Initialise the coordinator."""
        super().__init__(
            hass,
            _LOGGER,
            config_entry=entry,
            name=f"{DOMAIN} {address}",
            update_interval=timedelta(seconds=MODE_POLL_INTERVAL),
        )
        self.address = address
        self.state = AukState()
        self.last_intensity = LightMode.FULL
        self._session: AukSession | None = None
        self._connect_lock = asyncio.Lock()
        self._stopped = False
        self._reconnect_delay = RECONNECT_MIN
        self._reconnect_unsub: CALLBACK_TYPE | None = None
        self._boundary_unsub: CALLBACK_TYPE | None = None
        self._grace_unsub: CALLBACK_TYPE | None = None
        self._unavailable = True
        self._last_full_read = 0.0
        self._last_clock_sync = 0.0
        self._growth_mode_unsupported = False

    # --- time -----------------------------------------------------------------

    def now_wall(self) -> int:
        """Local wall clock of Home Assistant's time zone, as wall seconds."""
        return wall_seconds_at(datetime.now(dt_util.UTC), dt_util.get_default_time_zone())

    # --- lifecycle ------------------------------------------------------------

    async def async_start(self) -> None:
        """Connect once; raise UpdateFailed if the device cannot be reached."""
        self._stopped = False
        try:
            await self._ensure_session()
        except Exception as err:
            raise UpdateFailed(f"Cannot connect to Auk Mini 2 {self.address}: {err}") from err

    async def async_stop(self) -> None:
        """Disconnect and cancel timers."""
        self._stopped = True
        for attr in ("_reconnect_unsub", "_boundary_unsub", "_grace_unsub"):
            if (unsub := getattr(self, attr)) is not None:
                unsub()
                setattr(self, attr, None)
        session, self._session = self._session, None
        if session is not None:
            await session.close()

    @property
    def connected(self) -> bool:
        """Return True while a session is open."""
        return self._session is not None and not self._session.is_closed

    @property
    def device_available(self) -> bool:
        """Available while connected, or within the grace period after a brief drop."""
        return self.connected or not self._unavailable

    # --- polling --------------------------------------------------------------

    async def _async_update_data(self) -> AukState:
        """Periodic poll (every MODE_POLL_INTERVAL)."""
        try:
            session = await self._ensure_session()
            if time.monotonic() - self._last_full_read >= FULL_POLL_INTERVAL:
                await self._read_all(session)
            else:
                await self._read_modes(session)
            if time.monotonic() - self._last_clock_sync >= CLOCK_SYNC_INTERVAL:
                await self._sync_clock(session)
        except Exception as err:
            session = self._session
            if session is not None:
                # A link that stops answering is useless and blocks other clients.
                _LOGGER.debug("Poll failed, reconnecting: %s", err)
                await self._drop_session(session)
            else:
                self._schedule_reconnect()
            if not self.device_available or self.state.light_mode is None:
                raise UpdateFailed(str(err)) from err
        return self.state

    async def async_refresh_device(self) -> None:
        """Re-read everything now."""
        session = await self._ensure_session()
        await self._read_all(session)
        self.async_set_updated_data(self.state)

    async def _read_all(self, session: AukSession) -> None:
        await session.read_light_mode()
        await session.read_cycle_start()
        await self._read_growth_mode(session)
        if self.state.firmware is None:
            try:
                await session.read_firmware()
            except AukConnectionError:
                raise
            except AukError as err:
                _LOGGER.debug("Firmware not readable: %s", err)
        try:
            await session.read_clock()
        except AukConnectionError:
            raise
        except AukError as err:
            _LOGGER.debug("Clock not readable: %s", err)
        self._last_full_read = time.monotonic()

    async def _read_modes(self, session: AukSession) -> None:
        await session.read_light_mode()
        await self._read_growth_mode(session)

    async def _read_growth_mode(self, session: AukSession) -> None:
        # Older firmware has no growth mode and answers ERR; don't keep asking.
        if self._growth_mode_unsupported:
            return
        try:
            await session.read_growth_mode()
        except AukConnectionError:
            raise
        except AukError as err:
            self._growth_mode_unsupported = True
            _LOGGER.debug("Growth mode not readable: %s", err)

    async def _sync_clock(self, session: AukSession) -> None:
        await session.sync_clock(self.now_wall())
        self._last_clock_sync = time.monotonic()
        self.state = AukState(
            self.state.light_mode,
            self.state.growth_mode,
            self.state.cycle_start,
            self.state.firmware,
            0,
        )

    # --- commands -------------------------------------------------------------

    async def async_set_light_mode(self, mode: LightMode) -> None:
        """Set the light mode."""
        session = await self._ensure_session()
        await session.set_light_mode(LightMode(mode))
        self.async_set_updated_data(self.state)

    async def async_set_growth_mode(self, mode: GrowthMode) -> None:
        """Set the growth mode."""
        session = await self._ensure_session()
        await session.set_growth_mode(GrowthMode(mode))
        self.async_set_updated_data(self.state)

    async def async_set_cycle_start(self, start_of_day: int) -> None:
        """Set the daily light-on time (seconds after local midnight)."""
        session = await self._ensure_session()
        await session.set_cycle_start(start_of_day, self.now_wall())
        self._last_clock_sync = time.monotonic()
        await session.read_cycle_start()
        self.async_set_updated_data(self.state)
        if self.state.cycle_start != start_of_day:
            raise AukError("The device did not keep the new light-on time")

    # --- connection -----------------------------------------------------------

    async def _ensure_session(self) -> AukSession:
        if self.connected:
            assert self._session is not None
            return self._session
        if self._stopped:
            raise AukConnectionError("Stopped")
        async with self._connect_lock:
            if self.connected:
                assert self._session is not None
                return self._session
            try:
                return await self._open_session()
            except Exception:
                self._schedule_reconnect(backoff=True)
                raise

    async def _open_session(self) -> AukSession:
        ble_device = bluetooth.async_ble_device_from_address(self.hass, self.address, True)
        if ble_device is None:
            raise AukConnectionError(
                f"Auk Mini 2 {self.address} not found by any connectable Bluetooth adapter or proxy"
            )
        holder: dict[str, AukSession] = {}

        def _on_data(data: bytes) -> None:
            if (session := holder.get("session")) is not None:
                session.handle_data(data)

        def _on_close() -> None:
            if (session := holder.get("session")) is not None:
                self.hass.loop.call_soon_threadsafe(self._handle_close, session)

        link: AukLink = await async_open_link(ble_device, self.name, _on_data, _on_close)
        session = AukSession(link, self._apply)
        holder["session"] = session
        try:
            await self._read_all(session)
            await self._sync_clock(session)
        except Exception:
            # The device takes one client at a time; never leave a half-set-up link holding it.
            await session.close()
            raise
        if self._stopped or session.is_closed:
            await session.close()
            raise AukConnectionError("Stopped or disconnected during setup")
        self._session = session
        self._reconnect_delay = RECONNECT_MIN
        self._cancel_reconnect()
        self._mark_connected()
        self.async_set_updated_data(self.state)
        return session

    @callback
    def _apply(self, observation: Observation) -> None:
        before = self.state
        self.state = before.apply(observation, self.now_wall())
        if self.state.light_mode in (LightMode.FULL, LightMode.DIM):
            self.last_intensity = self.state.light_mode
        if self.state != before:
            self.async_set_updated_data(self.state)
            self._schedule_boundary()

    @callback
    def _handle_close(self, session: AukSession) -> None:
        session.mark_closed()
        if self._session is not session:
            return
        self._session = None
        self._start_grace()
        if not self._stopped:
            self._schedule_reconnect()

    async def _drop_session(self, session: AukSession) -> None:
        await session.close()
        self._handle_close(session)

    @callback
    def _schedule_reconnect(self, backoff: bool = False) -> None:
        if self._stopped or self.connected or self._reconnect_unsub is not None:
            return
        delay = self._reconnect_delay
        if backoff:
            self._reconnect_delay = min(delay * 2, RECONNECT_MAX)
        else:
            delay = RECONNECT_MIN

        async def _retry(_now: datetime) -> None:
            self._reconnect_unsub = None
            if self._stopped or self.connected:
                return
            try:
                await self._ensure_session()
            except Exception as err:  # noqa: BLE001
                _LOGGER.debug("Reconnect to %s failed: %s", self.address, err)

        self._reconnect_unsub = async_call_later(self.hass, delay, _retry)

    @callback
    def _cancel_reconnect(self) -> None:
        if self._reconnect_unsub is not None:
            self._reconnect_unsub()
            self._reconnect_unsub = None

    # --- availability grace ---------------------------------------------------

    @callback
    def _mark_connected(self) -> None:
        if self._grace_unsub is not None:
            self._grace_unsub()
            self._grace_unsub = None
        self._unavailable = False

    @callback
    def _start_grace(self) -> None:
        # Brief link drops are normal for BLE; only report unavailable after a grace period.
        if self._grace_unsub is not None:
            return

        @callback
        def _expire(_now: datetime) -> None:
            self._grace_unsub = None
            if self.connected:
                return
            self._unavailable = True
            self.async_update_listeners()

        self._grace_unsub = async_call_later(self.hass, UNAVAILABLE_GRACE, _expire)

    # --- cycle boundary -------------------------------------------------------

    @callback
    def _schedule_boundary(self) -> None:
        """Re-read shortly after a cycle boundary: the device clears manual overrides around then."""
        if self._boundary_unsub is not None:
            self._boundary_unsub()
            self._boundary_unsub = None
        now = self.now_wall()
        window = self.state.window(now)
        if window is None or self._stopped:
            return
        delay = max(1, min(window.next_on, window.next_off) - now) + 1 + BOUNDARY_REFRESH_DELAY

        async def _refresh(_now: datetime) -> None:
            self._boundary_unsub = None
            self.async_update_listeners()
            if self.connected:
                try:
                    await self.async_refresh_device()
                except Exception as err:  # noqa: BLE001
                    _LOGGER.debug("Boundary refresh failed: %s", err)
            self._schedule_boundary()

        self._boundary_unsub = async_call_later(self.hass, delay, _refresh)

