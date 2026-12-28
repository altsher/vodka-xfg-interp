use std::sync::OnceLock;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;
use windows::Win32::System::Threading::{INFINITE, WaitForSingleObject};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    Report,
    Watchdog,
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("LARP_CARD_WAIT").as_deref().map(str::trim) {
            Ok("0" | "off") => Mode::Off,
            Ok("report") => Mode::Report,
            _ => Mode::Watchdog,
        },
    )
}

fn bound() -> Option<Duration> {
    static SECONDS: OnceLock<u64> = OnceLock::new();
    let seconds = *SECONDS.get_or_init(|| {
        std::env::var("LARP_CARD_WAIT_BOUND_S")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(30)
    });
    (seconds != 0).then(|| Duration::from_secs(seconds))
}

/// What the wait is for: the fence and the value the event was set at. Given
/// one, a slice that finds the fence at or past that value ends the wait there.
///
/// An automatic event gives one wakeup. Two threads waiting on one event (a
/// submission under the lock, the relay's fetch without it) lose one of the two:
/// the card reaches both values, the event is set once or twice, and whoever the
/// scheduler wakes takes it, leaving the other asleep with its work done. The
/// card's own value is the truth, so it is read every slice.
#[derive(Clone, Copy)]
pub(super) struct At<'a> {
    pub fence: &'a ID3D12Fence,
    pub value: u64,
}

/// Waits in one-second slices so removal and a stuck GPU are recognized
/// before the title's own watchdog times out.
pub(super) fn wait(event: HANDLE, what: &str, at: Option<At<'_>>, on_slow: impl FnOnce()) {
    let mode = mode();
    let start = Instant::now();
    let bound = bound();
    let mut on_slow = Some(on_slow);
    loop {
        let slice = match (mode, at.is_some()) {
            (Mode::Watchdog, _) => 1000,
            // A value to check: wake up to check it, whatever the mode says
            // about bounds (a bound of 0 is not a reason to miss a lost wakeup).
            (_, true) => 5000,
            (_, false) => INFINITE,
        };
        // SAFETY: the caller owns this event for the duration of the wait.
        let result = unsafe { WaitForSingleObject(event, slice) };
        if result == WAIT_OBJECT_0 {
            let elapsed = start.elapsed();
            if elapsed >= Duration::from_secs(1) {
                tracing::warn!(what, ms = elapsed.as_millis() as u64, "card wait ended");
            }
            return;
        }
        if result != WAIT_TIMEOUT {
            super::fail(format_args!(
                "card wait for {what} failed ({:#x})",
                result.0
            ));
        }
        // SAFETY: a plain query on the live device.
        if let Some(host) = super::host()
            && unsafe { host.device.GetDeviceRemovedReason() }.is_err()
        {
            super::fail(format_args!(
                "host GPU device removed while waiting for {what}"
            ));
        }
        if let Some(at) = at {
            // SAFETY: a plain query on a live fence of ours.
            let completed = unsafe { at.fence.GetCompletedValue() };
            if completed >= at.value {
                tracing::warn!(
                    what,
                    waited_for = at.value,
                    completed,
                    ms = start.elapsed().as_millis() as u64,
                    "card wait: the event was not set and the card had reached the value; \
                     the wait ends on the fence (a wakeup lost between waiters)"
                );
                return;
            }
        }
        let elapsed = start.elapsed();
        if bound.is_some_and(|bound| elapsed >= bound) {
            // SAFETY: a plain query on a live fence of ours, where there is one.
            let completed = at.map(|at| unsafe { at.fence.GetCompletedValue() });
            let context = format!(
                "card wait for {what} exceeded LARP_CARD_WAIT_BOUND_S after {} s, submissions started {}, finished {}{}",
                elapsed.as_secs(),
                super::started(),
                super::finished(),
                match (at, completed) {
                    (Some(at), Some(done)) => format!(", waiting for the fence to reach {} (it is at {done})", at.value),
                    _ => String::new(),
                },
            );
            crate::stall::say(&context);
            super::fail(format_args!("{context}"));
        }
        if elapsed >= Duration::from_secs(5)
            && let Some(on_slow) = on_slow.take()
        {
            on_slow();
        }
    }
}
