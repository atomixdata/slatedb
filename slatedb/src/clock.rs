//! This module contains utility methods and structs for handling time.
//!
//! SlateDB has two concepts of time:
//!
//! 1. The [SystemClock], which is used to measure wall-clock time for things
//!    like garbage collection schedule ticks, compaction schedule ticks, and so
//!    on.
//! 2. The [LogicalClock], which is a monotonically increasing number used to order
//!    writes in the database. This could represent a logical sequence number
//!    (LSN) from a database, a Kafka offset, a `created_at` timestamp
//!    associated with the write, and so on.
//!
//! The [SystemClock] struct is provided in `slatedb-common`. The `slatedb` package
//! builds on top of that and provides the [LogicalClock] abstraction.
//! [DefaultLogicalClock] implements a logical clock that wraps the
//! [DefaultSystemClock] and returns the number of milliseconds since the Unix epoch.

#![allow(clippy::disallowed_methods)]

use crate::error::SlateDBError;
use log::debug;
use slatedb_common::clock::SystemClock;
use std::{
    cmp,
    sync::{
        atomic::{AtomicI64, Ordering},
        Arc,
    },
    time::Duration,
};

/// SlateDB uses MonotonicClock internally so that it can enforce that clock ticks
/// from the underlying implementation are monotonically increasing.
#[allow(dead_code)] // unused during DST
pub(crate) struct MonotonicClock {
    pub(crate) last_tick: AtomicI64,
    delegate: Arc<dyn SystemClock>,
}

impl MonotonicClock {
    pub(crate) fn new(delegate: Arc<dyn SystemClock>, init_tick: i64) -> Self {
        Self {
            delegate,
            last_tick: AtomicI64::new(init_tick),
        }
    }

    pub(crate) fn set_last_tick(&self, tick: i64) -> Result<i64, SlateDBError> {
        self.enforce_monotonic(tick)
    }

    #[cfg_attr(dst, allow(dead_code))]
    pub(crate) async fn now(&self) -> Result<i64, SlateDBError> {
        match self.read_tick() {
            Err(SlateDBError::InvalidClockTick {
                last_tick,
                next_tick,
            }) => {
                let sync_millis = cmp::min(10_000, 2 * (last_tick - next_tick).unsigned_abs());
                debug!(
                    "Clock tick {} is lagging behind the last known tick {}. \
                    Sleeping {}ms to potentially resolve skew before returning InvalidClockTick.",
                    next_tick, last_tick, sync_millis
                );
                tokio::time::sleep(Duration::from_millis(sync_millis)).await;
                self.read_tick()
            }
            result => result,
        }
    }

    /// Reads the clock and records the tick. Callers may run concurrently, so
    /// the tick is checked against the last tick recorded before the clock was
    /// read: a caller that read the clock earlier than another caller and
    /// records its tick later has not seen the clock go backwards.
    #[cfg_attr(dst, allow(dead_code))]
    fn read_tick(&self) -> Result<i64, SlateDBError> {
        let last_tick = self.last_tick.load(Ordering::SeqCst);
        let tick = self.delegate.now().timestamp_millis();
        if tick < last_tick {
            return Err(SlateDBError::InvalidClockTick {
                last_tick,
                next_tick: tick,
            });
        }
        self.last_tick.fetch_max(tick, Ordering::SeqCst);
        Ok(tick)
    }

    fn enforce_monotonic(&self, tick: i64) -> Result<i64, SlateDBError> {
        let updated_last_tick = self.last_tick.fetch_max(tick, Ordering::SeqCst);
        if tick < updated_last_tick {
            return Err(SlateDBError::InvalidClockTick {
                last_tick: updated_last_tick,
                next_tick: tick,
            });
        }

        Ok(tick)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{DateTime, Utc};
    use slatedb_common::clock::SystemClockTicker;
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::{OnceLock, Weak};

    /// A clock that stands still, and where another caller records a later
    /// tick in `racer` during every read.
    #[derive(Debug)]
    struct RacedClock {
        tick: i64,
        racer: OnceLock<Weak<MonotonicClock>>,
    }

    impl SystemClock for RacedClock {
        fn now(&self) -> DateTime<Utc> {
            if let Some(racer) = self.racer.get().and_then(Weak::upgrade) {
                racer.last_tick.fetch_max(self.tick + 1, Ordering::SeqCst);
            }
            DateTime::from_timestamp_millis(self.tick).expect("valid timestamp")
        }

        fn advance<'a>(
            &'a self,
            _duration: Duration,
        ) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
            Box::pin(async {})
        }

        fn sleep<'a>(
            &'a self,
            duration: Duration,
        ) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
            Box::pin(tokio::time::sleep(duration))
        }

        fn ticker<'a>(&'a self, duration: Duration) -> SystemClockTicker<'a> {
            SystemClockTicker::new(self, duration)
        }
    }

    #[tokio::test(start_paused = true)]
    async fn test_now_concurrent_caller_recorded_later_tick() {
        let delegate = Arc::new(RacedClock {
            tick: 100,
            racer: OnceLock::new(),
        });
        let clock = Arc::new(MonotonicClock::new(delegate.clone(), 0));
        delegate
            .racer
            .set(Arc::downgrade(&clock))
            .expect("racer is set once");

        assert_eq!(clock.now().await.unwrap(), 100);
        assert_eq!(clock.last_tick.load(Ordering::SeqCst), 101);
    }

    #[tokio::test(start_paused = true)]
    async fn test_now_clock_went_backwards() {
        let delegate = Arc::new(RacedClock {
            tick: 5,
            racer: OnceLock::new(),
        });
        let clock = MonotonicClock::new(delegate, 10);

        let err = clock.now().await.unwrap_err();
        assert!(matches!(
            err,
            SlateDBError::InvalidClockTick {
                last_tick: 10,
                next_tick: 5,
            }
        ));
    }
}
