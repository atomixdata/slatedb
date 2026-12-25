//! The writes that have a sequence number but are not yet visible to readers,
//! when callers insert their own writes into the memtable
//! ([`Settings::caller_inserts`](crate::config::Settings::caller_inserts)).
//!
//! A write takes its sequence number and joins this queue under the write
//! queue lock, so the queue is in sequence order. Its caller then inserts its
//! entries into the memtable without waiting for any other write. Writes
//! become visible in sequence order: whoever finishes an insert publishes
//! every write at the head of the queue whose insert is done. So a reader that
//! sees a write sees every write before it too, and no write waits for a
//! single task to apply it.
//!
//! [Pebble's commit pipeline](https://github.com/cockroachdb/pebble/blob/master/docs/rocksdb.md#commit-pipeline)
//! works the same way.

use crate::batch::WriteBatch;
use crate::error::SlateDBError;
use parking_lot::Mutex;
use smallvec::SmallVec;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::sync::oneshot;
use uuid::Uuid;

/// What a write records for transaction conflict checks when it becomes
/// visible.
pub(crate) enum Committed {
    /// A write outside a transaction, with the batch for its keys.
    Batch(WriteBatch),
    /// The commit of a transaction.
    Transaction(Uuid),
}

/// A write that left the queue because it is now visible.
pub(crate) struct PublishedWrite {
    pub(crate) seq: u64,
    pub(crate) committed: Committed,
    waiter: Option<oneshot::Sender<Result<(), SlateDBError>>>,
}

struct QueuedCommit {
    seq: u64,
    /// Set once the write's entries are in the memtable.
    inserted: Option<Committed>,
    /// Receives the result once the write is visible.
    waiter: Option<oneshot::Sender<Result<(), SlateDBError>>>,
}

#[derive(Default)]
struct Inner {
    /// In sequence order.
    writes: VecDeque<QueuedCommit>,
    /// Set when an insert did not finish. No queued write becomes visible
    /// after that.
    failed: Option<SlateDBError>,
}

pub(crate) struct CommitQueue {
    inner: Mutex<Inner>,
    /// The number of queued writes, for [`Self::is_empty`] without the lock.
    len: AtomicUsize,
}

impl CommitQueue {
    pub(crate) fn new() -> Self {
        Self {
            inner: Mutex::new(Inner::default()),
            len: AtomicUsize::new(0),
        }
    }

    /// Adds the write with `seq`. The caller holds the write queue lock, so
    /// `seq` is above the sequence number of every queued write.
    pub(crate) fn push(&self, seq: u64) -> Result<(), SlateDBError> {
        let mut inner = self.inner.lock();
        if let Some(error) = &inner.failed {
            return Err(error.clone());
        }
        debug_assert!(inner.writes.back().is_none_or(|write| write.seq < seq));
        inner.writes.push_back(QueuedCommit {
            seq,
            inserted: None,
            waiter: None,
        });
        self.len.fetch_add(1, Ordering::Release);
        Ok(())
    }

    /// Records that the entries of the write with `seq` are in the memtable.
    /// Then removes every write at the head of the queue whose entries are,
    /// and passes them to `publish`, which makes them visible. `publish` runs
    /// under the queue's lock, so writes are published in sequence order.
    pub(crate) fn finish(
        &self,
        seq: u64,
        committed: Committed,
        publish: impl FnOnce(&[PublishedWrite]),
    ) {
        let mut published: SmallVec<[PublishedWrite; 4]> = SmallVec::new();
        {
            let mut inner = self.inner.lock();
            if inner.failed.is_some() {
                return;
            }
            let index = inner
                .writes
                .binary_search_by_key(&seq, |write| write.seq)
                .expect("a write stays queued until it is published");
            inner.writes[index].inserted = Some(committed);
            while let Some(write) = inner.writes.front_mut() {
                let Some(committed) = write.inserted.take() else {
                    break;
                };
                published.push(PublishedWrite {
                    seq: write.seq,
                    committed,
                    waiter: write.waiter.take(),
                });
                inner.writes.pop_front();
            }
            if published.is_empty() {
                return;
            }
            publish(&published);
            self.len.fetch_sub(published.len(), Ordering::Release);
        }
        // Wake the waiters and drop the batches outside the lock.
        for write in published {
            if let Some(waiter) = write.waiter {
                let _ = waiter.send(Ok(()));
            }
        }
    }

    /// Whether every write that has a sequence number is visible.
    pub(crate) fn is_empty(&self) -> bool {
        self.len.load(Ordering::Acquire) == 0
    }

    /// The lowest sequence number of a queued write, if any write is queued.
    #[cfg(test)]
    pub(crate) fn oldest_queued_seq(&self) -> Option<u64> {
        self.inner.lock().writes.front().map(|write| write.seq)
    }

    /// Waits until the write with `seq` is visible.
    pub(crate) async fn published(&self, seq: u64) -> Result<(), SlateDBError> {
        let receiver = {
            let mut inner = self.inner.lock();
            if let Some(error) = &inner.failed {
                return Err(error.clone());
            }
            // A write leaves the queue when it is published.
            let Ok(index) = inner.writes.binary_search_by_key(&seq, |write| write.seq) else {
                return Ok(());
            };
            let (sender, receiver) = oneshot::channel();
            inner.writes[index].waiter = Some(sender);
            receiver
        };
        receiver.await?
    }

    /// Fails every queued write and every later one with `error`. Used when
    /// an insert does not finish, since no later write could become visible.
    pub(crate) fn fail(&self, error: SlateDBError) {
        let writes = {
            let mut inner = self.inner.lock();
            inner.failed = Some(error.clone());
            self.len.store(0, Ordering::Release);
            std::mem::take(&mut inner.writes)
        };
        for write in writes {
            if let Some(waiter) = write.waiter {
                let _ = waiter.send(Err(error.clone()));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::FutureExt;

    fn batch() -> Committed {
        Committed::Batch(WriteBatch::new())
    }

    fn seqs(writes: &[PublishedWrite]) -> Vec<u64> {
        writes.iter().map(|write| write.seq).collect()
    }

    #[test]
    fn test_finish_publishes_in_sequence_order() {
        let queue = CommitQueue::new();
        for seq in [1, 2, 5] {
            queue.push(seq).unwrap();
        }
        let mut published = Vec::new();
        // A later write finishes first: nothing is visible yet.
        queue.finish(2, batch(), |writes| published.extend(seqs(writes)));
        assert!(published.is_empty());
        assert!(!queue.is_empty());
        // The first write takes the second with it.
        queue.finish(1, batch(), |writes| published.extend(seqs(writes)));
        assert_eq!(published, vec![1, 2]);
        queue.finish(5, batch(), |writes| published.extend(seqs(writes)));
        assert_eq!(published, vec![1, 2, 5]);
        assert!(queue.is_empty());
    }

    #[tokio::test]
    async fn test_published_waits_for_earlier_writes() {
        let queue = CommitQueue::new();
        queue.push(1).unwrap();
        queue.push(2).unwrap();
        queue.finish(2, batch(), |_| {});
        let mut waiting = Box::pin(queue.published(2));
        assert!(waiting.as_mut().now_or_never().is_none());
        queue.finish(1, batch(), |_| {});
        waiting.await.unwrap();
        // A write that left the queue is visible.
        queue.published(1).await.unwrap();
    }

    #[tokio::test]
    async fn test_fail_wakes_waiters_and_rejects_new_writes() {
        let queue = CommitQueue::new();
        queue.push(1).unwrap();
        let mut waiting = Box::pin(queue.published(1));
        assert!(waiting.as_mut().now_or_never().is_none());
        queue.fail(SlateDBError::Closed);
        assert!(matches!(waiting.await, Err(SlateDBError::Closed)));
        assert!(queue.is_empty());
        assert!(matches!(queue.push(2), Err(SlateDBError::Closed)));
        assert!(matches!(
            queue.published(1).await,
            Err(SlateDBError::Closed)
        ));
        // A straggler's insert is ignored.
        queue.finish(1, batch(), |_| panic!("nothing is published"));
    }
}
