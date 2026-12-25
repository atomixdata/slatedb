//! # Batch Write
//!
//! This module adds batch write functionality to DbInner. Prior to this feature,
//! writes were performed directly in DbInner's `put_with_options` and
//! `delete_with_options` methods. For each operation, a lock was acquired on the
//! db_state to mutate the WAL or memtable. This worked fine for single writes,
//! but for batch writes, which take longer, it could create contention on the lock
//! because. This is dangerous in an async runtime because it can block the
//! threads, leading to starvation.
//!
//! This module spawns a separate task to handle batch writes. The task receives
//! a `WriteBatchMsg``, which contains a `WriteBatchRequest``. The `WriteBatchRequest`
//! contains a `WriteBatch` containing Put/Delete operations and a `oneshot::Sender`.
//! The `Sender` is used to send the table that the batch was written to back to the
//! caller so the caller can `.await` the result. The result is that callers safely
//! `.await` on their writes rather than holding a lock on the db_state.
//!
//! Centralizing the writes in a single event loop also provides a single location to
//! assign sequence numbers when we implement MVCC.
//!
//! [Pebble](https://github.com/cockroachdb/pebble) has a similar design and
//! [a good write-up](https://github.com/cockroachdb/pebble/blob/master/docs/rocksdb.md#commit-pipeline)
//! describing its benefits.
//!
//! _Note: The `write_batch` loop still holds a lock on the db_state. There can still
//! be contention between `get`s, which holds a lock, and the write loop._

use async_trait::async_trait;
use fail_parallel::fail_point;
use futures::stream::BoxStream;
use futures::{FutureExt, StreamExt};
use std::sync::Arc;
use tracing::instrument;

use crate::config::WriteOptions;
use crate::db_state::DbState;
use crate::db_transaction::DbTransaction;
use crate::dispatcher::MessageHandler;
use crate::mem_table::KVTable;
use crate::memtable_flusher::CheckpointCursor;
use crate::memtable_insert::{InsertGroup, InsertTicket, MemtableInsertPool};
use crate::oracle::Oracle;
use crate::types::RowEntry;
use crate::utils::WatchableOnceCellReader;
use crate::wal::{FlushResultFuture, WalWriter};
use crate::{batch::WriteBatch, db::DbInner, db::WriteHandle, error::SlateDBError};
use bytes::Bytes;
use parking_lot::RwLockWriteGuard;
use std::collections::BTreeSet;
use std::hash::{DefaultHasher, Hash, Hasher};
use tokio::sync::oneshot;

pub(crate) const WRITE_BATCH_TASK_NAME: &str = "writer";

pub(crate) type WriteBatchResult = Result<WriteHandle, SlateDBError>;

/// Result returned when the batch writer processes [`BatchWriterMessage::RequestFlush`].
pub(crate) struct RequestFlushResult {
    /// Completes when the WAL flush covering prior writes finishes.
    pub(crate) wal_flush: FlushResultFuture,
    /// Highest sequence covered by the frozen memtable barrier when `freeze_memtable` is true.
    pub(crate) through_seq: Option<u64>,
}

/// The most queued writes the writer takes as one group.
const MAX_GROUP_WRITES: usize = 4096;

/// A batch with a sequence number and a place in the WAL, not yet in the
/// memtable or visible to readers.
struct PreparedWrite {
    seq: u64,
    create_ts: i64,
    entries: Vec<RowEntry>,
    touched_segments: BTreeSet<Bytes>,
    entries_size: u64,
}

/// A non-transactional batch that its caller converted to row entries before
/// queueing it, so that the writer, which every write waits for, does not
/// spend its time on that. See [`DbInner::prepare_entries`].
pub(crate) struct PreparedEntries {
    pub(crate) create_ts: i64,
    /// The batch's entries. The caller sets their sequence number when it
    /// queues the write.
    pub(crate) entries: Vec<RowEntry>,
    pub(crate) touched_segments: BTreeSet<Bytes>,
    pub(crate) entries_size: u64,
    /// A hash of each entry's key, for [`has_repeated_keys`]. Empty unless
    /// the memtable prunes overwrites.
    pub(crate) key_hashes: Vec<u64>,
}

/// A prepared non-transactional write in a group, waiting for the group's
/// memtable insert.
struct StagedWrite {
    write: PreparedWrite,
    /// The batch, kept for its keys: a transaction that is active when the
    /// write is published checks them for conflicts.
    batch: WriteBatch,
    /// See [`PreparedEntries::key_hashes`].
    key_hashes: Vec<u64>,
    done: oneshot::Sender<WriteBatchResult>,
    /// See [`WriteBatchRequest::ticket`].
    ticket: Option<oneshot::Sender<InsertTicket>>,
}

/// A message processed by the batch writer event loop.
#[allow(clippy::large_enum_variant)]
pub(crate) enum BatchWriterMessage {
    /// Apply a write batch to the WAL and memtable. This may trigger freezing the memtable.
    WriteBatch(WriteBatchRequest),
    /// Request a deferred WAL flush and optionally freeze the active memtable.
    RequestFlush {
        /// If true, freeze the active memtable.
        freeze_memtable: bool,
        /// Sends the flush handle after the writer processes this message.
        done: oneshot::Sender<Result<RequestFlushResult, SlateDBError>>,
    },
    /// Cut the WAL immediately, optionally freeze the active memtable, and return the cursor.
    ForceFlush {
        /// If true, freeze the active memtable.
        freeze_memtable: bool,
        /// Sends the cursor after the writer processes this message.
        done: oneshot::Sender<Result<CheckpointCursor, SlateDBError>>,
    },
}

pub(crate) struct WriteBatchRequest {
    pub(crate) batch: WriteBatch,
    pub(crate) options: WriteOptions,
    /// The batch's sequence number, assigned when it was queued. Writes are
    /// queued in sequence order.
    pub(crate) seq: u64,
    pub(crate) done: oneshot::Sender<WriteBatchResult>,
    /// Holds the committing transaction once it is enqueued, ownership
    /// transfers from the caller to the writer. `None` for
    /// non-transactional writes. Fix for #1732.
    pub(crate) txn: Option<DbTransaction>,
    /// With caller inserts, receives the write's entries to insert into the
    /// memtable before `done`. Dropped unsent if the writer inserts them.
    pub(crate) ticket: Option<oneshot::Sender<InsertTicket>>,
    /// The batch's entries if the caller prepared them, with caller inserts.
    /// Otherwise the writer converts the batch.
    pub(crate) prepared: Option<PreparedEntries>,
}

impl std::fmt::Debug for BatchWriterMessage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BatchWriterMessage::WriteBatch(WriteBatchRequest { batch, options, .. }) => f
                .debug_struct("WriteBatch")
                .field("batch", batch)
                .field("options", options)
                .finish(),
            BatchWriterMessage::RequestFlush {
                freeze_memtable, ..
            } => f
                .debug_struct("RequestFlush")
                .field("freeze_memtable", freeze_memtable)
                .finish(),
            BatchWriterMessage::ForceFlush {
                freeze_memtable, ..
            } => f
                .debug_struct("ForceFlush")
                .field("freeze_memtable", freeze_memtable)
                .finish(),
        }
    }
}

pub(crate) struct WriteBatchEventHandler {
    db_inner: Arc<DbInner>,
    wal_writer: Option<Box<dyn WalWriter>>,
    /// Threads that insert a group of writes into the memtable. See
    /// [`DbBuilder::with_memtable_insert_tasks`](crate::DbBuilder::with_memtable_insert_tasks).
    memtable_insert_tasks: usize,
    /// The helper threads for group inserts, started on the first group.
    insert_pool: Option<MemtableInsertPool>,
    /// Whether a group's callers insert its entries. See
    /// [`Settings::caller_inserts`](crate::config::Settings::caller_inserts).
    caller_inserts: bool,
}

impl WriteBatchEventHandler {
    pub(crate) fn new(
        db_inner: Arc<DbInner>,
        wal_writer: Option<Box<dyn WalWriter>>,
        memtable_insert_tasks: usize,
    ) -> Self {
        let memtable_insert_tasks = memtable_insert_tasks.max(1);
        let caller_inserts = db_inner.caller_inserts;
        Self {
            db_inner,
            wal_writer,
            memtable_insert_tasks,
            insert_pool: None,
            caller_inserts,
        }
    }

    /// Prepares a queued non-transactional write and adds it to `group`.
    /// Errors that only fail this write go to its caller. The rest also fail
    /// the writer.
    async fn stage(
        &mut self,
        request: WriteBatchRequest,
        group: &mut Vec<StagedWrite>,
    ) -> Result<(), SlateDBError> {
        let WriteBatchRequest {
            batch,
            options,
            seq,
            done,
            txn: _,
            ticket,
            prepared,
        } = request;
        let wal_writer = self.wal_writer.as_deref_mut();
        let result = match prepared {
            Some(prepared) => {
                self.db_inner
                    .stage_prepared_entries(prepared, seq, wal_writer)
                    .await
            }
            None => {
                // A write that reaches the writer unprepared is hashed here.
                let hash_keys =
                    self.caller_inserts && self.db_inner.settings.memtable_prune_overwrites;
                self.db_inner
                    .stage_write_batch(&batch, &options, seq, wal_writer)
                    .await
                    .map(|staged| {
                        staged.map(|write| {
                            let key_hashes = if hash_keys {
                                key_hashes(&write.entries)
                            } else {
                                Vec::new()
                            };
                            (write, key_hashes)
                        })
                    })
            }
        };
        match result {
            Ok(Ok((write, key_hashes))) => {
                group.push(StagedWrite {
                    write,
                    batch,
                    key_hashes,
                    done,
                    ticket,
                });
                Ok(())
            }
            Ok(Err(error)) => {
                let _ = done.send(Err(error));
                Ok(())
            }
            Err(error) => {
                let _ = done.send(Err(error.clone()));
                Err(error)
            }
        }
    }

    /// Inserts the group into the memtable, makes it visible and replies to
    /// its callers. On error the group is left for the caller to fail.
    async fn apply_group(&mut self, group: &mut Vec<StagedWrite>) -> Result<(), SlateDBError> {
        if group.is_empty() {
            return Ok(());
        }
        let prune = self.db_inner.settings.memtable_prune_overwrites;
        if self.caller_inserts && !(prune && has_repeated_keys(group)) {
            self.db_inner
                .insert_staged_writes_by_callers(group, prune)?;
        } else {
            let helpers = self.memtable_insert_tasks - 1;
            let pool = self
                .insert_pool
                .get_or_insert_with(|| MemtableInsertPool::new(helpers));
            self.db_inner.insert_staged_writes(group, pool)?;
        }
        self.db_inner
            .publish_staged_writes(group, self.wal_writer.as_deref())?;
        for staged in group.drain(..) {
            let handle = WriteHandle::new_with_waiter(
                staged.write.seq,
                staged.write.create_ts,
                self.db_inner.status_manager.durability_waiter(),
            );
            let _ = staged.done.send(Ok(handle));
        }
        Ok(())
    }
}

/// Whether two writes of `group` share a key. Pruning inserts must then land
/// in order, which callers inserting in parallel do not keep.
///
/// Compares the hashes that the callers took of their keys, so two keys with
/// the same hash also count as shared. That only sends the group to the
/// helper threads.
fn has_repeated_keys(group: &[StagedWrite]) -> bool {
    if group.len() < 2 {
        return false;
    }
    let mut hashes = Vec::with_capacity(group.iter().map(|staged| staged.key_hashes.len()).sum());
    for staged in group {
        hashes.extend_from_slice(&staged.key_hashes);
    }
    hashes.sort_unstable();
    hashes.windows(2).any(|pair| pair[0] == pair[1])
}

/// The hash of each entry's key for [`has_repeated_keys`].
fn key_hashes(entries: &[RowEntry]) -> Vec<u64> {
    entries
        .iter()
        .map(|entry| {
            let mut hasher = DefaultHasher::new();
            entry.key.hash(&mut hasher);
            hasher.finish()
        })
        .collect()
}

/// Sends `error` to the caller of every write in `group`.
fn fail_group(group: Vec<StagedWrite>, error: &SlateDBError) {
    for staged in group {
        let _ = staged.done.send(Err(error.clone()));
    }
}

/// Sends `error` to the caller waiting on `message`.
fn fail_message(message: BatchWriterMessage, error: &SlateDBError) {
    match message {
        BatchWriterMessage::WriteBatch(request) => {
            let _ = request.done.send(Err(error.clone()));
        }
        BatchWriterMessage::RequestFlush { done, .. } => {
            let _ = done.send(Err(error.clone()));
        }
        BatchWriterMessage::ForceFlush { done, .. } => {
            let _ = done.send(Err(error.clone()));
        }
    }
}

#[async_trait]
impl MessageHandler<BatchWriterMessage> for WriteBatchEventHandler {
    async fn handle(&mut self, message: BatchWriterMessage) -> Result<(), SlateDBError> {
        match message {
            BatchWriterMessage::WriteBatch(WriteBatchRequest {
                batch,
                options,
                seq,
                done,
                txn,
                ticket: _,
                prepared: _,
            }) => {
                let wal_writer = self.wal_writer.as_deref_mut();
                let result = self
                    .db_inner
                    .write_batch(batch, &options, seq, txn.as_ref(), wal_writer)
                    .await;
                match result {
                    Ok(write_result) => {
                        let _ = done.send(write_result);
                        Ok(())
                    }
                    Err(error) => {
                        let _ = done.send(Err(error.clone()));
                        Err(error)
                    }
                }
            }
            BatchWriterMessage::RequestFlush {
                freeze_memtable,
                done,
            } => {
                let result = self
                    .db_inner
                    .request_flush(freeze_memtable, self.wal_writer.as_mut())
                    .await;
                match result {
                    Ok(flush_result) => {
                        let _ = done.send(Ok(flush_result));
                        Ok(())
                    }
                    Err(error) => {
                        let _ = done.send(Err(error.clone()));
                        Err(error)
                    }
                }
            }
            BatchWriterMessage::ForceFlush {
                freeze_memtable,
                done,
            } => {
                let result = self
                    .db_inner
                    .force_flush(freeze_memtable, self.wal_writer.as_mut())
                    .await;
                match result {
                    Ok(cursor) => {
                        let _ = done.send(Ok(cursor));
                        Ok(())
                    }
                    Err(error) => {
                        let _ = done.send(Err(error.clone()));
                        Err(error)
                    }
                }
            }
        }
    }

    fn max_batch(&self) -> usize {
        if self.memtable_insert_tasks > 1 || self.caller_inserts {
            MAX_GROUP_WRITES
        } else {
            1
        }
    }

    /// Prepares the queued non-transactional writes one at a time, then
    /// inserts them into the memtable together. A transaction commit or a
    /// flush first applies the writes queued before it.
    async fn handle_batch(
        &mut self,
        messages: Vec<BatchWriterMessage>,
    ) -> Result<(), SlateDBError> {
        let mut group = Vec::new();
        let mut messages = messages.into_iter();
        while let Some(message) = messages.next() {
            let result = match message {
                BatchWriterMessage::WriteBatch(request) if request.txn.is_none() => {
                    self.stage(request, &mut group).await
                }
                // A transaction commit checks conflicts against every earlier
                // write, so the group goes first and the commit takes the
                // one-at-a-time path. So does a flush.
                message => match self.apply_group(&mut group).await {
                    Ok(()) => self.handle(message).await,
                    Err(error) => {
                        fail_message(message, &error);
                        Err(error)
                    }
                },
            };
            if let Err(error) = result {
                fail_group(group, &error);
                messages.for_each(|message| fail_message(message, &error));
                return Err(error);
            }
        }
        let result = self.apply_group(&mut group).await;
        if let Err(error) = &result {
            fail_group(group, error);
        }
        result
    }

    async fn cleanup(
        &mut self,
        mut messages: BoxStream<'async_trait, BatchWriterMessage>,
        result: Result<(), SlateDBError>,
    ) -> Result<(), SlateDBError> {
        let error = result.clone().err().unwrap_or(SlateDBError::Closed);
        while let Some(msg) = messages.next().await {
            match msg {
                BatchWriterMessage::WriteBatch(req) => {
                    let _ = req.done.send(Err(error.clone()));
                }
                BatchWriterMessage::RequestFlush {
                    freeze_memtable: _,
                    done,
                } => {
                    let _ = done.send(Err(error.clone()));
                }
                BatchWriterMessage::ForceFlush {
                    freeze_memtable: _,
                    done,
                } => {
                    let _ = done.send(Err(error.clone()));
                }
            }
        }
        if let Some(wal_writer) = self.wal_writer.as_mut() {
            wal_writer.close().await?;
        }
        Ok(())
    }
}

impl DbInner {
    #[allow(clippy::panic)]
    #[instrument(level = "trace", skip_all, fields(batch_size = batch.op_count()))]
    async fn write_batch<'a>(
        &'a self,
        batch: WriteBatch,
        options: &WriteOptions,
        seq: u64,
        txn: Option<&DbTransaction>,
        mut wal_writer: Option<&mut (dyn WalWriter + 'static)>,
    ) -> Result<WriteBatchResult, SlateDBError> {
        let PreparedWrite {
            seq: commit_seq,
            create_ts: now,
            entries,
            touched_segments,
            entries_size,
        } = match self
            .prepare_write_batch(&batch, options, seq, txn, wal_writer.as_deref_mut())
            .await?
        {
            Ok(prepared) => prepared,
            Err(error) => return Ok(Err(error)),
        };
        // TODO: handle sync here, if sync is enabled, we can call `flush` here. let's put this
        // in another Pull Request.
        self.write_entries_to_memtable(entries, touched_segments);
        // increment memtable_write_bytes by the size of the keys and values inserted into the memtable
        // after merge operators and overwrites are collapsed
        self.db_stats.memtable_write_bytes.increment(entries_size);

        // insert a fail point to make it easier to test the case where the last_committed_seq is not updated.
        // this is useful for testing the case where the reader is not able to see the writes.
        fail_point!(
            Arc::clone(&self.fp_registry),
            "write-batch-pre-commit",
            |_| { Err(SlateDBError::from(std::io::Error::other("oops"))) }
        );

        // track the recent committed txn for conflict check. if a txn is not supplied,
        // we still consider this as an transaction commit.
        if let Some(txn) = txn {
            self.txn_manager
                .track_recent_committed_txn(&txn.id(), commit_seq);
        } else {
            self.txn_manager
                .track_recent_committed_write_batch(|| batch.keys(), commit_seq);
        }

        // insert a fail point to make it easier to test the case where the transaction is committed but
        // but remaining work hasn't been done. this is useful for testing that transaction commits and
        // commited seqnums get updated in lock-step. See #1301 for details.
        fail_point!(
            Arc::clone(&self.fp_registry),
            "write-batch-post-commit",
            |_| { Err(SlateDBError::from(std::io::Error::other("oops"))) }
        );

        // record the memtable sequence in the memtable's sequence tracker.
        self.record_memtable_sequence(commit_seq);

        // maybe freeze the memtable.
        self.maybe_freeze_current_memtable(wal_writer.as_deref())?;

        let write_handle =
            WriteHandle::new_with_waiter(commit_seq, now, self.status_manager.durability_waiter());

        Ok(Ok(write_handle))
    }

    /// Prepares a non-transactional write for a group. It stays out of the
    /// memtable and invisible to readers until [`Self::insert_staged_writes`]
    /// and [`Self::publish_staged_writes`].
    async fn stage_write_batch(
        &self,
        batch: &WriteBatch,
        options: &WriteOptions,
        seq: u64,
        wal_writer: Option<&mut (dyn WalWriter + 'static)>,
    ) -> Result<Result<PreparedWrite, SlateDBError>, SlateDBError> {
        let prepared = match self
            .prepare_write_batch(batch, options, seq, None, wal_writer)
            .await?
        {
            Ok(prepared) => prepared,
            Err(error) => return Ok(Err(error)),
        };
        // increment memtable_write_bytes by the size of the keys and values inserted into the memtable
        // after merge operators and overwrites are collapsed
        self.db_stats
            .memtable_write_bytes
            .increment(prepared.entries_size);
        Ok(Ok(prepared))
    }

    /// Converts a non-transactional batch to row entries on its caller's
    /// task, before the write is queued. The entries have no sequence number
    /// yet: the caller sets it when it queues the write.
    pub(crate) async fn prepare_entries(
        &self,
        batch: &WriteBatch,
        options: &WriteOptions,
    ) -> Result<PreparedEntries, SlateDBError> {
        let _options = options;
        #[cfg(not(dst))]
        let create_ts = self.mono_clock.now().await?;
        #[cfg(dst)]
        // Force the current timestamp for DST operations. See #719 for details.
        let create_ts = options.now;
        let (entries, touched_segments, entries_size) = batch
            .extract_entries(
                0,
                create_ts,
                self.settings.default_ttl_millis,
                self.flush_merge_operator.clone(),
                self.segment_extractor.as_deref(),
            )
            .await?;
        let key_hashes = if self.settings.memtable_prune_overwrites {
            key_hashes(&entries)
        } else {
            Vec::new()
        };
        Ok(PreparedEntries {
            create_ts,
            entries,
            touched_segments,
            entries_size,
            key_hashes,
        })
    }

    /// Stages a write whose caller prepared its entries: checks its segments,
    /// appends it to the WAL and returns it with its key hashes. Like
    /// [`Self::stage_write_batch`] otherwise.
    async fn stage_prepared_entries(
        &self,
        prepared: PreparedEntries,
        seq: u64,
        wal_writer: Option<&mut (dyn WalWriter + 'static)>,
    ) -> Result<Result<(PreparedWrite, Vec<u64>), SlateDBError>, SlateDBError> {
        let PreparedEntries {
            create_ts,
            entries,
            touched_segments,
            entries_size,
            key_hashes,
        } = prepared;
        if let Err(error) = self.validate_segment_antichain(&touched_segments) {
            return Ok(Err(error));
        }
        self.append_to_wal(&entries, wal_writer).await?;
        // increment memtable_write_bytes by the size of the keys and values inserted into the memtable
        // after merge operators and overwrites are collapsed
        self.db_stats.memtable_write_bytes.increment(entries_size);
        let write = PreparedWrite {
            seq,
            create_ts,
            entries,
            touched_segments,
            entries_size,
        };
        Ok(Ok((write, key_hashes)))
    }

    /// Inserts a group of staged writes into the active memtable, with the
    /// pool's helper threads. Readers do not see them until
    /// [`Self::publish_staged_writes`].
    ///
    /// Only the writer task freezes the memtable, so the table captured here
    /// stays active until the inserts finish.
    fn insert_staged_writes(
        &self,
        group: &mut [StagedWrite],
        pool: &MemtableInsertPool,
    ) -> Result<(), SlateDBError> {
        let table = self.group_memtable(group);
        let mut entries =
            Vec::with_capacity(group.iter().map(|staged| staged.write.entries.len()).sum());
        for staged in group.iter_mut() {
            entries.append(&mut staged.write.entries);
        }
        // Pruning finds the next older version as each entry lands, so the
        // pool keeps each key's entries in order.
        let inserted = if self.settings.memtable_prune_overwrites {
            pool.insert_pruning(&table, entries)
        } else {
            pool.insert(&table, entries)
        };
        if !inserted {
            return Err(SlateDBError::BackgroundTaskPanic(
                "memtable insert thread panicked".to_string(),
            ));
        }
        Ok(())
    }

    /// Inserts a group of staged writes into the active memtable: each
    /// write's caller inserts its own entries once handed an [`InsertTicket`],
    /// and this thread inserts those no caller has taken. Readers do not see
    /// them until [`Self::publish_staged_writes`]. With `prune`, no key may be
    /// in two writes of the group.
    fn insert_staged_writes_by_callers(
        &self,
        group: &mut [StagedWrite],
        prune: bool,
    ) -> Result<(), SlateDBError> {
        let table = self.group_memtable(group);
        let inserts = InsertGroup::new(
            table,
            group
                .iter_mut()
                .map(|staged| std::mem::take(&mut staged.write.entries)),
            prune,
        );
        for (slot, staged) in group.iter_mut().enumerate() {
            if let Some(ticket) = staged.ticket.take() {
                let _ = ticket.send(InsertTicket::new(Arc::clone(&inserts), slot));
            }
        }
        if !inserts.finish() {
            return Err(SlateDBError::BackgroundTaskPanic(
                "memtable insert panicked".to_string(),
            ));
        }
        Ok(())
    }

    /// Records the group's touched segments on the active memtable and
    /// returns its table. Only the writer task freezes the memtable, so the
    /// table stays active until the group's inserts finish.
    fn group_memtable(&self, group: &mut [StagedWrite]) -> Arc<KVTable> {
        let guard = self.state.read();
        let memtable = guard.memtable();
        for staged in group.iter_mut() {
            let touched_segments = std::mem::take(&mut staged.write.touched_segments);
            self.status_manager.add_memtable_segments(&touched_segments);
            memtable.record_touched_segments(touched_segments);
        }
        Arc::clone(memtable.table())
    }

    /// Records each write of an inserted group for conflict checks and makes
    /// it visible to readers, in sequence order, then checks whether to freeze
    /// the memtable. Recording and visibility move together, as on the
    /// one-at-a-time path, so a transaction that misses a write in its
    /// snapshot still sees it as a conflict.
    #[allow(clippy::panic)]
    fn publish_staged_writes(
        &self,
        group: &[StagedWrite],
        wal_writer: Option<&dyn WalWriter>,
    ) -> Result<(), SlateDBError> {
        for staged in group {
            fail_point!(
                Arc::clone(&self.fp_registry),
                "write-batch-pre-commit",
                |_| { Err(SlateDBError::from(std::io::Error::other("oops"))) }
            );
            self.txn_manager
                .track_recent_committed_write_batch(|| staged.batch.keys(), staged.write.seq);
            fail_point!(
                Arc::clone(&self.fp_registry),
                "write-batch-post-commit",
                |_| { Err(SlateDBError::from(std::io::Error::other("oops"))) }
            );
            self.record_memtable_sequence(staged.write.seq);
        }
        self.maybe_freeze_current_memtable(wal_writer)?;
        Ok(())
    }

    /// Checks the batch for transaction conflicts, converts it to row entries
    /// with `commit_seq`, the sequence number it was queued with, and appends
    /// them to the WAL. The entries are not yet in the memtable or visible to
    /// readers.
    async fn prepare_write_batch(
        &self,
        batch: &WriteBatch,
        options: &WriteOptions,
        commit_seq: u64,
        txn: Option<&DbTransaction>,
        wal_writer: Option<&mut (dyn WalWriter + 'static)>,
    ) -> Result<Result<PreparedWrite, SlateDBError>, SlateDBError> {
        let _options = options;
        #[cfg(not(dst))]
        let now = self.mono_clock.now().await?;
        #[cfg(dst)]
        // Force the current timestamp for DST operations. See #719 for details.
        let now = options.now;
        // Check for transaction conflicts before proceeding with the write batch
        // if this batch is part of a transaction.
        if let Some(txn) = txn {
            if self.txn_manager.check_has_conflict(&txn.id()) {
                return Ok(Err(SlateDBError::TransactionConflict));
            }
        }

        // Count batch-local merge folding on the flush path so DB-side merge
        // resolution uses one metric for both write batches and memtable flushes.
        let (entries, touched_segments, entries_size) = match batch
            .extract_entries(
                commit_seq,
                now,
                self.settings.default_ttl_millis,
                self.flush_merge_operator.clone(),
                self.segment_extractor.as_deref(),
            )
            .await
        {
            Ok(extracted) => extracted,
            Err(error) => return Ok(Err(error)),
        };

        // RFC-0024 route-consistency: when a segment extractor is
        // configured, every write must extract a prefix that does
        // not nest with the current segment set. Runs before the
        // WAL append so a rejected batch produces no durable side
        // effects.
        if let Err(error) = self.validate_segment_antichain(&touched_segments) {
            return Ok(Err(error));
        }

        self.append_to_wal(&entries, wal_writer).await?;
        Ok(Ok(PreparedWrite {
            seq: commit_seq,
            create_ts: now,
            entries,
            touched_segments,
            entries_size,
        }))
    }

    /// Appends a batch's entries to the WAL, if there is one.
    async fn append_to_wal(
        &self,
        entries: &[RowEntry],
        wal_writer: Option<&mut (dyn WalWriter + 'static)>,
    ) -> Result<(), SlateDBError> {
        if let Some(wal_writer) = wal_writer {
            assert!(self.wal_enabled);
            // WAL entries must be appended to the wal buffer atomically. Otherwise,
            // the WAL buffer might flush the entries in the middle of the batch, which
            // would violate the guarantee that batches are written atomically. We do
            // this by appending the entire entry batch in a single call to the WAL buffer,
            // which holds a write lock during the append.
            wal_writer.append(entries).await?;
        } else {
            assert!(!self.wal_enabled);
        }
        Ok(())
    }

    fn maybe_freeze_current_memtable(
        &self,
        wal_writer: Option<&dyn WalWriter>,
    ) -> Result<(), SlateDBError> {
        // extract the information required to make a freeze decision under a read-lock first
        // so we don't call into `WalWriter` while holding a lock
        let (l0_sst_size_est, last_freeze_wal_id) = {
            let guard = self.state.read();
            let meta = guard.memtable().metadata();

            let last_freeze_wal_id = guard
                .state()
                .imm_memtable
                .front()
                .map(|imm| imm.recent_flushed_wal_id())
                .unwrap_or(guard.state().core().replay_after_wal_id);

            let l0_sst_size_est = self
                .table_store
                .estimate_encoded_size_compacted(meta.entry_num, meta.entries_size_in_bytes);

            (l0_sst_size_est, last_freeze_wal_id)
        };

        let wal_should_flush_memtable = wal_writer
            .is_some_and(|wal_writer| wal_writer.should_flush_memtable(last_freeze_wal_id));

        if !wal_should_flush_memtable && l0_sst_size_est < self.settings.l0_sst_size_bytes {
            return Ok(());
        }

        self.freeze_current_memtable()?;
        Ok(())
    }

    fn freeze_current_memtable(&self) -> Result<u64, SlateDBError> {
        let replay_after_wal_id = self.wal_observer.status()?.last_flushed_wal_id;
        let mut guard = self.state.write();
        self.freeze_current_memtable_with_state_guard(&mut guard, replay_after_wal_id);
        let through_seq = guard
            .state()
            .imm_memtable
            .front()
            .and_then(|imm| imm.table().last_seq())
            .unwrap_or(guard.state().core().last_l0_seq);
        Ok(through_seq)
    }

    async fn request_flush(
        &self,
        freeze_memtable: bool,
        wal_writer: Option<&mut Box<dyn WalWriter>>,
    ) -> Result<RequestFlushResult, SlateDBError> {
        let wal_flush = if let Some(wal_writer) = wal_writer {
            wal_writer.request_flush().await?
        } else {
            async { Ok(()) }.boxed()
        };
        let through_seq = if freeze_memtable {
            // `last_flushed_wal_id` may not include the flush above because we do not wait for it.
            // Any earlier WAL is still a safe replay point.
            Some(self.freeze_current_memtable()?)
        } else {
            None
        };
        Ok(RequestFlushResult {
            wal_flush,
            through_seq,
        })
    }

    async fn force_flush(
        &self,
        freeze_memtable: bool,
        wal_writer: Option<&mut Box<dyn WalWriter>>,
    ) -> Result<CheckpointCursor, SlateDBError> {
        let wal_file = if let Some(wal_writer) = wal_writer {
            Some(wal_writer.flush().await?.wal_id)
        } else {
            None
        };
        let cursor = CheckpointCursor {
            seq: self.oracle.last_committed_seq(),
            wal_file,
        };
        if freeze_memtable {
            self.freeze_current_memtable()?;
        }
        Ok(cursor)
    }

    // TODO: this is only pub(crate) because currently the replay logic resides in db_common. We
    //       should consolidate replay and the write path into one module and make this private
    pub(crate) fn freeze_current_memtable_with_state_guard(
        &self,
        guard: &mut RwLockWriteGuard<'_, DbState>,
        replay_after_wal_id: u64,
    ) {
        if guard.memtable().is_empty() {
            return;
        }

        guard.freeze_memtable(replay_after_wal_id);
        let _ = self.memtable_flusher().notify_memtable_frozen();
    }

    /// Requests a flush from the writer task. Sends [`BatchWriterMessage::RequestFlush`] to the
    /// writer event loop, waits for the WAL flush to finish, and returns the memtable sequence
    /// bound when `freeze_memtable` is true.
    #[instrument(level = "trace", skip_all, err(level = tracing::Level::DEBUG))]
    pub(crate) async fn request_batch_writer_flush(
        &self,
        freeze_memtable: bool,
    ) -> Result<Option<u64>, SlateDBError> {
        let (done, rx) = oneshot::channel();
        self.write_notifier.send(BatchWriterMessage::RequestFlush {
            freeze_memtable,
            done,
        })?;
        let result = rx.await??;
        result.wal_flush.await?;
        Ok(result.through_seq)
    }

    /// Forces an immediate WAL cut on the writer task. Sends [`BatchWriterMessage::ForceFlush`] to
    /// the writer event loop and returns the cursor.
    #[instrument(level = "trace", skip_all, err(level = tracing::Level::DEBUG))]
    pub(crate) async fn force_batch_writer_flush(
        &self,
        freeze_memtable: bool,
    ) -> Result<CheckpointCursor, SlateDBError> {
        let (done, rx) = oneshot::channel();
        self.write_notifier.send(BatchWriterMessage::ForceFlush {
            freeze_memtable,
            done,
        })?;
        rx.await?
    }

    /// RFC-0024 route-consistency check. Verifies that `batch_prefixes`,
    /// added to the union of every prefix the writer already knows
    /// about (manifest segments, in-flight imms, the active memtable),
    /// still forms an antichain — no prefix is a proper prefix of
    /// another.
    ///
    /// Optimized for the common case where the batch's prefixes are
    /// already recorded on the active memtable (writes concentrate on
    /// a small set of active segments). That case short-circuits
    /// without consulting older in-memory sources or the manifest.
    /// Only truly novel prefixes pay the manifest binary-search cost.
    ///
    /// Read-only and runs before any durable side-effect, so a
    /// rejection leaves no trace.
    fn validate_segment_antichain(
        &self,
        batch_prefixes: &BTreeSet<Bytes>,
    ) -> Result<(), SlateDBError> {
        if batch_prefixes.is_empty() {
            return Ok(());
        }

        check_batch_antichain(batch_prefixes)?;

        let mut remaining = batch_prefixes.clone();
        let guard = self.state.read();
        let memtable = guard.memtable().table();
        check_segment_prefix_antichain(&mut remaining, memtable)?;
        if remaining.is_empty() {
            return Ok(());
        }
        let cow = guard.state();
        for imm in cow.imm_memtable.iter() {
            check_segment_prefix_antichain(&mut remaining, &imm.table())?;
            if remaining.is_empty() {
                return Ok(());
            }
        }
        let core = cow.core();
        for c in &remaining {
            core.check_segment_prefix_antichain(c.as_ref())?;
        }
        Ok(())
    }

    /// Write entries to the currently active memtable and record
    /// the batch's touched-segment prefixes on it. Returns a durable
    /// watcher for the memtable. When no extractor is configured,
    /// `touched_segments` is empty and recording is a no-op.
    fn write_entries_to_memtable(
        &self,
        entries: Vec<RowEntry>,
        touched_segments: BTreeSet<Bytes>,
    ) -> WatchableOnceCellReader<Result<(), SlateDBError>> {
        let guard = self.state.read();
        let memtable = guard.memtable();
        self.status_manager.add_memtable_segments(&touched_segments);
        memtable.record_touched_segments(touched_segments.clone());
        entries.into_iter().for_each(|entry| {
            if self.settings.memtable_prune_overwrites {
                memtable.put_and_prune_overwritten(entry);
            } else {
                memtable.put(entry);
            }
        });
        memtable.table().durable_watcher()
    }

    fn record_memtable_sequence(&self, seq: u64) {
        let ts = self.system_clock.now();
        let guard = self.state.read();
        guard.memtable().record_sequence(seq, ts);
    }
}

/// Verify that `prefixes` is itself an antichain — no element is a
/// proper prefix of another. The set is sorted (BTreeSet), so it
/// suffices to check every adjacent pair: in a sorted antichain any
/// nesting must surface at an adjacent boundary.
fn check_batch_antichain(prefixes: &BTreeSet<Bytes>) -> Result<(), SlateDBError> {
    let mut prev: Option<&Bytes> = None;
    for cur in prefixes {
        if let Some(p) = prev {
            if cur.starts_with(p.as_ref()) {
                return Err(SlateDBError::InvalidSegmentPrefix {
                    prefix: cur.clone(),
                    conflict: p.clone(),
                });
            }
        }
        prev = Some(cur);
    }
    Ok(())
}

/// Run `check` against every prefix in `remaining` and remove those it
/// reports as exact matches. Stops on the first error from `check`.
fn check_segment_prefix_antichain(
    remaining: &mut BTreeSet<Bytes>,
    table: &KVTable,
) -> Result<(), SlateDBError> {
    let mut to_remove: Vec<Bytes> = Vec::new();
    for c in remaining.iter() {
        if table.ensure_valid_segment(c)? {
            to_remove.push(c.clone());
        }
    }
    for k in to_remove {
        remaining.remove(&k);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object_store::memory::InMemory;
    use crate::wal::test_utils::FakeWalWriter;
    use crate::wal::{WalError, WalObserver, WalStatus};
    use crate::Db;

    enum FailingWalOperation {
        Append,
        Flush,
    }

    struct FailingWalWriter {
        inner: FakeWalWriter,
        operation: FailingWalOperation,
    }

    impl FailingWalWriter {
        fn new(operation: FailingWalOperation) -> Self {
            Self {
                inner: FakeWalWriter::new(0),
                operation,
            }
        }
    }

    #[async_trait]
    impl WalWriter for FailingWalWriter {
        async fn append(&mut self, write_batch: &[RowEntry]) -> Result<(), WalError> {
            if matches!(self.operation, FailingWalOperation::Append) {
                return Err(WalError::Fenced);
            }
            self.inner.append(write_batch).await
        }

        async fn flush(&mut self) -> Result<crate::wal::WalFlushResult, WalError> {
            if matches!(self.operation, FailingWalOperation::Flush) {
                return Err(WalError::Fenced);
            }
            self.inner.flush().await
        }

        fn observer(&self) -> Box<dyn WalObserver> {
            self.inner.observer()
        }

        fn status(&self) -> Result<WalStatus, WalStatus> {
            self.inner.status()
        }

        async fn close(&mut self) -> Result<(), WalError> {
            self.inner.close().await
        }
    }

    /// Build a transaction-less `WriteBatchMessage` with `db`'s next sequence
    /// number and its result receiver, keeping the `txn: None` and channel
    /// boilerplate out of individual tests.
    fn test_message(
        db: &Db,
        batch: WriteBatch,
        options: WriteOptions,
    ) -> (BatchWriterMessage, oneshot::Receiver<WriteBatchResult>) {
        let (done, rx) = oneshot::channel();
        (
            BatchWriterMessage::WriteBatch(WriteBatchRequest {
                batch,
                options,
                seq: db.inner.oracle.next_seq(),
                done,
                txn: None,
                ticket: None,
                prepared: None,
            }),
            rx,
        )
    }

    #[tokio::test]
    async fn test_append_error_notifies_caller_and_fails_handler() {
        let object_store = Arc::new(InMemory::new());
        let db = Db::open(
            "/tmp/test_append_error_notifies_caller_and_fails_handler",
            object_store,
        )
        .await
        .unwrap();
        let wal_writer = Box::new(FailingWalWriter::new(FailingWalOperation::Append));
        let mut handler = WriteBatchEventHandler::new(db.inner.clone(), Some(wal_writer), 1);

        let mut batch = WriteBatch::new();
        batch.put(b"key", b"value");
        let (msg, done_rx) = test_message(&db, batch, WriteOptions::default());

        let handler_error = handler.handle(msg).await.unwrap_err();
        assert!(matches!(handler_error, SlateDBError::Fenced));
        let caller_error = match done_rx.await.unwrap() {
            Ok(_) => panic!("append unexpectedly succeeded"),
            Err(error) => error,
        };
        assert!(matches!(caller_error, SlateDBError::Fenced));
        assert_eq!(db.get(b"key").await.unwrap(), None);

        db.close().await.unwrap();
    }

    #[tokio::test]
    async fn test_flush_error_notifies_caller_and_fails_handler() {
        let object_store = Arc::new(InMemory::new());
        let db = Db::open(
            "/tmp/test_flush_error_notifies_caller_and_fails_handler",
            object_store,
        )
        .await
        .unwrap();
        let wal_writer = Box::new(FailingWalWriter::new(FailingWalOperation::Flush));
        let mut handler = WriteBatchEventHandler::new(db.inner.clone(), Some(wal_writer), 1);
        let (done, done_rx) = oneshot::channel();
        let msg = BatchWriterMessage::RequestFlush {
            freeze_memtable: false,
            done,
        };

        let handler_error = handler.handle(msg).await.unwrap_err();
        assert!(matches!(handler_error, SlateDBError::Fenced));
        let caller_error = match done_rx.await.unwrap() {
            Ok(_) => panic!("request flush unexpectedly succeeded"),
            Err(error) => error,
        };
        assert!(matches!(caller_error, SlateDBError::Fenced));

        let (done, done_rx) = oneshot::channel();
        let msg = BatchWriterMessage::ForceFlush {
            freeze_memtable: true,
            done,
        };

        let handler_error = handler.handle(msg).await.unwrap_err();
        assert!(matches!(handler_error, SlateDBError::Fenced));
        let caller_error = match done_rx.await.unwrap() {
            Ok(_) => panic!("force flush unexpectedly succeeded"),
            Err(error) => error,
        };
        assert!(matches!(caller_error, SlateDBError::Fenced));

        db.close().await.unwrap();
    }

    #[tokio::test]
    async fn test_flush_routes_request_and_force_flushes_to_wal_writer() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct RecordingWalWriter {
            inner: FakeWalWriter,
            flush_calls: Arc<AtomicUsize>,
            request_flush_calls: Arc<AtomicUsize>,
        }

        #[async_trait]
        impl WalWriter for RecordingWalWriter {
            async fn append(&mut self, write_batch: &[RowEntry]) -> Result<(), WalError> {
                self.inner.append(write_batch).await
            }

            async fn flush(&mut self) -> Result<crate::wal::WalFlushResult, WalError> {
                self.flush_calls.fetch_add(1, Ordering::SeqCst);
                self.inner.flush().await
            }

            async fn request_flush(&mut self) -> Result<FlushResultFuture, WalError> {
                self.request_flush_calls.fetch_add(1, Ordering::SeqCst);
                Ok(async { Ok(()) }.boxed())
            }

            fn observer(&self) -> Box<dyn WalObserver> {
                self.inner.observer()
            }

            fn status(&self) -> Result<WalStatus, WalStatus> {
                self.inner.status()
            }

            async fn close(&mut self) -> Result<(), WalError> {
                self.inner.close().await
            }
        }

        let object_store = Arc::new(InMemory::new());
        let db = Db::open(
            "/tmp/test_flush_routes_request_and_force_flushes_to_wal_writer",
            object_store,
        )
        .await
        .unwrap();
        let flush_calls = Arc::new(AtomicUsize::new(0));
        let request_flush_calls = Arc::new(AtomicUsize::new(0));
        let wal_writer = Box::new(RecordingWalWriter {
            inner: FakeWalWriter::new(7),
            flush_calls: Arc::clone(&flush_calls),
            request_flush_calls: Arc::clone(&request_flush_calls),
        });
        let mut handler = WriteBatchEventHandler::new(db.inner.clone(), Some(wal_writer), 1);

        db.put(b"k", b"v").await.unwrap();
        assert!(!db.inner.state.read().memtable().is_empty());

        let (done, done_rx) = oneshot::channel();
        handler
            .handle(BatchWriterMessage::RequestFlush {
                freeze_memtable: false,
                done,
            })
            .await
            .unwrap();
        let result = done_rx.await.unwrap().unwrap();
        assert_eq!(result.through_seq, None);
        result.wal_flush.await.unwrap();
        assert_eq!(request_flush_calls.load(Ordering::SeqCst), 1);
        assert_eq!(flush_calls.load(Ordering::SeqCst), 0);
        assert!(!db.inner.state.read().memtable().is_empty());

        let (done, done_rx) = oneshot::channel();
        handler
            .handle(BatchWriterMessage::ForceFlush {
                freeze_memtable: false,
                done,
            })
            .await
            .unwrap();
        let cursor = done_rx.await.unwrap().unwrap();
        assert_eq!(cursor.wal_file, Some(7));
        assert_eq!(request_flush_calls.load(Ordering::SeqCst), 1);
        assert_eq!(flush_calls.load(Ordering::SeqCst), 1);
        assert!(!db.inner.state.read().memtable().is_empty());

        let (done, done_rx) = oneshot::channel();
        handler
            .handle(BatchWriterMessage::ForceFlush {
                freeze_memtable: true,
                done,
            })
            .await
            .unwrap();
        let cursor = done_rx.await.unwrap().unwrap();
        assert_eq!(cursor.wal_file, Some(7));
        assert_eq!(request_flush_calls.load(Ordering::SeqCst), 1);
        assert_eq!(flush_calls.load(Ordering::SeqCst), 2);
        assert!(db.inner.state.read().memtable().is_empty());

        db.close().await.unwrap();
    }

    #[tokio::test]
    async fn test_user_defined_seqnum() {
        let object_store = Arc::new(InMemory::new());
        let db = Db::open("/tmp/test_user_defined_seqnum", object_store)
            .await
            .unwrap();
        // Write with a user-defined seqnum
        let mut batch = WriteBatch::new();
        batch.put(b"key1", b"value1");
        let write_handle = db
            .write_with_options(
                batch,
                &WriteOptions {
                    #[cfg(dst)]
                    now: 0,
                    seqnum: 42,
                },
            )
            .await
            .unwrap();
        assert_eq!(write_handle.seqnum(), 42);

        // Write without a seqnum and verify auto-assigned is > 42
        let mut batch = WriteBatch::new();
        batch.put(b"key2", b"value2");
        let write_handle = db.write(batch).await.unwrap();
        assert!(write_handle.seqnum() > 42);
    }

    #[tokio::test]
    async fn test_user_defined_seqnum_rejects_lower_value() {
        let object_store = Arc::new(InMemory::new());
        let db = Db::open(
            "/tmp/test_user_defined_seqnum_rejects_lower_value",
            object_store,
        )
        .await
        .unwrap();
        // First, do a normal write to advance the oracle
        let mut batch = WriteBatch::new();
        batch.put(b"key1", b"value1");
        let first_seq = db.write(batch).await.unwrap().seqnum();

        // Try to write with a seqnum <= the current max
        let mut batch = WriteBatch::new();
        batch.put(b"key2", b"value2");
        let result = db
            .inner
            .write_with_options(
                batch,
                &WriteOptions {
                    #[cfg(dst)]
                    now: 0,
                    seqnum: 1,
                },
                None,
            )
            .await;
        assert!(matches!(
            result,
            Err(SlateDBError::InvalidSequenceNumber {
                provided: 1,
                current,
            }) if current == first_seq
        ));
    }

    fn batch(prefixes: &[&[u8]]) -> BTreeSet<Bytes> {
        prefixes.iter().map(|p| Bytes::copy_from_slice(p)).collect()
    }

    fn assert_invalid_segment_prefix(err: SlateDBError, prefix: &[u8], conflict: &[u8]) {
        match err {
            SlateDBError::InvalidSegmentPrefix {
                prefix: p,
                conflict: c,
            } => {
                assert_eq!(p.as_ref(), prefix);
                assert_eq!(c.as_ref(), conflict);
            }
            other => panic!("expected InvalidSegmentPrefix, got {other:?}"),
        }
    }

    #[test]
    fn check_batch_antichain_accepts_empty_set() {
        check_batch_antichain(&BTreeSet::new()).unwrap();
    }

    #[test]
    fn check_batch_antichain_accepts_singleton() {
        check_batch_antichain(&batch(&[b"abc"])).unwrap();
    }

    #[test]
    fn check_batch_antichain_accepts_disjoint_prefixes() {
        check_batch_antichain(&batch(&[b"aaa", b"bbb", b"ccc"])).unwrap();
    }

    #[test]
    fn check_batch_antichain_rejects_ancestor_descendant_pair() {
        // Sorted: ["abc", "abcd"]. Adjacent walk catches abcd extends abc.
        let err = check_batch_antichain(&batch(&[b"abc", b"abcd"])).unwrap_err();
        assert_invalid_segment_prefix(err, b"abcd", b"abc");
    }

    #[test]
    fn check_batch_antichain_rejects_when_nesting_is_not_at_input_adjacency() {
        // Sorted: ["abc", "abcd", "z"]. Adjacent (abc, abcd) catches it
        // even though the original input order placed "z" between them.
        let err = check_batch_antichain(&batch(&[b"abc", b"z", b"abcd"])).unwrap_err();
        assert_invalid_segment_prefix(err, b"abcd", b"abc");
    }

    /// Helper: open a fresh DB with the given segment extractor.
    async fn open_db_with_extractor(
        path: &str,
        extractor: Arc<dyn crate::prefix_extractor::PrefixExtractor>,
    ) -> Db {
        let object_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        Db::builder(path, object_store)
            .with_segment_extractor(extractor)
            .build()
            .await
            .unwrap()
    }

    /// Sanity check: writes against an extractor-configured DB succeed and
    /// land in the memtable when every key produces a non-nesting prefix.
    /// Three sibling 3-byte prefixes in a single batch is the typical
    /// happy path — the unsegmented branch (legacy) should match.
    #[tokio::test]
    async fn write_with_extractor_accepts_disjoint_prefixes_in_one_batch() {
        let db = open_db_with_extractor(
            "/tmp/test_write_disjoint_prefixes",
            Arc::new(crate::test_utils::FixedThreeBytePrefixExtractor),
        )
        .await;

        let mut batch = WriteBatch::new();
        batch.put(b"aaa-1", b"v1");
        batch.put(b"bbb-1", b"v2");
        batch.put(b"ccc-1", b"v3");
        db.write(batch).await.unwrap();

        // Round-trip through the read path confirms the entries actually
        // landed somewhere.
        for (k, v) in [
            (&b"aaa-1"[..], &b"v1"[..]),
            (&b"bbb-1"[..], &b"v2"[..]),
            (&b"ccc-1"[..], &b"v3"[..]),
        ] {
            let got = db.get(k).await.unwrap().unwrap();
            assert_eq!(got.as_ref(), v);
        }
        db.close().await.unwrap();
    }

    /// A batch whose extracted prefixes nest with each other is rejected
    /// up front. The deliberately non-conforming test extractor returns
    /// `Some(2)` for `"ab*"` and `Some(3)` for `"abc*"`, so a batch with
    /// both yields prefixes `"ab"` and `"abc"` — a strict nest.
    #[tokio::test]
    async fn write_rejects_intra_batch_nesting_prefixes() {
        let db = open_db_with_extractor(
            "/tmp/test_write_intra_batch_nesting",
            Arc::new(crate::test_utils::NonAntichainTestPrefixExtractor),
        )
        .await;

        let mut batch = WriteBatch::new();
        batch.put(b"abc-x", b"v1"); // prefix "abc"
        batch.put(b"ab-y", b"v2"); // prefix "ab" — nests with "abc"
        let err = db.write(batch).await.unwrap_err();
        assert!(matches!(err.kind(), crate::error::ErrorKind::Invalid));
        // Nothing should be visible — the rejected batch left no trace.
        assert!(db.get(b"abc-x").await.unwrap().is_none());
        assert!(db.get(b"ab-y").await.unwrap().is_none());
        db.close().await.unwrap();
    }

    /// A new write is rejected when its extracted prefix would nest with a
    /// segment already present in the manifest. The first write succeeds
    /// and creates segment `"abc"`; the second tries to introduce `"ab"`
    /// (a strict ancestor) and is rejected.
    #[tokio::test]
    async fn write_rejects_when_new_prefix_nests_existing_segment() {
        let db = open_db_with_extractor(
            "/tmp/test_write_nests_existing_segment",
            Arc::new(crate::test_utils::NonAntichainTestPrefixExtractor),
        )
        .await;

        let mut batch = WriteBatch::new();
        batch.put(b"abc-1", b"v1"); // prefix "abc"
        db.write(batch).await.unwrap();
        // Force memtable → L0 → manifest update so the new segment is
        // visible in the next state read. The default `flush()` only
        // flushes the WAL when WAL is enabled.
        db.flush_with_options(crate::config::FlushOptions {
            flush_type: crate::config::FlushType::MemTable,
        })
        .await
        .unwrap();

        // Sanity: segment "abc" is now in the manifest.
        {
            let guard = db.inner.state.read();
            let cow = guard.state();
            let prefixes: Vec<&[u8]> = cow
                .core()
                .segments
                .iter()
                .map(|s| s.prefix.as_ref())
                .collect();
            assert!(
                prefixes.iter().any(|p| *p == &b"abc"[..]),
                "expected segment 'abc' to be persisted; got {:?}",
                prefixes
            );
        }

        // Second batch routes to "ab", which is a strict prefix of "abc".
        let mut batch = WriteBatch::new();
        batch.put(b"ab-1", b"v2");
        let err = db.write(batch).await.unwrap_err();
        assert!(matches!(err.kind(), crate::error::ErrorKind::Invalid));
        assert!(db.get(b"ab-1").await.unwrap().is_none());
        db.close().await.unwrap();
    }

    /// A new write is rejected when its prefix nests with one already
    /// recorded on the active memtable but not yet flushed. Pins down
    /// the per-source check: removing it would let the manifest-only
    /// fallback miss this conflict because the conflicting prefix
    /// has never been persisted.
    #[tokio::test]
    async fn write_rejects_when_new_prefix_nests_active_memtable_prefix() {
        let db = open_db_with_extractor(
            "/tmp/test_write_nests_memtable_prefix",
            Arc::new(crate::test_utils::NonAntichainTestPrefixExtractor),
        )
        .await;

        // First write lands in the active memtable, recording prefix "abc".
        // No flush — manifest still has no segments.
        let mut first = WriteBatch::new();
        first.put(b"abc-1", b"v1");
        db.write(first).await.unwrap();
        {
            let guard = db.inner.state.read();
            assert!(
                guard.state().core().segments.is_empty(),
                "manifest must not yet contain any segment for this test to be meaningful"
            );
        }

        // Second write routes to "ab" — a strict prefix of "abc" sitting
        // on the active memtable. Must be rejected.
        let mut second = WriteBatch::new();
        second.put(b"ab-2", b"v2");
        let err = db.write(second).await.unwrap_err();
        assert!(matches!(err.kind(), crate::error::ErrorKind::Invalid));
        assert!(db.get(b"ab-2").await.unwrap().is_none());
        assert_eq!(db.get(b"abc-1").await.unwrap().unwrap().as_ref(), b"v1");
        db.close().await.unwrap();
    }

    /// An extractor that returns `Some(0)` — even consistently — is a
    /// configuration error: it would route every key into the empty-
    /// prefix segment, blocking any subsequent named-segment write
    /// because the empty prefix nests with all of them. Reject the
    /// write up front so the user sees the cause clearly.
    #[tokio::test]
    async fn write_rejects_empty_extractor_prefix() {
        #[derive(Debug)]
        struct AlwaysEmptyExtractor;
        impl crate::prefix_extractor::PrefixExtractor for AlwaysEmptyExtractor {
            fn name(&self) -> &str {
                "always-empty"
            }
            fn prefix_len(&self, _target: &crate::prefix_extractor::PrefixTarget) -> Option<usize> {
                Some(0)
            }
        }
        let db = open_db_with_extractor(
            "/tmp/test_write_empty_prefix",
            Arc::new(AlwaysEmptyExtractor),
        )
        .await;

        let mut batch = WriteBatch::new();
        batch.put(b"any-key", b"v1");
        let err = db.write(batch).await.unwrap_err();
        assert!(matches!(err.kind(), crate::error::ErrorKind::Invalid));
        assert!(
            err.to_string().contains("empty prefix"),
            "expected empty-prefix error, got: {err}"
        );
        // Nothing got durable — the rejected batch left no trace.
        assert!(db.get(b"any-key").await.unwrap().is_none());
        db.close().await.unwrap();
    }

    /// No-extractor DBs continue to accept arbitrary keys with no
    /// validation — the segment-routing check is a no-op.
    #[tokio::test]
    async fn write_without_extractor_accepts_arbitrary_keys() {
        let object_store = Arc::new(InMemory::new());
        let db = Db::open("/tmp/test_write_no_extractor", object_store)
            .await
            .unwrap();
        let mut batch = WriteBatch::new();
        batch.put(b"a", b"v1");
        batch.put(b"abc", b"v2");
        batch.put(b"abcdef", b"v3");
        db.write(batch).await.unwrap();
        for (k, v) in [
            (&b"a"[..], &b"v1"[..]),
            (&b"abc"[..], &b"v2"[..]),
            (&b"abcdef"[..], &b"v3"[..]),
        ] {
            assert_eq!(db.get(k).await.unwrap().unwrap().as_ref(), v);
        }
        db.close().await.unwrap();
    }

    fn prune_settings() -> crate::config::Settings {
        crate::config::Settings {
            memtable_prune_overwrites: true,
            ..Default::default()
        }
    }

    fn active_memtable_entry_num(db: &Db) -> usize {
        db.inner
            .state
            .read()
            .memtable()
            .table()
            .metadata()
            .entry_num
    }

    #[tokio::test]
    async fn test_memtable_prune_overwrites_keeps_one_row_per_key() {
        let db = Db::builder(
            "/tmp/test_memtable_prune_overwrites_keeps_one_row_per_key",
            Arc::new(InMemory::new()),
        )
        .with_settings(prune_settings())
        .build()
        .await
        .unwrap();

        db.put(b"key", b"v1").await.unwrap();
        db.put(b"key", b"v2").await.unwrap();
        db.put(b"key", b"v3").await.unwrap();
        db.put(b"other", b"x").await.unwrap();

        assert_eq!(active_memtable_entry_num(&db), 2);
        assert_eq!(db.get(b"key").await.unwrap().unwrap().as_ref(), b"v3");
        assert_eq!(db.get(b"other").await.unwrap().unwrap().as_ref(), b"x");
        db.close().await.unwrap();
    }

    /// Writes of one or two keys each, with a ticket per write. Callers of
    /// even writes insert their own entries; odd writes' callers are gone, so
    /// the writer inserts them.
    fn caller_insert_messages(
        db: &Db,
        writes: &[&[&[u8]]],
    ) -> (
        Vec<BatchWriterMessage>,
        Vec<oneshot::Receiver<WriteBatchResult>>,
        Vec<tokio::task::JoinHandle<()>>,
    ) {
        let mut messages = Vec::new();
        let mut receivers = Vec::new();
        let mut callers = Vec::new();
        for (i, keys) in writes.iter().enumerate() {
            let mut batch = WriteBatch::new();
            for key in *keys {
                batch.put(key, format!("value{i}").as_bytes());
            }
            let (mut message, done_rx) = test_message(db, batch, WriteOptions::default());
            let BatchWriterMessage::WriteBatch(request) = &mut message else {
                unreachable!("test_message builds writes");
            };
            let (ticket, ticket_rx) = oneshot::channel();
            request.ticket = Some(ticket);
            if i % 2 == 0 {
                callers.push(tokio::spawn(async move {
                    if let Ok(ticket) = ticket_rx.await {
                        ticket.insert();
                    }
                }));
            }
            messages.push(message);
            receivers.push(done_rx);
        }
        (messages, receivers, callers)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_handle_batch_with_caller_inserts_publishes_group() {
        let db = Db::open(
            "/tmp/test_handle_batch_with_caller_inserts_publishes_group",
            Arc::new(InMemory::new()),
        )
        .await
        .unwrap();
        let mut handler =
            WriteBatchEventHandler::new(db.inner.clone(), Some(Box::new(FakeWalWriter::new(0))), 1);
        handler.caller_inserts = true;
        let keys: Vec<Vec<u8>> = (0..600)
            .map(|i| format!("key{i:04}").into_bytes())
            .collect();
        let writes: Vec<Vec<&[u8]>> = keys
            .chunks(2)
            .map(|pair| pair.iter().map(Vec::as_slice).collect())
            .collect();
        let writes: Vec<&[&[u8]]> = writes.iter().map(Vec::as_slice).collect();
        let (messages, receivers, callers) = caller_insert_messages(&db, &writes);

        handler.handle_batch(messages).await.unwrap();
        for caller in callers {
            caller.await.unwrap();
        }
        let mut last_seq = 0;
        for done_rx in receivers {
            let seq = done_rx.await.unwrap().unwrap().seqnum();
            assert!(seq > last_seq);
            last_seq = seq;
        }
        assert_eq!(active_memtable_entry_num(&db), 600);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_handle_batch_with_caller_inserts_prunes_repeated_keys_in_order() {
        let db = Db::builder(
            "/tmp/test_handle_batch_with_caller_inserts_prunes_repeated_keys_in_order",
            Arc::new(InMemory::new()),
        )
        .with_settings(prune_settings())
        .build()
        .await
        .unwrap();
        let mut handler =
            WriteBatchEventHandler::new(db.inner.clone(), Some(Box::new(FakeWalWriter::new(0))), 1);
        handler.caller_inserts = true;

        // Distinct keys: callers insert, and each insert prunes nothing.
        let (messages, receivers, callers) =
            caller_insert_messages(&db, &[&[b"a"], &[b"b"], &[b"c"], &[b"d"]]);
        handler.handle_batch(messages).await.unwrap();
        for caller in callers {
            caller.await.unwrap();
        }
        for done_rx in receivers {
            done_rx.await.unwrap().unwrap();
        }
        assert_eq!(active_memtable_entry_num(&db), 4);

        // A key in several writes of one group: the writer inserts them in
        // order, so each version prunes the one before it.
        let (messages, receivers, callers) =
            caller_insert_messages(&db, &[&[b"a"], &[b"x"], &[b"a"], &[b"a", b"y"]]);
        handler.handle_batch(messages).await.unwrap();
        for caller in callers {
            caller.await.unwrap();
        }
        for done_rx in receivers {
            done_rx.await.unwrap().unwrap();
        }
        assert_eq!(active_memtable_entry_num(&db), 6);
    }
}
