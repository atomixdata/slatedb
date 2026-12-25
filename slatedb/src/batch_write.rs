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

use crate::commit_queue::{CommitQueue, Committed};
use crate::config::WriteOptions;
use crate::db::{QueuedWrite, WriteQueue};
use crate::db_state::DbState;
use crate::db_transaction::DbTransaction;
use crate::dispatcher::MessageHandler;
use crate::mem_table::KVTable;
use crate::memtable_flusher::CheckpointCursor;
use crate::memtable_insert::{wait_until, MemtableInsertPool};
use crate::oracle::Oracle;
use crate::types::RowEntry;
use crate::utils::WatchableOnceCellReader;
use crate::wal::{FlushResultFuture, WalWriter};
use crate::{batch::WriteBatch, db::DbInner, db::WriteHandle, error::SlateDBError};
use bytes::Bytes;
use parking_lot::{MutexGuard, RwLockWriteGuard};
use std::collections::BTreeSet;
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

/// The most queued messages the writer takes at once.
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

/// A batch converted to row entries before it has a sequence number, for a
/// write that is inserted on its caller's thread. See
/// [`DbInner::prepare_entries`].
pub(crate) struct PreparedEntries {
    pub(crate) create_ts: i64,
    /// The batch's entries. They get their sequence number when the write
    /// takes it.
    pub(crate) entries: Vec<RowEntry>,
    pub(crate) touched_segments: BTreeSet<Bytes>,
    pub(crate) entries_size: u64,
}

/// A prepared non-transactional write in a group, waiting for the group's
/// memtable insert.
struct StagedWrite {
    write: PreparedWrite,
    /// The batch, kept for its keys: a transaction that is active when the
    /// write is published checks them for conflicts.
    batch: WriteBatch,
    done: oneshot::Sender<WriteBatchResult>,
}

/// A message processed by the batch writer event loop.
#[allow(clippy::large_enum_variant)]
pub(crate) enum BatchWriterMessage {
    /// Apply a write batch to the WAL and memtable. This may trigger freezing the memtable.
    WriteBatch(WriteBatchRequest),
    /// Append a write's entries to the WAL, when callers insert their own
    /// writes. Sent in sequence order, under the write queue lock.
    WalAppend {
        /// The write's entries, which share its sequence number. The writer
        /// task joins the entries of consecutive writes into one append.
        entries: Vec<RowEntry>,
    },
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
    /// Cut the WAL immediately and return the cursor for `seq`. Sent when
    /// callers insert their own writes, right after the WAL append of the
    /// write with `seq`, so the cut holds every write up to `seq` and no
    /// later one.
    CutWal {
        seq: u64,
        /// Sends the cursor after the writer processes this message.
        done: oneshot::Sender<Result<CheckpointCursor, SlateDBError>>,
    },
}

pub(crate) struct WriteBatchRequest {
    pub(crate) batch: WriteBatch,
    pub(crate) options: WriteOptions,
    /// The batch's sequence number, assigned when it was queued. Writes are
    /// queued in sequence order. `None` when callers insert their own writes:
    /// the writer then numbers the batches it applies itself.
    pub(crate) seq: Option<u64>,
    pub(crate) done: oneshot::Sender<WriteBatchResult>,
    /// Holds the committing transaction once it is enqueued, ownership
    /// transfers from the caller to the writer. `None` for
    /// non-transactional writes. Fix for #1732.
    pub(crate) txn: Option<DbTransaction>,
}

impl std::fmt::Debug for BatchWriterMessage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BatchWriterMessage::WriteBatch(WriteBatchRequest { batch, options, .. }) => f
                .debug_struct("WriteBatch")
                .field("batch", batch)
                .field("options", options)
                .finish(),
            BatchWriterMessage::WalAppend { entries } => f
                .debug_struct("WalAppend")
                .field("entries", &entries.len())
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
            BatchWriterMessage::CutWal { seq, .. } => {
                f.debug_struct("CutWal").field("seq", seq).finish()
            }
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
    /// Whether callers insert their own writes. See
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
        } = request;
        let seq = seq.expect("a write has its sequence number unless callers insert");
        let result = self
            .db_inner
            .stage_write_batch(&batch, &options, seq, self.wal_writer.as_deref_mut())
            .await;
        match result {
            Ok(Ok(write)) => {
                group.push(StagedWrite { write, batch, done });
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
        let helpers = self.memtable_insert_tasks - 1;
        let pool = self
            .insert_pool
            .get_or_insert_with(|| MemtableInsertPool::new(helpers));
        self.db_inner.insert_staged_writes(group, pool)?;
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
        // The write's caller already has its result.
        BatchWriterMessage::WalAppend { .. } => {}
        BatchWriterMessage::RequestFlush { done, .. } => {
            let _ = done.send(Err(error.clone()));
        }
        BatchWriterMessage::ForceFlush { done, .. } => {
            let _ = done.send(Err(error.clone()));
        }
        BatchWriterMessage::CutWal { done, .. } => {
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
            }) => {
                let result = if self.caller_inserts {
                    self.db_inner
                        .write_in_sequence(batch, &options, txn.as_ref())
                        .await
                } else {
                    let seq = seq.expect("a write has its sequence number unless callers insert");
                    let wal_writer = self.wal_writer.as_deref_mut();
                    self.db_inner
                        .write_batch(batch, &options, seq, txn.as_ref(), wal_writer)
                        .await
                };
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
            BatchWriterMessage::WalAppend { entries } => {
                let wal_writer = self.wal_writer.as_deref_mut();
                self.db_inner.append_to_wal(&entries, wal_writer).await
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
            BatchWriterMessage::CutWal { seq, done } => {
                let result = self.db_inner.cut_wal(self.wal_writer.as_mut()).await;
                match result {
                    Ok(wal_file) => {
                        let _ = done.send(Ok(CheckpointCursor { seq, wal_file }));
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
    ///
    /// When callers insert their own writes, the messages are WAL appends,
    /// transaction commits and flushes, handled one at a time. Consecutive
    /// WAL appends go to the WAL as one append, so that the WAL writes and
    /// acknowledges them together.
    async fn handle_batch(
        &mut self,
        messages: Vec<BatchWriterMessage>,
    ) -> Result<(), SlateDBError> {
        if self.caller_inserts {
            let mut messages = messages.into_iter().peekable();
            while let Some(mut message) = messages.next() {
                if let BatchWriterMessage::WalAppend { entries } = &mut message {
                    while let Some(BatchWriterMessage::WalAppend { entries: next }) = messages
                        .next_if(|next| matches!(next, BatchWriterMessage::WalAppend { .. }))
                    {
                        entries.extend(next);
                    }
                }
                if let Err(error) = self.handle(message).await {
                    messages.for_each(|message| fail_message(message, &error));
                    return Err(error);
                }
            }
            // Callers freeze a full memtable themselves. Only the writer sees
            // the WAL ask for a freeze.
            return self
                .db_inner
                .maybe_freeze_current_memtable(self.wal_writer.as_deref());
        }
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
            fail_message(msg, &error);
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
        Ok(PreparedEntries {
            create_ts,
            entries,
            touched_segments,
            entries_size,
        })
    }

    /// Gives a prepared write its sequence number and inserts its entries into
    /// the active memtable, on the caller's thread. The write waits for no
    /// other write. It is visible to readers once every write with a lower
    /// sequence number is inserted too: see [`CommitQueue`].
    ///
    /// Nothing between the sequence number and the end of the insert waits or
    /// can be cancelled, so a write that has a sequence number always
    /// finishes its insert.
    pub(crate) fn insert_write(
        &self,
        batch: WriteBatch,
        options: &WriteOptions,
        mut prepared: PreparedEntries,
    ) -> Result<QueuedWrite, SlateDBError> {
        let (seq, table) = {
            let mut queue = self.write_queue.lock();
            self.validate_segment_antichain(&prepared.touched_segments)?;
            let seq = self.assign_seq(options)?;
            let table = self.queue_inserted_write(&mut queue, seq, &mut prepared)?;
            (seq, table)
        };
        let create_ts = prepared.create_ts;
        self.finish_inserted_write(seq, &table, prepared, Committed::Batch(batch))?;
        self.maybe_freeze_full_memtable(&table)?;
        Ok(QueuedWrite::Inserted { seq, create_ts })
    }

    /// Applies a batch that the writer task orders, when callers insert their
    /// own writes: a transaction's commit. Its conflict check needs every
    /// earlier write published, and no write may take a sequence number
    /// between the check and the commit's own.
    async fn write_in_sequence(
        &self,
        batch: WriteBatch,
        options: &WriteOptions,
        txn: Option<&DbTransaction>,
    ) -> Result<WriteBatchResult, SlateDBError> {
        let mut prepared = match self.prepare_entries(&batch, options).await {
            Ok(prepared) => prepared,
            Err(error) => return Ok(Err(error)),
        };
        let (seq, table) = {
            let mut queue = self.quiesce_writes();
            if let Some(txn) = txn {
                if self.txn_manager.check_has_conflict(&txn.id()) {
                    return Ok(Err(SlateDBError::TransactionConflict));
                }
            }
            if let Err(error) = self.validate_segment_antichain(&prepared.touched_segments) {
                return Ok(Err(error));
            }
            let seq = match self.assign_seq(options) {
                Ok(seq) => seq,
                Err(error) => return Ok(Err(error)),
            };
            let table = self.queue_inserted_write(&mut queue, seq, &mut prepared)?;
            (seq, table)
        };
        let create_ts = prepared.create_ts;
        let committed = match txn {
            Some(txn) => Committed::Transaction(txn.id()),
            None => Committed::Batch(batch),
        };
        self.finish_inserted_write(seq, &table, prepared, committed)?;
        Ok(Ok(WriteHandle::new_with_waiter(
            seq,
            create_ts,
            self.status_manager.durability_waiter(),
        )))
    }

    /// Queues a write that has just taken `seq`, under the write queue lock:
    /// gives its entries the sequence number, sends them to the writer task
    /// for the WAL, adds the write to the commit queue and records its
    /// segments on the active memtable. Returns the active memtable's table.
    /// It stays active until the write is published, because a freeze first
    /// waits for the commit queue to empty.
    ///
    /// The caller checks the segments under the same lock, so no other write
    /// records a nesting segment in between.
    fn queue_inserted_write(
        &self,
        queue: &mut WriteQueue,
        seq: u64,
        prepared: &mut PreparedEntries,
    ) -> Result<Arc<KVTable>, SlateDBError> {
        for entry in &mut prepared.entries {
            entry.seq = seq;
        }
        if self.wal_enabled {
            self.write_notifier.send(BatchWriterMessage::WalAppend {
                entries: prepared.entries.clone(),
            })?;
        }
        self.commits.push(seq)?;
        let table = queue
            .table
            .get_or_insert_with(|| Arc::clone(self.state.read().memtable().table()));
        if !prepared.touched_segments.is_empty() {
            let touched_segments = std::mem::take(&mut prepared.touched_segments);
            self.status_manager.add_memtable_segments(&touched_segments);
            table.record_touched_segments(touched_segments);
        }
        Ok(Arc::clone(table))
    }

    /// Inserts a queued write's entries into `table`, then publishes every
    /// write at the head of the commit queue whose insert is done. Only a
    /// fail point makes it return an error.
    #[allow(clippy::panic)]
    fn finish_inserted_write(
        &self,
        seq: u64,
        table: &KVTable,
        prepared: PreparedEntries,
        committed: Committed,
    ) -> Result<(), SlateDBError> {
        let PreparedEntries {
            create_ts: _,
            entries,
            touched_segments: _,
            entries_size,
        } = prepared;
        // If the insert does not finish, no later write can become visible.
        let unfinished = UnfinishedInsert(&self.commits);
        if self.settings.memtable_prune_overwrites {
            table.put_all_and_prune_overwritten(entries);
        } else {
            table.put_all(entries);
        }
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

        // Recording and visibility move together, as on the writer task's
        // paths, so a transaction that misses a write in its snapshot still
        // sees it as a conflict.
        self.commits.finish(seq, committed, |writes| {
            self.txn_manager.track_recent_commits(writes);
            let last = writes.last().expect("at least one write is published");
            // Every write in the queue is in `table`: see `queue_inserted_write`.
            table.record_sequence(last.seq, self.system_clock.now());
        });
        std::mem::forget(unfinished);

        // insert a fail point to make it easier to test the case where the transaction is committed but
        // but remaining work hasn't been done. this is useful for testing that transaction commits and
        // commited seqnums get updated in lock-step. See #1301 for details.
        fail_point!(
            Arc::clone(&self.fp_registry),
            "write-batch-post-commit",
            |_| { Err(SlateDBError::from(std::io::Error::other("oops"))) }
        );
        Ok(())
    }

    /// Stops writes from taking sequence numbers and waits until every write
    /// that has one is published. While the returned guard is held, no insert
    /// into the memtable is in progress.
    ///
    /// The wait is short: an insert that has started runs without waiting.
    fn quiesce_writes(&self) -> MutexGuard<'_, WriteQueue> {
        let queue = self.write_queue.lock();
        wait_until(|| self.commits.is_empty());
        queue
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

    /// Freezes the active memtable if it is full or the WAL asks for it.
    fn maybe_freeze_current_memtable(
        &self,
        wal_writer: Option<&dyn WalWriter>,
    ) -> Result<(), SlateDBError> {
        if !self.should_freeze_current_memtable(wal_writer) {
            return Ok(());
        }
        let mut queue = self.quiesce_writes();
        // A caller may have frozen the memtable meanwhile.
        if !self.should_freeze_current_memtable(wal_writer) {
            return Ok(());
        }
        self.freeze_quiesced(&mut queue)?;
        Ok(())
    }

    fn should_freeze_current_memtable(&self, wal_writer: Option<&dyn WalWriter>) -> bool {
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

        wal_should_flush_memtable || l0_sst_size_est >= self.settings.l0_sst_size_bytes
    }

    /// Freezes `table` if it is full and still the active memtable's. Called
    /// by a write that has just inserted into it.
    fn maybe_freeze_full_memtable(&self, table: &Arc<KVTable>) -> Result<(), SlateDBError> {
        let meta = table.metadata();
        let l0_sst_size_est = self
            .table_store
            .estimate_encoded_size_compacted(meta.entry_num, meta.entries_size_in_bytes);
        if l0_sst_size_est < self.settings.l0_sst_size_bytes {
            return Ok(());
        }
        let mut queue = self.quiesce_writes();
        // Another write may have frozen it meanwhile.
        let active = queue
            .table
            .as_ref()
            .is_some_and(|active| Arc::ptr_eq(active, table));
        if !active {
            return Ok(());
        }
        self.freeze_quiesced(&mut queue)?;
        Ok(())
    }

    /// Freezes the active memtable and returns the highest sequence number
    /// that the frozen memtables cover.
    fn freeze_current_memtable(&self) -> Result<u64, SlateDBError> {
        let mut queue = self.quiesce_writes();
        self.freeze_quiesced(&mut queue)
    }

    /// Freezes the active memtable while no insert is in progress, so that
    /// the frozen table never changes again: see [`Self::quiesce_writes`].
    /// Returns the highest sequence number that the frozen memtables cover.
    ///
    /// Every write in a WAL file that is flushed by now has its sequence
    /// number, so it is in this memtable or an older one, and the last
    /// flushed WAL file is a safe replay point.
    fn freeze_quiesced(&self, queue: &mut WriteQueue) -> Result<u64, SlateDBError> {
        let replay_after_wal_id = self.wal_observer.status()?.last_flushed_wal_id;
        let mut guard = self.state.write();
        self.freeze_current_memtable_with_state_guard(&mut guard, replay_after_wal_id);
        queue.table = None;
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
        let wal_file = self.cut_wal(wal_writer).await?;
        let cursor = CheckpointCursor {
            seq: self.oracle.last_committed_seq(),
            wal_file,
        };
        if freeze_memtable {
            self.freeze_current_memtable()?;
        }
        Ok(cursor)
    }

    /// Flushes the WAL, if there is one, and returns the id of its last file.
    async fn cut_wal(
        &self,
        wal_writer: Option<&mut Box<dyn WalWriter>>,
    ) -> Result<Option<u64>, SlateDBError> {
        match wal_writer {
            Some(wal_writer) => Ok(Some(wal_writer.flush().await?.wal_id)),
            None => Ok(None),
        }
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
        let through_seq = if self.caller_inserts && freeze_memtable {
            // Freeze here and ask for the WAL flush under the same lock: the
            // WAL append of every write in the frozen memtable is then queued
            // before the flush, which so covers them all.
            let mut queue = self.quiesce_writes();
            let through_seq = self.freeze_quiesced(&mut queue)?;
            self.write_notifier.send(BatchWriterMessage::RequestFlush {
                freeze_memtable: false,
                done,
            })?;
            Some(through_seq)
        } else {
            self.write_notifier.send(BatchWriterMessage::RequestFlush {
                freeze_memtable,
                done,
            })?;
            None
        };
        let result = rx.await??;
        result.wal_flush.await?;
        Ok(through_seq.or(result.through_seq))
    }

    /// Forces an immediate WAL cut on the writer task. Sends [`BatchWriterMessage::ForceFlush`] to
    /// the writer event loop and returns the cursor.
    #[instrument(level = "trace", skip_all, err(level = tracing::Level::DEBUG))]
    pub(crate) async fn force_batch_writer_flush(
        &self,
        freeze_memtable: bool,
    ) -> Result<CheckpointCursor, SlateDBError> {
        let (done, rx) = oneshot::channel();
        if self.caller_inserts {
            // The cursor covers every write that has a sequence number now.
            // Their WAL appends may still be queued, so the cut is queued
            // behind them, under the lock that orders the appends.
            let mut queue = self.quiesce_writes();
            let seq = self.oracle.last_committed_seq();
            if freeze_memtable {
                self.freeze_quiesced(&mut queue)?;
            }
            self.write_notifier
                .send(BatchWriterMessage::CutWal { seq, done })?;
        } else {
            self.write_notifier.send(BatchWriterMessage::ForceFlush {
                freeze_memtable,
                done,
            })?;
        }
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

/// Fails the commit queue if a write's insert ends before the write is
/// published: by a panic, or by an error from a fail point.
struct UnfinishedInsert<'a>(&'a CommitQueue);

impl Drop for UnfinishedInsert<'_> {
    fn drop(&mut self) {
        self.0.fail(SlateDBError::BackgroundTaskPanic(
            "a write's memtable insert did not finish".to_string(),
        ));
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
    use crate::config::CloseOptions;
    use crate::object_store::memory::InMemory;
    use crate::wal::test_utils::FakeWalWriter;
    use crate::wal::{
        WalError, WalIterator, WalObserver, WalRows, WalStatus, WriterInit, WriterInitResult,
        WriterManifest,
    };
    use crate::Db;
    use parking_lot::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    enum FailingWalOperation {
        Append,
        Flush,
    }

    struct FailingWalWriter {
        inner: FakeWalWriter,
        operation: FailingWalOperation,
    }

    /// Records the sequence numbers of the entries in each append.
    struct RecordingWalWriter {
        inner: FakeWalWriter,
        appends: Arc<Mutex<Vec<Vec<u64>>>>,
    }

    #[async_trait]
    impl WalWriter for RecordingWalWriter {
        async fn append(&mut self, write_batch: &[RowEntry]) -> Result<(), WalError> {
            let seqs = write_batch.iter().map(|entry| entry.seq).collect();
            self.appends.lock().push(seqs);
            Ok(())
        }

        async fn flush(&mut self) -> Result<crate::wal::WalFlushResult, WalError> {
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
                seq: Some(db.inner.oracle.next_seq()),
                done,
                txn: None,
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

    fn caller_inserts_settings() -> crate::config::Settings {
        crate::config::Settings {
            caller_inserts: true,
            ..Default::default()
        }
    }

    async fn open_caller_inserts_db(path: &'static str) -> Db {
        Db::builder(path, Arc::new(InMemory::new()))
            .with_settings(caller_inserts_settings())
            .build()
            .await
            .unwrap()
    }

    /// Concurrent writers fill and freeze the memtable many times, while
    /// memtable flushes and checkpoints run. Every write is readable
    /// afterwards, and again after the database is reopened.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_insert_write_concurrent_writers() {
        use crate::config::{CheckpointOptions, CheckpointScope, FlushOptions, FlushType};
        use std::sync::atomic::{AtomicBool, Ordering};

        const WRITERS: u32 = 8;
        const WRITES: u32 = 500;
        const PATH: &str = "/tmp/test_insert_write_concurrent_writers";

        async fn check(db: &Db, last_shared: u32) {
            for writer in 0..WRITERS {
                for write in 0..WRITES {
                    let value = db.get(format!("own/{writer}/{write}")).await.unwrap();
                    assert_eq!(value.as_deref(), Some(&write.to_be_bytes()[..]));
                }
                let value = db.get(format!("last/{writer}")).await.unwrap();
                assert_eq!(value.as_deref(), Some(&(WRITES - 1).to_be_bytes()[..]));
            }
            let value = db.get(b"shared").await.unwrap();
            assert_eq!(value.as_deref(), Some(&last_shared.to_be_bytes()[..]));
        }

        let object_store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        let settings = crate::config::Settings {
            // A few dozen writes fill a memtable.
            l0_sst_size_bytes: 8 * 1024,
            l0_max_ssts: 4096,
            l0_max_ssts_per_key: 4096,
            memtable_prune_overwrites: true,
            ..caller_inserts_settings()
        };
        let db = Arc::new(
            Db::builder(PATH, object_store.clone())
                .with_settings(settings.clone())
                .build()
                .await
                .unwrap(),
        );
        let first_seq = db.inner.oracle.last_seq();

        let writers = (0..WRITERS).map(|writer| {
            let db = db.clone();
            tokio::spawn(async move {
                let mut last_shared = 0;
                for write in 0..WRITES {
                    let mut batch = WriteBatch::new();
                    batch.put(format!("own/{writer}/{write}"), write.to_be_bytes());
                    // Rewritten by this writer, and by every writer.
                    batch.put(format!("last/{writer}"), write.to_be_bytes());
                    batch.put(b"shared", writer.to_be_bytes());
                    last_shared = db.write(batch).await.unwrap().seqnum();
                }
                (last_shared, writer)
            })
        });
        let done = Arc::new(AtomicBool::new(false));
        let flusher = {
            let db = db.clone();
            let done = done.clone();
            tokio::spawn(async move {
                while !done.load(Ordering::Acquire) {
                    db.flush_with_options(FlushOptions {
                        flush_type: FlushType::MemTable,
                    })
                    .await
                    .unwrap();
                    db.create_checkpoint(CheckpointScope::All, &CheckpointOptions::default())
                        .await
                        .unwrap();
                }
            })
        };
        let mut last_writes = Vec::new();
        for writer in futures::future::join_all(writers).await {
            last_writes.push(writer.unwrap());
        }
        done.store(true, Ordering::Release);
        flusher.await.unwrap();

        // Every write is published, and each took one sequence number.
        assert!(db.inner.commits.is_empty());
        let last_seq = db.inner.oracle.last_seq();
        assert_eq!(last_seq, first_seq + u64::from(WRITERS * WRITES));
        assert_eq!(db.inner.oracle.last_committed_seq(), last_seq);
        // The write with the highest sequence number wins the shared key.
        let (_, last_shared) = last_writes.into_iter().max().unwrap();
        check(&db, last_shared).await;
        db.close().await.unwrap();

        let db = Db::builder(PATH, object_store)
            .with_settings(settings)
            .build()
            .await
            .unwrap();
        check(&db, last_shared).await;
        db.close().await.unwrap();
    }

    /// A write that has its sequence number and its place in the commit
    /// queue, but whose insert the test runs later.
    struct HeldWrite {
        seq: u64,
        table: Arc<KVTable>,
        prepared: PreparedEntries,
        batch: WriteBatch,
    }

    impl HeldWrite {
        /// Queues a write of `key` as [`DbInner::insert_write`] does, up to
        /// its insert.
        async fn queue(db: &Db, key: &[u8]) -> Self {
            let options = WriteOptions::default();
            let mut batch = WriteBatch::new();
            batch.put(key, b"held");
            let mut prepared = db.inner.prepare_entries(&batch, &options).await.unwrap();
            let mut queue = db.inner.write_queue.lock();
            let seq = db.inner.assign_seq(&options).unwrap();
            let table = db
                .inner
                .queue_inserted_write(&mut queue, seq, &mut prepared)
                .unwrap();
            Self {
                seq,
                table,
                prepared,
                batch,
            }
        }

        /// Inserts the write and publishes it with the writes behind it.
        fn finish(self, db: &Db) {
            db.inner
                .finish_inserted_write(
                    self.seq,
                    &self.table,
                    self.prepared,
                    Committed::Batch(self.batch),
                )
                .unwrap();
        }
    }

    /// A write that is in the memtable is not visible until the write before
    /// it is, and then both are.
    #[tokio::test]
    async fn test_insert_write_waits_for_earlier_writes() {
        use crate::config::ReadOptions;

        let db = open_caller_inserts_db("/tmp/test_insert_write_waits_for_earlier_writes").await;
        let committed = db.inner.oracle.last_committed_seq();
        let options = WriteOptions::default();

        // The first write has its sequence number, but is not inserted yet.
        let first = HeldWrite::queue(&db, b"first").await;
        let first_seq = first.seq;

        let mut batch = WriteBatch::new();
        batch.put(b"second", b"2");
        let second = db.insert_with_options(batch, &options).await.unwrap();
        assert_eq!(second.seqnum(), first_seq + 1);
        assert_eq!(db.inner.oracle.last_committed_seq(), committed);
        assert_eq!(db.get(b"second").await.unwrap(), None);
        let dirty = ReadOptions::default().with_dirty(true);
        let value = db.get_with_options(b"second", &dirty).await.unwrap();
        assert_eq!(value.as_deref(), Some(&b"2"[..]));
        let mut published = Box::pin(db.inner.commits.published(first_seq + 1));
        assert!(published.as_mut().now_or_never().is_none());

        first.finish(&db);
        published.await.unwrap();
        assert_eq!(db.inner.oracle.last_committed_seq(), first_seq + 1);
        for (key, expected) in [(&b"first"[..], &b"held"[..]), (b"second", b"2")] {
            let value = db.get(key).await.unwrap();
            assert_eq!(value.as_deref(), Some(expected));
        }
        db.close().await.unwrap();
    }

    /// While concurrent callers insert their writes, a reader that sees a
    /// write sees all of its entries and every write with a lower sequence
    /// number.
    #[tokio::test(flavor = "multi_thread", worker_threads = 8)]
    async fn test_insert_write_publishes_in_sequence_order() {
        const WRITERS: u32 = 16;
        const WRITES: u32 = 40;
        // Large writes keep inserts in progress for longer, so that a reader
        // is more likely to scan while a write waits for an earlier one.
        const KEYS: u32 = 64;

        let db = Arc::new(
            open_caller_inserts_db("/tmp/test_insert_write_publishes_in_sequence_order").await,
        );
        let first_seq = db.inner.oracle.last_seq();
        let done = Arc::new(AtomicBool::new(false));
        let reader = {
            let db = db.clone();
            let done = done.clone();
            tokio::spawn(async move {
                let mut scans = 0;
                loop {
                    let last_scan = done.load(Ordering::Acquire);
                    // Every key is written once, so each visible write has
                    // `KEYS` entries and the sequence numbers have no gap.
                    let mut seqs = Vec::new();
                    let mut iter = db.scan(..).await.unwrap();
                    while let Some(entry) = iter.next().await.unwrap() {
                        seqs.push(entry.seq);
                    }
                    seqs.sort_unstable();
                    let visible = u64::try_from(seqs.len()).unwrap() / u64::from(KEYS);
                    let expected: Vec<u64> = (first_seq + 1..=first_seq + visible)
                        .flat_map(|seq| std::iter::repeat_n(seq, KEYS as usize))
                        .collect();
                    assert_eq!(seqs, expected);
                    scans += 1;
                    if last_scan {
                        return (scans, visible);
                    }
                }
            })
        };
        // Checks, more often than a scan can, that no write at or below the
        // visible sequence number is still being inserted.
        let checker = {
            let db = db.clone();
            let done = done.clone();
            std::thread::spawn(move || {
                while !done.load(Ordering::Acquire) {
                    let committed = db.inner.oracle.last_committed_seq();
                    if let Some(oldest) = db.inner.commits.oldest_queued_seq() {
                        assert!(oldest > committed, "{oldest} <= {committed}");
                    }
                }
            })
        };
        let writers = (0..WRITERS).map(|writer| {
            let db = db.clone();
            tokio::spawn(async move {
                for write in 0..WRITES {
                    let mut batch = WriteBatch::new();
                    for key in 0..KEYS {
                        batch.put(format!("{writer}/{write}/{key}"), b"value");
                    }
                    db.write(batch).await.unwrap();
                }
            })
        });
        for writer in futures::future::join_all(writers).await {
            writer.unwrap();
        }
        done.store(true, Ordering::Release);
        checker.join().unwrap();
        let (scans, visible) = reader.await.unwrap();
        assert!(scans > 1);
        assert_eq!(visible, u64::from(WRITERS * WRITES));
        db.close().await.unwrap();
    }

    /// A memtable flush that starts while a write has its sequence number
    /// but is not inserted yet waits for the insert, so the flush covers the
    /// write and nothing lands in the frozen memtable afterwards.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_freeze_quiesced_waits_for_inserts_in_progress() {
        use crate::config::{FlushOptions, FlushType};

        let db = Arc::new(
            open_caller_inserts_db("/tmp/test_freeze_quiesced_waits_for_inserts_in_progress").await,
        );
        db.put(b"before", b"0").await.unwrap();
        let held = HeldWrite::queue(&db, b"held").await;
        let held_seq = held.seq;

        let flush = {
            let db = db.clone();
            tokio::spawn(async move {
                db.flush_with_options(FlushOptions {
                    flush_type: FlushType::MemTable,
                })
                .await
            })
        };
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!flush.is_finished());
        assert!(db.inner.state.read().state().imm_memtable.is_empty());

        held.finish(&db);
        flush.await.unwrap().unwrap();
        assert!(db.inner.state.read().memtable().is_empty());
        assert!(db.inner.state.read().state().core().last_l0_seq >= held_seq);
        db.put(b"after", b"1").await.unwrap();
        for (key, expected) in [
            (&b"before"[..], &b"0"[..]),
            (b"held", b"held"),
            (b"after", b"1"),
        ] {
            let value = db.get(key).await.unwrap();
            assert_eq!(value.as_deref(), Some(expected));
        }
        db.close().await.unwrap();
    }

    /// A write whose clock read or entry conversion fails returns before it
    /// takes a sequence number, so it leaves no gap and later writes commit.
    #[tokio::test]
    async fn test_insert_write_prepare_error_leaves_no_gap() {
        use slatedb_common::clock::MockSystemClock;

        let clock = Arc::new(MockSystemClock::with_time(1_000));
        let db = Db::builder(
            "/tmp/test_insert_write_prepare_error_leaves_no_gap",
            Arc::new(InMemory::new()),
        )
        .with_settings(caller_inserts_settings())
        .with_system_clock(clock.clone())
        .build()
        .await
        .unwrap();
        db.put(b"before", b"0").await.unwrap();
        let last_seq = db.inner.oracle.last_seq();

        // No merge operator is set, so the merge has no row entry.
        let mut batch = WriteBatch::new();
        batch.merge(b"merge", b"1");
        db.write(batch).await.unwrap_err();
        // The clock goes back below the last tick.
        clock.set(990);
        db.put(b"clock", b"2").await.unwrap_err();
        clock.set(2_000);

        assert_eq!(db.inner.oracle.last_seq(), last_seq);
        assert!(db.inner.commits.is_empty());
        let handle = db.put(b"after", b"3").await.unwrap();
        assert_eq!(handle.seqnum(), last_seq + 1);
        assert_eq!(db.inner.oracle.last_committed_seq(), last_seq + 1);
        db.close().await.unwrap();
    }

    /// A write whose segment prefix nests with one recorded on the active
    /// memtable is rejected, whichever prefix is longer. It takes no sequence
    /// number, so it leaves no gap and the next write commits.
    #[tokio::test]
    async fn test_insert_write_rejects_nested_segment_prefix() {
        // The extractor gives "abc" for "abc*" keys and "ab" for other "ab*"
        // keys. Each case is (first key, its prefix, nested key, its prefix,
        // next key).
        for (first, first_prefix, nested, nested_prefix, next) in [
            (
                &b"ab-1"[..],
                &b"ab"[..],
                &b"abc-1"[..],
                &b"abc"[..],
                &b"ab-2"[..],
            ),
            (b"abc-1", b"abc", b"ab-1", b"ab", b"abc-2"),
        ] {
            let db = Db::builder(
                "/tmp/test_insert_write_rejects_nested_segment_prefix",
                Arc::new(InMemory::new()),
            )
            .with_settings(caller_inserts_settings())
            .with_segment_extractor(Arc::new(crate::test_utils::NonAntichainTestPrefixExtractor))
            .build()
            .await
            .unwrap();
            db.put(first, b"first").await.unwrap();
            let last_seq = db.inner.oracle.last_seq();

            let mut batch = WriteBatch::new();
            batch.put(nested, b"nested");
            let error = db
                .inner
                .write_with_options(batch, &WriteOptions::default(), None)
                .await
                .unwrap_err();
            assert_invalid_segment_prefix(error, nested_prefix, first_prefix);
            assert_eq!(db.inner.oracle.last_seq(), last_seq);
            assert!(db.inner.commits.is_empty());
            assert_eq!(db.get(nested).await.unwrap(), None);

            let handle = db.put(next, b"next").await.unwrap();
            assert_eq!(handle.seqnum(), last_seq + 1);
            assert_eq!(db.inner.oracle.last_committed_seq(), last_seq + 1);
            for (key, expected) in [(first, &b"first"[..]), (next, b"next")] {
                let value = db.get(key).await.unwrap();
                assert_eq!(value.as_deref(), Some(expected));
            }
            db.close().await.unwrap();
        }
    }

    /// The caller whose write fills the active memtable freezes it, with no
    /// flush asked for. Later writes go to a new table.
    #[tokio::test]
    async fn test_insert_write_freezes_full_memtable() {
        fn frozen_memtables(db: &Db) -> usize {
            db.inner.state.read().state().imm_memtable.len()
        }

        fn newest_frozen_entries(db: &Db) -> usize {
            let guard = db.inner.state.read();
            let imm = guard.state().imm_memtable.front().cloned();
            imm.expect("a memtable is frozen")
                .table()
                .metadata()
                .entry_num
        }

        let settings = crate::config::Settings {
            // About a dozen writes fill a memtable.
            l0_sst_size_bytes: 4 * 1024,
            ..caller_inserts_settings()
        };
        let db = Db::builder(
            "/tmp/test_insert_write_freezes_full_memtable",
            Arc::new(InMemory::new()),
        )
        .with_settings(settings)
        .build()
        .await
        .unwrap();
        let value = [7u8; 256];
        let frozen_before = frozen_memtables(&db);

        // The writer task also freezes a full memtable after it appends to
        // the WAL. This test runs on one thread and nothing in the loop
        // yields, so the writer task does not run until the checks are done.
        let mut writes = 0;
        while frozen_memtables(&db) == frozen_before {
            assert!(writes < 1_000, "no freeze after {writes} writes");
            db.put(format!("key-{writes:04}"), value).await.unwrap();
            writes += 1;
        }
        assert_eq!(frozen_memtables(&db), frozen_before + 1);
        assert_eq!(newest_frozen_entries(&db), writes);
        assert_eq!(active_memtable_entry_num(&db), 0);

        db.put(b"after", value).await.unwrap();
        assert_eq!(frozen_memtables(&db), frozen_before + 1);
        assert_eq!(newest_frozen_entries(&db), writes);
        assert_eq!(active_memtable_entry_num(&db), 1);

        for write in 0..writes {
            let found = db.get(format!("key-{write:04}")).await.unwrap();
            assert_eq!(found.as_deref(), Some(&value[..]));
        }
        assert_eq!(db.get(b"after").await.unwrap().as_deref(), Some(&value[..]));
        db.close().await.unwrap();
    }

    /// A caller that gives up while its write waits to be published does
    /// not block later writes. Neither does a pending write that nobody
    /// waits for.
    #[tokio::test]
    async fn test_applied_dropped_does_not_block_later_writes() {
        let db = Arc::new(
            open_caller_inserts_db("/tmp/test_applied_dropped_does_not_block_later_writes").await,
        );
        let held = HeldWrite::queue(&db, b"held").await;
        let held_seq = held.seq;

        // The write takes its sequence number, inserts its entries, and then
        // waits for the held write. Its caller drops it there.
        let mut dropped = Box::pin(db.put(b"dropped", b"1"));
        assert!(dropped.as_mut().now_or_never().is_none());
        assert_eq!(db.inner.oracle.last_seq(), held_seq + 1);
        drop(dropped);
        let pending = db
            .enqueue_write_with_options(
                {
                    let mut batch = WriteBatch::new();
                    batch.put(b"pending", b"2");
                    batch
                },
                &WriteOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(pending.seqnum(), held_seq + 2);
        drop(pending);
        assert_eq!(db.inner.oracle.last_committed_seq(), held_seq - 1);

        held.finish(&db);
        let handle = db.put(b"after", b"3").await.unwrap();
        assert_eq!(handle.seqnum(), held_seq + 3);
        assert_eq!(db.inner.oracle.last_committed_seq(), held_seq + 3);
        for (key, expected) in [
            (&b"held"[..], &b"held"[..]),
            (b"dropped", b"1"),
            (b"pending", b"2"),
            (b"after", b"3"),
        ] {
            let value = db.get(key).await.unwrap();
            assert_eq!(value.as_deref(), Some(expected));
        }
        db.close().await.unwrap();
    }

    struct EmptyWalIterator;

    #[async_trait]
    impl WalIterator for EmptyWalIterator {
        async fn next(&mut self) -> Result<Option<WalRows>, WalError> {
            Ok(None)
        }
    }

    /// Gives a database a [`RecordingWalWriter`].
    struct RecordingWriterInit {
        appends: Arc<Mutex<Vec<Vec<u64>>>>,
    }

    #[async_trait]
    impl WriterInit for RecordingWriterInit {
        async fn fence_and_init(
            &self,
            manifest: &mut WriterManifest,
        ) -> Result<WriterInitResult, WalError> {
            Ok(WriterInitResult {
                replay_iterator: Box::new(EmptyWalIterator),
                wal_writer: Box::new(RecordingWalWriter {
                    inner: FakeWalWriter::new(manifest.replay_after_wal_id()),
                    appends: self.appends.clone(),
                }),
            })
        }
    }

    /// With concurrent callers, the WAL receives every write once, in
    /// sequence order.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_insert_write_appends_to_wal_in_sequence_order() {
        const WRITERS: u32 = 8;
        const WRITES: u32 = 200;

        let appends = Arc::new(Mutex::new(Vec::new()));
        let db = Arc::new(
            Db::builder(
                "/tmp/test_insert_write_appends_to_wal_in_sequence_order",
                Arc::new(InMemory::new()),
            )
            .with_settings(caller_inserts_settings())
            .with_wal_writer(Box::new(RecordingWriterInit {
                appends: appends.clone(),
            }))
            .build()
            .await
            .unwrap(),
        );
        let first_seq = db.inner.oracle.last_seq();
        let writers = (0..WRITERS).map(|writer| {
            let db = db.clone();
            tokio::spawn(async move {
                for write in 0..WRITES {
                    db.put(format!("{writer}/{write}"), b"value").await.unwrap();
                }
            })
        });
        for writer in futures::future::join_all(writers).await {
            writer.unwrap();
        }
        // The writer task handles the WAL flush after every append before it.
        db.flush().await.unwrap();

        let seqs: Vec<u64> = appends.lock().iter().flatten().copied().collect();
        let expected: Vec<u64> =
            (first_seq + 1..=first_seq + u64::from(WRITERS * WRITES)).collect();
        assert_eq!(seqs, expected);
        // The fake WAL never makes a write durable, so a memtable flush at
        // close would never finish.
        db.close_with_options(CloseOptions::default().with_flush_type(None))
            .await
            .unwrap();
    }

    /// An insert that ends before its write is published leaves a gap that
    /// no later write can pass, so they all fail.
    #[tokio::test]
    async fn test_insert_write_unfinished_insert_fails_later_writes() {
        use fail_parallel::FailPointRegistry;

        let fp_registry = Arc::new(FailPointRegistry::new());
        let db = Db::builder(
            "/tmp/test_insert_write_unfinished_insert_fails_later_writes",
            Arc::new(InMemory::new()),
        )
        .with_settings(caller_inserts_settings())
        .with_fp_registry(fp_registry.clone())
        .build()
        .await
        .unwrap();
        db.put(b"before", b"1").await.unwrap();

        fail_parallel::cfg(fp_registry.clone(), "write-batch-pre-commit", "return").unwrap();
        db.put(b"unfinished", b"2").await.unwrap_err();
        fail_parallel::cfg(fp_registry.clone(), "write-batch-pre-commit", "off").unwrap();

        db.put(b"after", b"3").await.unwrap_err();
        assert_eq!(db.get(b"unfinished").await.unwrap(), None);
        let value = db.get(b"before").await.unwrap();
        assert_eq!(value.as_deref(), Some(&b"1"[..]));
    }

    /// A transaction's commit sees a write that its caller inserted after
    /// the transaction began as a conflict.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_write_in_sequence() {
        use crate::IsolationLevel;

        let db = open_caller_inserts_db("/tmp/test_write_in_sequence").await;
        db.put(b"key", b"v0").await.unwrap();

        let txn = db.begin(IsolationLevel::Snapshot).unwrap();
        txn.put(b"key", b"txn").unwrap();
        db.put(b"key", b"direct").await.unwrap();
        let error = txn.commit().await.unwrap_err();
        assert_eq!(error.kind(), crate::ErrorKind::Transaction);
        let value = db.get(b"key").await.unwrap();
        assert_eq!(value.as_deref(), Some(&b"direct"[..]));
        // The rejected commit took no sequence number.
        let last_seq = db.inner.oracle.last_seq();
        assert_eq!(db.inner.oracle.last_committed_seq(), last_seq);

        let txn = db.begin(IsolationLevel::Snapshot).unwrap();
        txn.put(b"key", b"txn").unwrap();
        db.put(b"other", b"direct").await.unwrap();
        let handle = txn.commit().await.unwrap().unwrap();
        assert_eq!(handle.seqnum(), last_seq + 2);
        assert_eq!(db.inner.oracle.last_committed_seq(), last_seq + 2);
        let value = db.get(b"key").await.unwrap();
        assert_eq!(value.as_deref(), Some(&b"txn"[..]));
        db.close().await.unwrap();
    }

    /// When callers insert their own writes, a failed WAL append fails the
    /// writer. The write's caller already has its result.
    #[tokio::test]
    async fn test_handle_wal_append_error() {
        let db = open_caller_inserts_db("/tmp/test_handle_wal_append_error").await;
        let wal_writer = Box::new(FailingWalWriter::new(FailingWalOperation::Append));
        let mut handler = WriteBatchEventHandler::new(db.inner.clone(), Some(wal_writer), 1);

        let entries = vec![RowEntry::new_value(b"key", b"value", 1)];
        let error = handler
            .handle(BatchWriterMessage::WalAppend { entries })
            .await
            .unwrap_err();
        assert!(matches!(error, SlateDBError::Fenced));
        db.close().await.unwrap();
    }

    /// Consecutive WAL appends reach the WAL as one append. A message of
    /// another kind ends the run.
    #[tokio::test]
    async fn test_handle_batch_joins_wal_appends() {
        let db = open_caller_inserts_db("/tmp/test_handle_batch_joins_wal_appends").await;
        let appends = Arc::new(Mutex::new(Vec::new()));
        let wal_writer = Box::new(RecordingWalWriter {
            inner: FakeWalWriter::new(7),
            appends: appends.clone(),
        });
        let mut handler = WriteBatchEventHandler::new(db.inner.clone(), Some(wal_writer), 1);

        let append = |seq| BatchWriterMessage::WalAppend {
            entries: vec![RowEntry::new_value(b"key", b"value", seq)],
        };
        let (done, done_rx) = oneshot::channel();
        handler
            .handle_batch(vec![
                append(1),
                append(2),
                BatchWriterMessage::CutWal { seq: 2, done },
                append(3),
            ])
            .await
            .unwrap();
        done_rx.await.unwrap().unwrap();
        assert_eq!(*appends.lock(), vec![vec![1, 2], vec![3]]);
        db.close().await.unwrap();
    }

    /// A WAL cut flushes the WAL and returns the cursor for the sequence
    /// number it was queued with.
    #[tokio::test]
    async fn test_handle_cut_wal() {
        let db = open_caller_inserts_db("/tmp/test_handle_cut_wal").await;
        let wal_writer = Box::new(FakeWalWriter::new(7));
        let mut handler = WriteBatchEventHandler::new(db.inner.clone(), Some(wal_writer), 1);

        let (done, done_rx) = oneshot::channel();
        handler
            .handle(BatchWriterMessage::CutWal { seq: 42, done })
            .await
            .unwrap();
        let cursor = done_rx.await.unwrap().unwrap();
        assert_eq!(
            cursor,
            CheckpointCursor {
                seq: 42,
                wal_file: Some(7),
            }
        );
        db.close().await.unwrap();
    }

    /// The cursor of a forced flush covers every write so far, and the flush
    /// freezes the memtable when asked to.
    #[tokio::test]
    async fn test_force_batch_writer_flush_with_caller_inserts() {
        let db = open_caller_inserts_db("/tmp/test_force_batch_writer_flush_caller").await;
        db.put(b"k1", b"v1").await.unwrap();
        let seq = db.put(b"k2", b"v2").await.unwrap().seqnum();

        let cursor = db.inner.force_batch_writer_flush(false).await.unwrap();
        assert_eq!(cursor.seq, seq);
        assert!(!db.inner.state.read().memtable().is_empty());
        let first_wal_file = cursor.wal_file.expect("the WAL is enabled");

        db.put(b"k3", b"v3").await.unwrap();
        let cursor = db.inner.force_batch_writer_flush(true).await.unwrap();
        assert_eq!(cursor.seq, seq + 1);
        assert!(cursor.wal_file.expect("the WAL is enabled") > first_wal_file);
        assert!(db.inner.state.read().memtable().is_empty());
        db.close().await.unwrap();
    }
}
