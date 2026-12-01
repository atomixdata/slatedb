//! A small asynchronous local filesystem abstraction.
//!
//! Components that do their local I/O through [`Vfs`] can swap in other
//! implementations (io_uring, simulation). [`StdVfs`] is backed by the
//! standard filesystem.

use std::fmt::Debug;
use std::fs::TryLockError;
use std::io::{self, IoSlice, Write};
use std::ops::Range;
use std::path::Path;

use crate::file_handle_cache::{read_exact_at_offset, FileHandleCache};
use async_trait::async_trait;
use bytes::Bytes;

/// Reads as much of `buf` at `offset` as the page cache holds, and returns the
/// number of bytes read.
///
/// This call does not wait for the disk. `preadv2` with `RWF_NOWAIT` copies only
/// resident pages and stops at the first page that needs a disk read. The caller
/// reads the remainder on the blocking pool. A read past the end of the file
/// also stops here, and the caller reports that error.
#[cfg(target_os = "linux")]
fn read_cached_at(file: &std::fs::File, buf: &mut [u8], offset: u64) -> usize {
    use std::os::unix::io::AsRawFd;
    let mut filled = 0;
    while filled < buf.len() {
        let rest = &mut buf[filled..];
        let Ok(at) = libc::off_t::try_from(offset + filled as u64) else {
            break;
        };
        let iov = libc::iovec {
            iov_base: rest.as_mut_ptr().cast(),
            iov_len: rest.len(),
        };
        // SAFETY: `iov` describes `rest`, which outlives the call. `preadv2`
        // writes at most `rest.len()` bytes into it.
        let read = unsafe { libc::preadv2(file.as_raw_fd(), &iov, 1, at, libc::RWF_NOWAIT) };
        match usize::try_from(read) {
            Ok(0) => break,
            Ok(read) => filled += read,
            Err(_) if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted => {}
            // `EAGAIN` when the next page is not resident, or another error.
            Err(_) => break,
        }
    }
    filled
}

/// Other platforms have no `RWF_NOWAIT`, so the blocking pool does all reads.
#[cfg(not(target_os = "linux"))]
fn read_cached_at(_file: &std::fs::File, _buf: &mut [u8], _offset: u64) -> usize {
    0
}

/// A regular file in a [`Vfs::list`] result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VfsEntry {
    /// The file name, without its directory.
    pub name: String,
    /// The file size in bytes.
    pub size: u64,
}

/// Asynchronous local filesystem operations.
///
/// A `Vfs` doesn't cache, evict, or know about object stores. It only moves
/// bytes to and from local files.
#[async_trait]
pub trait Vfs: Debug + Send + Sync + 'static {
    /// Creates `path` and any missing parent directories.
    async fn create_dir_all(&self, path: &Path) -> io::Result<()>;

    /// Takes an exclusive lock on `path`, creating the file if it doesn't
    /// exist. The lock is held until the returned guard is dropped, and must
    /// be released if the process dies. Fails with
    /// [`io::ErrorKind::WouldBlock`] if someone else holds it. The file is left
    /// in place when the lock is released.
    async fn lock(&self, path: &Path) -> io::Result<Box<dyn VfsLock>>;

    /// Lists the regular files directly in `dir`. Subdirectories and names
    /// that aren't valid UTF-8 are skipped.
    async fn list(&self, dir: &Path) -> io::Result<Vec<VfsEntry>>;

    /// Reads `range` from `path`. Fails with [`io::ErrorKind::UnexpectedEof`]
    /// if the file ends before `range.end`.
    async fn read_range(&self, path: &Path, range: Range<u64>) -> io::Result<Bytes>;

    /// Reads all of `path`.
    async fn read(&self, path: &Path) -> io::Result<Bytes>;

    /// Creates a new file at `path` and returns a writer for it. Fails with
    /// [`io::ErrorKind::AlreadyExists`] if `path` exists.
    async fn create(&self, path: &Path) -> io::Result<Box<dyn VfsWriter>>;

    /// Renames `from` to `to`, atomically replacing `to` if it exists.
    async fn rename(&self, from: &Path, to: &Path) -> io::Result<()>;

    /// Removes the file at `path`. Fails with [`io::ErrorKind::NotFound`] if it
    /// doesn't exist.
    async fn remove(&self, path: &Path) -> io::Result<()>;

    /// Prepares `path` for reads that are likely to come soon. Returns `false`
    /// if the VFS takes no more files to warm, so the caller can stop.
    /// Implementations that don't need a warmup return `Ok(false)`.
    async fn warm(&self, path: &Path) -> io::Result<bool>;
}

/// Writes a file created by [`Vfs::create`], in order.
#[async_trait]
pub trait VfsWriter: Debug + Send {
    /// Appends `bytes` to the file.
    async fn write(&mut self, bytes: Bytes) -> io::Result<()>;

    /// Appends `chunks` to the file, in order. The default calls
    /// [`write`](Self::write) once per chunk. Implementations can override it
    /// to write many chunks with fewer system calls.
    async fn write_chunks(&mut self, chunks: Vec<Bytes>) -> io::Result<()> {
        for chunk in chunks {
            self.write(chunk).await?;
        }
        Ok(())
    }

    /// Flushes buffered writes and waits for pending writes to complete.
    /// Call this once, after the last write.
    /// This does not guarantee that the contents survive a machine crash.
    async fn finish(&mut self) -> io::Result<()>;
}

/// An exclusive lock taken by [`Vfs::lock`]. Dropping it releases the lock.
pub trait VfsLock: Debug + Send + Sync {}

/// A [`Vfs`] backed by the standard filesystem.
///
/// Range reads reuse open files and run in one blocking task per read.
/// Clones share the cache of open files.
/// The cache retains at most 1,000 open files by default.
/// Each write runs in one blocking task and returns after the data is in the
/// file, without syncing it to disk.
#[derive(Debug, Clone)]
pub struct StdVfs {
    file_handle_cache: FileHandleCache,
}

impl Default for StdVfs {
    fn default() -> Self {
        Self {
            file_handle_cache: FileHandleCache::new(1000),
        }
    }
}

impl StdVfs {
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the maximum number of open files retained by the cache.
    ///
    /// # Panics
    ///
    /// Panics if `max_open_file_handles` is zero.
    pub fn with_max_open_file_handles(mut self, max_open_file_handles: usize) -> Self {
        self.file_handle_cache = FileHandleCache::new(max_open_file_handles);
        self
    }

    /// [`Vfs::read_range`] without the boxed future of the trait method, for
    /// callers that hold a `StdVfs`.
    ///
    /// On Linux, a file that is already open is read on the calling thread with
    /// `preadv2(RWF_NOWAIT)`, which copies only pages in the page cache. The
    /// rest of the range, and every read of a file that is not open, runs on the
    /// blocking pool. A blocking pool round trip costs a lock and a thread wakeup
    /// per read.
    pub async fn read_range_direct(&self, path: &Path, range: Range<u64>) -> io::Result<Bytes> {
        let len = usize::try_from(range.end.saturating_sub(range.start))
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "range is too large"))?;
        let mut started = None;
        if let Some(handle) = self.file_handle_cache.get(path) {
            let mut buf = vec![0; len];
            let filled = read_cached_at(&handle, &mut buf, range.start);
            if filled == len {
                return Ok(Bytes::from(buf));
            }
            started = Some(PartialRead {
                handle,
                buf,
                filled,
            });
        }
        let path = path.to_path_buf();
        let file_handle_cache = self.file_handle_cache.clone();
        #[allow(clippy::disallowed_methods)]
        tokio::task::spawn_blocking(move || {
            let started = match started {
                Some(started) => started,
                None => PartialRead {
                    handle: file_handle_cache.try_get_or_open(&path)?,
                    buf: vec![0; len],
                    filled: 0,
                },
            };
            started.finish(range.start)
        })
        .await?
    }
}

/// A range read whose first `filled` bytes are already in `buf`.
struct PartialRead {
    handle: std::sync::Arc<std::fs::File>,
    buf: Vec<u8>,
    filled: usize,
}

impl PartialRead {
    /// Reads the rest of the range, which starts at `offset`, with blocking
    /// reads.
    fn finish(mut self, offset: u64) -> io::Result<Bytes> {
        read_exact_at_offset(
            &self.handle,
            &mut self.buf[self.filled..],
            offset + self.filled as u64,
        )?;
        Ok(Bytes::from(self.buf))
    }
}

#[async_trait]
impl Vfs for StdVfs {
    async fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        tokio::fs::create_dir_all(path).await
    }

    async fn lock(&self, path: &Path) -> io::Result<Box<dyn VfsLock>> {
        let file = tokio::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .await?
            .into_std()
            .await;
        match file.try_lock() {
            Ok(()) => Ok(Box::new(StdVfsLock { _file: file })),
            Err(TryLockError::WouldBlock) => Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                format!("`{}` is locked by another process", path.display()),
            )),
            Err(TryLockError::Error(err)) => Err(err),
        }
    }

    async fn list(&self, dir: &Path) -> io::Result<Vec<VfsEntry>> {
        let mut entries = Vec::new();
        let mut read_dir = tokio::fs::read_dir(dir).await?;
        while let Some(entry) = read_dir.next_entry().await? {
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            let metadata = match entry.metadata().await {
                Ok(metadata) => metadata,
                // Removed between read_dir and metadata.
                Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
                Err(err) => return Err(err),
            };
            if metadata.is_file() {
                entries.push(VfsEntry {
                    name,
                    size: metadata.len(),
                });
            }
        }
        Ok(entries)
    }

    async fn read_range(&self, path: &Path, range: Range<u64>) -> io::Result<Bytes> {
        self.read_range_direct(path, range).await
    }

    async fn read(&self, path: &Path) -> io::Result<Bytes> {
        tokio::fs::read(path).await.map(Bytes::from)
    }

    async fn create(&self, path: &Path) -> io::Result<Box<dyn VfsWriter>> {
        let file = tokio::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .await?
            .into_std()
            .await;
        Ok(Box::new(StdVfsWriter { file: Some(file) }))
    }

    async fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        let from = from.to_path_buf();
        let to = to.to_path_buf();
        let file_handle_cache = self.file_handle_cache.clone();
        #[allow(clippy::disallowed_methods)]
        tokio::task::spawn_blocking(move || {
            std::fs::rename(&from, &to)?;
            // Keep invalidation in this task so cancellation cannot skip it.
            file_handle_cache.invalidate(&from);
            file_handle_cache.invalidate(&to);
            Ok(())
        })
        .await?
    }

    async fn remove(&self, path: &Path) -> io::Result<()> {
        let path = path.to_path_buf();
        let file_handle_cache = self.file_handle_cache.clone();
        #[allow(clippy::disallowed_methods)]
        tokio::task::spawn_blocking(move || {
            let result = std::fs::remove_file(&path);
            file_handle_cache.invalidate(&path);
            result
        })
        .await?
    }

    async fn warm(&self, path: &Path) -> io::Result<bool> {
        // A full cache would evict a handle that a read opened.
        if self.file_handle_cache.len() >= self.file_handle_cache.capacity() {
            return Ok(false);
        }
        let path = path.to_path_buf();
        let file_handle_cache = self.file_handle_cache.clone();
        // `try_get_or_open` calls `open`, which blocks the thread. Run it on
        // the blocking pool so that it does not stop the other tasks on this
        // worker.
        #[allow(clippy::disallowed_methods)]
        tokio::task::spawn_blocking(move || match file_handle_cache.try_get_or_open(&path) {
            Ok(_) => Ok(true),
            // The file can be removed after the caller chose to warm it. Then
            // no read comes for it, so there is nothing to prepare.
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(true),
            Err(err) => Err(err),
        })
        .await?
    }
}

#[derive(Debug)]
struct StdVfsLock {
    // The OS releases the lock when the file is closed.
    _file: std::fs::File,
}

impl VfsLock for StdVfsLock {}

#[derive(Debug)]
struct StdVfsWriter {
    /// `None` after a write is cancelled. The cancelled write can still run.
    file: Option<std::fs::File>,
}

fn cancelled() -> io::Error {
    io::Error::other("an earlier write to this file was cancelled")
}

#[async_trait]
impl VfsWriter for StdVfsWriter {
    async fn write(&mut self, bytes: Bytes) -> io::Result<()> {
        self.write_chunks(vec![bytes]).await
    }

    async fn write_chunks(&mut self, chunks: Vec<Bytes>) -> io::Result<()> {
        let mut file = self.file.take().ok_or_else(cancelled)?;
        #[allow(clippy::disallowed_methods)]
        let (file, result) = tokio::task::spawn_blocking(move || {
            let result = write_all_vectored(&mut file, &chunks);
            (file, result)
        })
        .await?;
        self.file = Some(file);
        result
    }

    async fn finish(&mut self) -> io::Result<()> {
        // Each write is complete when it returns, so nothing is buffered.
        match self.file {
            Some(_) => Ok(()),
            None => Err(cancelled()),
        }
    }
}

/// Writes all of `chunks` to `file`, with many chunks per system call.
fn write_all_vectored(file: &mut std::fs::File, chunks: &[Bytes]) -> io::Result<()> {
    let mut slices: Vec<IoSlice<'_>> = chunks.iter().map(|chunk| IoSlice::new(chunk)).collect();
    let mut slices = slices.as_mut_slice();
    // Skip leading empty chunks, so that a write of zero bytes is an error.
    IoSlice::advance_slices(&mut slices, 0);
    while !slices.is_empty() {
        // `write_vectored` takes at most `IOV_MAX` slices per call.
        match file.write_vectored(slices) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(n) => IoSlice::advance_slices(&mut slices, n),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn should_write_read_and_list_files() {
        let dir = tempfile::tempdir().unwrap();
        let vfs = StdVfs::new();
        let path = dir.path().join("a");

        let mut writer = vfs.create(&path).await.unwrap();
        writer.write(Bytes::from_static(b"hello ")).await.unwrap();
        writer.write(Bytes::from_static(b"world")).await.unwrap();
        writer.finish().await.unwrap();

        assert_eq!(vfs.read(&path).await.unwrap(), "hello world");
        assert_eq!(vfs.read_range(&path, 6..11).await.unwrap(), "world");
        let err = vfs.read_range(&path, 6..12).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);

        vfs.create_dir_all(&dir.path().join("sub")).await.unwrap();
        assert_eq!(
            vfs.list(dir.path()).await.unwrap(),
            vec![VfsEntry {
                name: "a".to_string(),
                size: 11
            }]
        );
    }

    #[tokio::test]
    async fn should_warm_files_until_the_handle_cache_is_full() {
        let dir = tempfile::tempdir().unwrap();
        let vfs = StdVfs::new().with_max_open_file_handles(2);
        let paths = ["a", "b", "c"].map(|name| {
            let path = dir.path().join(name);
            std::fs::write(&path, name).unwrap();
            path
        });
        assert!(vfs.warm(&dir.path().join("missing")).await.unwrap());
        assert!(vfs.warm(&paths[0]).await.unwrap());
        assert!(vfs.warm(&paths[1]).await.unwrap());
        assert!(!vfs.warm(&paths[2]).await.unwrap());
        assert_eq!(vfs.file_handle_cache.len(), 2);
        assert_eq!(vfs.read_range(&paths[2], 0..1).await.unwrap(), "c");
    }

    #[tokio::test]
    async fn should_write_chunks_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let vfs = StdVfs::new();
        let path = dir.path().join("a");
        // More chunks than one `writev` call takes, with some empty ones.
        let chunks: Vec<Bytes> = (0..3000u32)
            .map(|i| match i % 7 {
                0 => Bytes::new(),
                _ => Bytes::from(i.to_le_bytes().to_vec()),
            })
            .collect();

        let mut writer = vfs.create(&path).await.unwrap();
        writer.write_chunks(chunks.clone()).await.unwrap();
        writer.write(Bytes::from_static(b"end")).await.unwrap();
        writer.finish().await.unwrap();

        let mut expected = chunks.concat();
        expected.extend_from_slice(b"end");
        assert_eq!(vfs.read(&path).await.unwrap(), expected);
    }

    #[tokio::test]
    async fn should_not_create_over_existing_file() {
        let dir = tempfile::tempdir().unwrap();
        let vfs = StdVfs::new();
        let path = dir.path().join("a");
        vfs.create(&path).await.unwrap();
        let err = vfs.create(&path).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
    }

    #[tokio::test]
    async fn should_rename_over_and_remove_files() {
        let dir = tempfile::tempdir().unwrap();
        let vfs = StdVfs::new();
        let (a, b) = (dir.path().join("a"), dir.path().join("b"));
        for (path, contents) in [(&a, "new"), (&b, "old")] {
            let mut writer = vfs.create(path).await.unwrap();
            writer.write(Bytes::from(contents)).await.unwrap();
            writer.finish().await.unwrap();
        }

        // Keep the old file linked so the cache needs explicit invalidation.
        std::fs::hard_link(&b, dir.path().join("old-link")).unwrap();
        assert_eq!(vfs.read_range(&a, 0..3).await.unwrap(), "new");
        assert_eq!(vfs.read_range(&b, 0..3).await.unwrap(), "old");
        let reader = vfs.clone();

        vfs.rename(&a, &b).await.unwrap();
        assert_eq!(reader.read_range(&b, 0..3).await.unwrap(), "new");
        let err = reader.read_range(&a, 0..3).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);

        let mut writer = vfs.create(&a).await.unwrap();
        writer.write(Bytes::from_static(b"fresh")).await.unwrap();
        writer.finish().await.unwrap();
        assert_eq!(reader.read_range(&a, 0..5).await.unwrap(), "fresh");

        std::fs::hard_link(&b, dir.path().join("new-link")).unwrap();
        vfs.remove(&b).await.unwrap();
        let err = reader.read_range(&b, 0..3).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        let err = vfs.remove(&b).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
    }

    #[tokio::test]
    async fn should_read_ranges_concurrently_through_shared_cache() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("file");
        std::fs::write(&path, b"0123456789").unwrap();
        let vfs = StdVfs::new().with_max_open_file_handles(2);
        let mut tasks = tokio::task::JoinSet::new();
        for offset in 0..10 {
            let vfs = vfs.clone();
            let path = path.clone();
            tasks.spawn(async move {
                for _ in 0..100 {
                    let bytes = vfs.read_range(&path, offset..offset + 1).await.unwrap();
                    assert_eq!(bytes[0], b'0' + offset as u8);
                }
            });
        }
        while let Some(result) = tasks.join_next().await {
            result.unwrap();
        }
        assert_eq!(vfs.file_handle_cache.len(), 1);

        assert!(vfs.read_range(&path, 10..10).await.unwrap().is_empty());
        let err = vfs.read_range(&path, 9..11).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[tokio::test]
    async fn should_read_open_file_in_place_and_report_short_read() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("file");
        std::fs::write(&path, b"0123456789").unwrap();
        let vfs = StdVfs::new();

        // The first read opens the file. Later reads find it open.
        assert_eq!(&vfs.read_range(&path, 0..4).await.unwrap()[..], b"0123");
        assert_eq!(vfs.file_handle_cache.len(), 1);
        assert_eq!(&vfs.read_range(&path, 2..6).await.unwrap()[..], b"2345");
        assert_eq!(
            &vfs.read_range(&path, 0..10).await.unwrap()[..],
            b"0123456789"
        );

        // A read past the end fails on an open file, as on a file that is not open.
        let err = vfs.read_range(&path, 8..12).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
        let err = vfs.read_range(&path, 20..21).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn should_finish_a_partial_read_from_where_it_stopped() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("file");
        std::fs::write(&path, b"0123456789").unwrap();
        let handle = std::sync::Arc::new(std::fs::File::open(&path).unwrap());

        // The first 3 bytes stand for an inline read. The blocking read keeps them.
        let mut buf = vec![0; 8];
        buf[..3].copy_from_slice(b"xyz");
        let read = PartialRead {
            handle,
            buf,
            filled: 3,
        };
        assert_eq!(&read.finish(1).unwrap()[..], b"xyz45678");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn should_read_resident_pages_inline() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("file");
        std::fs::write(&path, b"0123456789").unwrap();
        let file = std::fs::File::open(&path).unwrap();

        // A file just written is in the page cache.
        let mut buf = vec![0; 6];
        assert_eq!(read_cached_at(&file, &mut buf, 2), 6);
        assert_eq!(&buf, b"234567");

        // A read past the end stops at the end.
        let mut buf = vec![0; 6];
        assert_eq!(read_cached_at(&file, &mut buf, 8), 2);
        assert_eq!(read_cached_at(&file, &mut buf, 20), 0);
    }

    #[tokio::test]
    async fn should_hold_lock_until_dropped() {
        let dir = tempfile::tempdir().unwrap();
        let vfs = StdVfs::new();
        let path = dir.path().join("LOCK");

        let lock = vfs.lock(&path).await.unwrap();
        let err = vfs.lock(&path).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::WouldBlock);

        drop(lock);
        vfs.lock(&path).await.unwrap();
        assert!(path.exists());
    }
}
