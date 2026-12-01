use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use super::{
    BACKGROUND_NAME, COMPACTION_RETRY, Journal, MAGIC, WAL_NAME, checkpoint_frame, invalid,
    remove_unpublished, scan, write_frame,
};

pub(super) const MAX_PUBLISH_TAIL: u64 = 256 * 1024;

pub(super) struct Pending {
    cursor: Arc<Cursor>,
    worker: JoinHandle<io::Result<Prepared>>,
}

struct Cursor {
    durable: AtomicU64,
    cancelled: AtomicBool,
}

struct Prepared {
    source: File,
    replacement: File,
    through: u64,
    bytes: u64,
    image_bytes: u64,
}

impl Pending {
    fn start(
        cursor: Arc<Cursor>,
        prepare: impl FnOnce(&Cursor) -> io::Result<Prepared> + Send + 'static,
    ) -> io::Result<Self> {
        let progress = cursor.clone();
        let worker = thread::Builder::new()
            .name("plait-wal-checkpoint".into())
            .spawn(move || {
                let mut candidate = prepare(&progress)?;
                if progress.cancelled.load(Ordering::Acquire) {
                    return Err(io::Error::other("replica checkpoint cancelled"));
                }
                candidate.copy_through(progress.durable.load(Ordering::Acquire))?;
                candidate.replacement.sync_all()?;
                Ok(candidate)
            })?;
        Ok(Self { cursor, worker })
    }

    pub(super) fn advance(&self, bytes: u64) {
        self.cursor.durable.store(bytes, Ordering::Release);
    }

    pub(super) fn is_finished(&self) -> bool {
        self.worker.is_finished()
    }
}

impl Prepared {
    fn copy_through(&mut self, end: u64) -> io::Result<()> {
        let tail = end
            .checked_sub(self.through)
            .ok_or_else(|| invalid("checkpoint is ahead of its journal"))?;
        if tail > 0 {
            self.source.seek(SeekFrom::Start(self.through))?;
            let copied = io::copy(&mut (&self.source).take(tail), &mut self.replacement)?;
            if copied != tail {
                return Err(invalid(
                    "checkpoint tail is shorter than its durable length",
                ));
            }
            self.through = end;
            self.bytes += copied;
        }
        Ok(())
    }
}

impl Journal {
    pub(super) fn start_compaction(&mut self) -> io::Result<()> {
        debug_assert!(self.compaction.is_none());
        // Open separate descriptors before spawning. A superseding handoff
        // can unlink the staged file while the worker owns its old inode.
        let source = File::open(self.dir.join(WAL_NAME))?;
        let mut replacement = OpenOptions::new()
            .read(true)
            .append(true)
            .create_new(true)
            .open(self.dir.join(BACKGROUND_NAME))?;
        let cut = self.bytes;
        let id = self.id;
        let cursor = Arc::new(Cursor {
            durable: AtomicU64::new(cut),
            cancelled: AtomicBool::new(false),
        });
        self.compaction = Some(Pending::start(cursor, move |progress| {
            let (saved, offset, _) = scan(&source, id, cut, || {
                progress.cancelled.load(Ordering::Acquire)
            })?;
            if offset != cut {
                return Err(invalid("checkpoint cut does not end at a complete frame"));
            }
            if progress.cancelled.load(Ordering::Acquire) {
                return Err(io::Error::other("replica checkpoint cancelled"));
            }
            replacement.write_all(MAGIC)?;
            let size =
                MAGIC.len() as u64 + write_frame(&mut replacement, &checkpoint_frame(saved))?;
            Ok(Prepared {
                source,
                replacement,
                through: cut,
                bytes: size,
                image_bytes: size,
            })
        })?);
        Ok(())
    }

    pub(super) fn poll_compaction(&mut self) -> io::Result<()> {
        if !self.compaction.as_ref().is_some_and(Pending::is_finished) {
            return Ok(());
        }
        let Pending { cursor, worker } = self.compaction.take().expect("finished checkpoint");
        let mut prepared = match worker
            .join()
            .unwrap_or_else(|_| Err(io::Error::other("checkpoint worker panicked")))
        {
            Ok(prepared) => prepared,
            Err(error) => {
                self.defer_compaction(error);
                return Ok(());
            }
        };
        let lag = self
            .bytes
            .checked_sub(prepared.through)
            .ok_or_else(|| invalid("checkpoint is ahead of its journal"))?;
        if lag > MAX_PUBLISH_TAIL {
            match Pending::start(cursor, |_| Ok(prepared)) {
                Ok(pending) => self.compaction = Some(pending),
                Err(error) => self.defer_compaction(error),
            }
            return Ok(());
        }
        if lag > 0
            && let Err(error) = prepared
                .copy_through(self.bytes)
                .and_then(|_| prepared.replacement.sync_all())
        {
            self.defer_compaction(error);
            return Ok(());
        }
        if let Err(error) = std::fs::rename(self.dir.join(BACKGROUND_NAME), self.dir.join(WAL_NAME))
        {
            self.defer_compaction(error);
            return Ok(());
        }
        let adopted =
            self.adopt_checkpoint(prepared.replacement, prepared.bytes, prepared.image_bytes);
        // The source keeps the old inode alive during the rename and directory
        // sync. Releasing its final reference can free a large file.
        let _ = thread::Builder::new()
            .name("plait-wal-reclaim".into())
            .spawn(move || drop(prepared.source));
        adopted
    }

    pub(super) fn cancel_compaction(&mut self) {
        if let Some(pending) = self.compaction.take() {
            pending.cursor.cancelled.store(true, Ordering::Release);
            self.remove_background_file();
        }
    }

    pub(super) fn defer_compaction(&mut self, error: io::Error) {
        eprintln!("plait: replica checkpoint deferred: {error}");
        self.remove_background_file();
        self.retry_compaction_at = Some(Instant::now() + COMPACTION_RETRY);
    }

    fn remove_background_file(&self) {
        if let Err(error) = remove_unpublished(&self.dir.join(BACKGROUND_NAME)) {
            eprintln!("plait: cannot remove unpublished replica checkpoint: {error}");
        }
    }
}
