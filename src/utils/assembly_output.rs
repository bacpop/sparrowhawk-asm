//! Stage a complete accepted rung before replacing any previously completed outputs.

use crate::{
    pipeline::{BuildOpts, LadderOutput},
    preprocessing::read_store::PackedSeqs,
    AssemblyError, DbgGraph,
};
use std::{
    fs,
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

pub(crate) struct AssemblyFiles {
    dir: PathBuf,
    prefix: String,
    graphs: bool,
    min_length: usize,
    intermediate: bool,
}

impl AssemblyFiles {
    pub(crate) fn new(opts: &BuildOpts<'_>, graphs: bool) -> Self {
        Self {
            dir: PathBuf::from(opts.output_dir),
            prefix: opts.output_prefix.into(),
            graphs,
            min_length: opts.min_contig_length,
            intermediate: opts.keep_intermediate_contigs,
        }
    }

    fn save(
        &self,
        k: usize,
        multik: bool,
        last: bool,
        contigs: &PackedSeqs,
        graph: Option<&DbgGraph>,
    ) -> io::Result<()> {
        let mut batch = OutputBatch::new(&self.dir)?;
        if let Some(graph) = graph {
            for (extension, render) in [
                ("dot", DbgGraph::get_dot_string as fn(&DbgGraph) -> String),
                ("gfa", DbgGraph::get_gfa_string),
                ("gfa2", DbgGraph::get_gfa2_string),
            ] {
                let text = render(graph);
                if multik {
                    batch.stage(
                        self.dir
                            .join(format!("{}_k{k}_graph.{extension}", self.prefix)),
                        |out| out.write_all(text.as_bytes()),
                    )?;
                }
                batch.stage(
                    self.dir.join(format!("{}_graph.{extension}", self.prefix)),
                    |out| out.write_all(text.as_bytes()),
                )?;
            }
        }
        batch.stage(
            self.dir.join(format!("{}_contigs.fasta", self.prefix)),
            |out| contigs.write_fasta(self.min_length, out).map(|_| ()),
        )?;
        if multik && !last && self.intermediate {
            batch.stage(
                self.dir.join(format!("{}_k{k}_contigs.fasta", self.prefix)),
                |out| contigs.write_fasta(self.min_length, out).map(|_| ()),
            )?;
        }
        batch.commit()?;
        let omitted = contigs
            .iter()
            .filter(|seq| seq.len() < self.min_length)
            .count();
        log::info!(
            "k={k}: omitted {omitted} contigs shorter than {} nt from FASTA output",
            self.min_length
        );
        Ok(())
    }
}

impl LadderOutput for AssemblyFiles {
    fn needs_graph(&self) -> bool {
        self.graphs
    }
    fn accepted(
        &mut self,
        k: usize,
        multik: bool,
        last: bool,
        contigs: &PackedSeqs,
        graph: Option<DbgGraph>,
    ) -> Result<(), AssemblyError> {
        self.save(k, multik, last, contigs, graph.as_ref())
            .map_err(AssemblyError::Output)
    }
}

struct Entry {
    destination: PathBuf,
    staged: PathBuf,
    backup: Option<PathBuf>,
    published: bool,
}

/// Files are staged on the destination filesystem. Recoverable publication failures restore
/// the previous set. This is not a crash-durable, atomic multi-file filesystem transaction.
struct OutputBatch {
    scratch: PathBuf,
    entries: Vec<Entry>,
    preserve_backups: bool,
}

fn file_error(path: &Path, operation: &str, error: io::Error) -> io::Error {
    io::Error::new(
        error.kind(),
        format!("{operation} {}: {error}", path.display()),
    )
}

impl OutputBatch {
    fn new(dir: &Path) -> io::Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let scratch = dir.join(format!(
                ".sparrowhawk-output-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&scratch) {
                Ok(()) => {
                    return Ok(Self {
                        scratch,
                        entries: Vec::new(),
                        preserve_backups: false,
                    })
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(file_error(&scratch, "create staging directory", error)),
            }
        }
    }

    fn stage(
        &mut self,
        destination: PathBuf,
        write: impl FnOnce(&mut BufWriter<fs::File>) -> io::Result<()>,
    ) -> io::Result<()> {
        let staged = self.scratch.join(format!("new-{}", self.entries.len()));
        let result = (|| {
            let mut out = BufWriter::new(fs::File::create(&staged)?);
            write(&mut out)?;
            // Drop would ignore buffered write failures.
            out.flush()
        })();
        result.map_err(|error| file_error(&destination, "write", error))?;
        self.entries.push(Entry {
            destination,
            staged,
            backup: None,
            published: false,
        });
        Ok(())
    }

    fn commit(mut self) -> io::Result<()> {
        // Reject directories before moving any files, including when an existing output
        // is replaced by a directory between runs. Never recursively replace user paths.
        for entry in &self.entries {
            match fs::symlink_metadata(&entry.destination) {
                Ok(meta) if meta.is_dir() => {
                    return Err(io::Error::other(format!(
                        "cannot replace output directory {}",
                        entry.destination.display()
                    )))
                }
                Ok(_) => (),
                Err(error) if error.kind() == io::ErrorKind::NotFound => (),
                Err(error) => return Err(file_error(&entry.destination, "inspect", error)),
            }
        }
        let result = (|| {
            for (i, entry) in self.entries.iter_mut().enumerate() {
                let backup = self.scratch.join(format!("old-{i}"));
                match fs::rename(&entry.destination, &backup) {
                    Ok(()) => entry.backup = Some(backup),
                    Err(error) if error.kind() == io::ErrorKind::NotFound => (),
                    Err(error) => return Err(file_error(&entry.destination, "back up", error)),
                }
                fs::rename(&entry.staged, &entry.destination)
                    .map_err(|error| file_error(&entry.destination, "publish", error))?;
                entry.published = true;
            }
            Ok(())
        })();
        if let Err(error) = result {
            if let Err(rollback) = self.rollback() {
                self.preserve_backups = true;
                return Err(io::Error::new(error.kind(), format!(
                    "{error}; restoring previous outputs failed: {rollback}; recovery files kept in {}",
                    self.scratch.display())));
            }
            return Err(error);
        }
        Ok(())
    }

    fn rollback(&mut self) -> io::Result<()> {
        let mut failure = None;
        for entry in self.entries.iter_mut().rev() {
            if entry.published {
                if let Err(error) = fs::remove_file(&entry.destination) {
                    failure.get_or_insert_with(|| {
                        file_error(&entry.destination, "remove incomplete output", error)
                    });
                }
            }
            if let Some(backup) = &entry.backup {
                if let Err(error) = fs::rename(backup, &entry.destination) {
                    failure.get_or_insert_with(|| file_error(&entry.destination, "restore", error));
                }
            }
        }
        failure.map_or(Ok(()), Err)
    }
}

impl Drop for OutputBatch {
    fn drop(&mut self) {
        if !self.preserve_backups {
            let _ = fs::remove_dir_all(&self.scratch);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publication_failure_rolls_back_files_already_replaced() {
        let root = std::env::temp_dir();
        let workspace = OutputBatch::new(&root).unwrap();
        let dir = &workspace.scratch;
        let existing = dir.join("existing.fasta");
        fs::write(&existing, b"completed rung").unwrap();
        let mut batch = OutputBatch::new(dir).unwrap();
        batch
            .stage(existing.clone(), |out| out.write_all(b"candidate rung"))
            .unwrap();
        batch
            .stage(dir.join("missing/next.gfa"), |out| out.write_all(b"graph"))
            .unwrap();
        let error = batch.commit().unwrap_err();
        assert!(error.to_string().contains("publish"));
        assert_eq!(fs::read(&existing).unwrap(), b"completed rung");
        assert_eq!(fs::read_dir(dir).unwrap().count(), 1);
    }

    #[test]
    fn staging_failure_leaves_completed_output_untouched() {
        let workspace = OutputBatch::new(&std::env::temp_dir()).unwrap();
        let destination = workspace.scratch.join("contigs.fasta");
        fs::write(&destination, b"completed rung").unwrap();
        {
            let mut batch = OutputBatch::new(&workspace.scratch).unwrap();
            let error = batch
                .stage(destination.clone(), |out| {
                    out.write_all(b"partial candidate")?;
                    Err(io::Error::new(io::ErrorKind::WriteZero, "writer failed"))
                })
                .unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::WriteZero);
        }
        assert_eq!(fs::read(&destination).unwrap(), b"completed rung");
        assert_eq!(fs::read_dir(&workspace.scratch).unwrap().count(), 1);
    }
}
