//! Exercise accepted-rung publication and failure recovery through the native CLI.
#![cfg(not(target_family = "wasm"))]

use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Run(PathBuf);
impl Run {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "sparrowhawk-ladder-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let genome: Vec<_> = (0..2000)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                b"ACGT"[((seed >> 33) & 3) as usize]
            })
            .collect();
        let mut reads = String::new();
        for i in (0..=1850).step_by(5) {
            for copy in 0..2 {
                reads.push_str(&format!(
                    ">{i}-{copy}\n{}\n",
                    std::str::from_utf8(&genome[i..i + 150]).unwrap()
                ));
            }
        }
        fs::write(path.join("reads.fa"), reads).unwrap();
        Self(path)
    }
    fn run(&self, ks: &str, extra: &[&str]) -> Output {
        self.command(
            Command::new(env!("CARGO_BIN_EXE_sparrowhawk-asm")),
            ks,
            extra,
        )
        .output()
        .unwrap()
    }
    fn command(&self, mut command: Command, ks: &str, extra: &[&str]) -> Command {
        command
            .arg(self.0.join("reads.fa"))
            .args([
                "--threads",
                "2",
                "--no-histo",
                "--no-bloom",
                "--min-count",
                "2",
                "--min-qual",
                "0",
                "--output-prefix",
                "s.v1",
                "-k",
                ks,
            ])
            .arg("--output-dir")
            .arg(&self.0)
            .args(extra);
        command
    }
    fn read(&self, name: &str) -> Vec<u8> {
        fs::read(self.0.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
    }
    fn graphs_match(&self, k: usize) {
        for ext in ["dot", "gfa", "gfa2"] {
            let per_k = self.read(&format!("s.v1_k{k}_graph.{ext}"));
            assert!(!per_k.is_empty());
            assert_eq!(self.read(&format!("s.v1_graph.{ext}")), per_k);
        }
        assert!(!self.read("s.v1_contigs.fasta").is_empty());
    }
}
impl Drop for Run {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn early_stop_exports_the_last_accepted_graph() {
    let run = Run::new();
    let output = run.run("21,145", &["--keep-intermediate-contigs"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    let log = String::from_utf8_lossy(&output.stdout);
    assert!(log.contains("k=145") && log.contains("k=21"), "{log}");
    run.graphs_match(21);
    assert!(!run.0.join("s.v1_k145_graph.gfa").exists());
    assert!(!run.0.join("s.v1_k145_contigs.fasta").exists());
    assert_eq!(
        run.read("s.v1_contigs.fasta"),
        run.read("s.v1_k21_contigs.fasta")
    );
}

#[test]
fn successful_ladder_exports_every_accepted_rung() {
    let run = Run::new();
    let output = run.run("21,31,41", &["--keep-intermediate-contigs"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    for k in [21, 31, 41] {
        for ext in ["dot", "gfa", "gfa2"] {
            assert!(!run.read(&format!("s.v1_k{k}_graph.{ext}")).is_empty());
        }
    }
    run.graphs_match(41);
    for k in [21, 31] {
        assert!(!run.read(&format!("s.v1_k{k}_contigs.fasta")).is_empty());
    }
    assert!(!run.0.join("s.v1_k41_contigs.fasta").exists());
}

#[test]
fn later_output_failure_preserves_the_previous_complete_rung() {
    let run = Run::new();
    fs::create_dir(run.0.join("s.v1_k31_graph.gfa")).unwrap();
    let output = run.run("21,31", &[]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(
        stderr.contains("k=31") && stderr.contains("output") && stderr.contains(".gfa"),
        "{stderr}"
    );
    assert!(!stderr.contains("panicked"), "{stderr}");
    run.graphs_match(21);
    assert!(!run.0.join("s.v1_k31_graph.dot").exists());
    assert!(!run.0.join("s.v1_k31_graph.gfa2").exists());
    assert!(!run.0.join("s.v1_k21_contigs.fasta").exists());
    assert!(fs::read_dir(&run.0).unwrap().all(|entry| !entry
        .unwrap()
        .file_name()
        .to_string_lossy()
        .starts_with(".sparrowhawk-output-")));
}

#[test]
fn graph_disabling_still_checkpoints_contigs_on_later_failure() {
    let run = Run::new();
    fs::create_dir(run.0.join("s.v1_k31_contigs.fasta")).unwrap();
    let output = run.run("21,31,41", &["--no-graphs", "--keep-intermediate-contigs"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(
        stderr.contains("k=31") && stderr.contains("contigs.fasta"),
        "{stderr}"
    );
    assert_eq!(
        run.read("s.v1_contigs.fasta"),
        run.read("s.v1_k21_contigs.fasta")
    );
    for ext in ["dot", "gfa", "gfa2"] {
        assert!(!run.0.join(format!("s.v1_graph.{ext}")).exists());
        assert!(!run.0.join(format!("s.v1_k21_graph.{ext}")).exists());
    }
}

#[test]
fn first_rung_failure_is_fatal_and_publishes_no_outputs() {
    let run = Run::new();
    fs::write(run.0.join("reads.fa"), ">too-short\nACGT\n").unwrap();
    let output = run.run("21,31", &[]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("k=21") && stderr.contains("no k-mer windows"),
        "{stderr}"
    );
    assert!(!run.0.join("s.v1_graph.gfa").exists());
    assert!(!run.0.join("s.v1_contigs.fasta").exists());
}

#[cfg(unix)]
#[test]
fn buffered_fasta_flush_failure_is_reported_and_preserves_completed_output() {
    let run = Run::new();
    let completed = b"previously completed assembly\n";
    fs::write(run.0.join("s.v1_contigs.fasta"), completed).unwrap();
    // The ~2 kb FASTA fits in BufWriter's buffer. Limiting the child to at most
    // 1 kb per file forces a real file write failure when that buffer is flushed.
    let mut limited = Command::new("/bin/sh");
    limited
        .args([
            "-c",
            "ulimit -f 1; trap '' XFSZ; exec \"$@\"",
            "flush-failure",
        ])
        .arg(env!("CARGO_BIN_EXE_sparrowhawk-asm"));
    let output = run
        .command(limited, "21", &["--no-graphs"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(
        stderr.contains("k=21") && stderr.contains("contigs.fasta") && stderr.contains("write"),
        "{stderr}"
    );
    assert!(!stderr.contains("panicked"), "{stderr}");
    assert_eq!(run.read("s.v1_contigs.fasta"), completed);
}
