//! Cross-platform version check & blank-slate self-update (`v0.9.0+`):
//!
//! 1. **Boot notification (`boot_check`):** silently checks `sf-stav/VeloEngine` latest GitHub
//!    release (`4s` timeout) and prints a single advisory line on stderr when a newer release
//!    exists. Never replaces the binary automatically; skipped under `--no-update-check` and on
//!    TP `--node` workers.
//! 2. **Explicit atomic self-update (`--update`):**
//!    - Resolves the canonical `(os, arch)` release asset (`linux/aarch64` -> `sm121` / `sm120f`;
//!      `linux/x86_64` -> `sm120f`; unsupported platforms fail cleanly with explicit guidance).
//!    - Enforces **mandatory SHA-256 verification** against `SHA256SUMS` (`SHA256SUMS.txt` fallback)
//!      before unpacking — never installs an unverified download.
//!    - Runs a **pre-activation linkage smoke check (`<staged_bin> --version`)** before flipping
//!      any symlink or binary so an incompatible `glibc` or missing runtime library can never
//!      damage a working installation.
//!    - Supports the unified cross-platform versioned bundle layout
//!      (`<share>/releases/<tag>/{bin,lib,scripts}` + atomic `<share>/current` & `<share>/prev`
//!      symlinks) on both `aarch64` and `x86_64`, automatically pruning older release directories
//!      beyond `current` and `prev` so multi-hundred-MB CUDA bundles never accumulate on disk.
//!    - Also supports standalone manual tarball extractions (`<dir>/bin/velo_inference` or
//!      `<dir>/velo_inference`) with `.prev` backups.

use std::path::{Path, PathBuf};
use std::process::Command;

pub const REPO: &str = "sf-stav/VeloEngine";
pub const BIN_NAME: &str = "velo_inference";

/// Canonical blank-slate (`v0.9.0+`) release tarball candidates for `(os, arch)`.
/// Returns an explicit `Err` for unsupported OS/architecture pairs rather than probing dead URLs.
pub fn asset_candidates_for(tag: &str, os: &str, arch: &str) -> Result<Vec<String>, String> {
    match (os, arch) {
        ("linux", "aarch64") => Ok(vec![
            format!("veloengine-{tag}-linux-aarch64-sm121.tar.gz"),
            format!("veloengine-{tag}-linux-aarch64-sm120f.tar.gz"),
        ]),
        ("linux", "x86_64") => Ok(vec![
            format!("veloengine-{tag}-linux-x86_64-sm120f.tar.gz"),
        ]),
        _ => Err(format!(
            "no prebuilt VeloEngine release binary for {os}/{arch} (supported platforms: linux/aarch64 NVIDIA GB10 sm_121, linux/x86_64 NVIDIA RTX Blackwell sm_120 PREVIEW)"
        )),
    }
}

fn match_sha256_line(sums: &str, asset: &str) -> Option<String> {
    sums.lines().find_map(|l| {
        let mut it = l.split_whitespace();
        let hash = it.next()?;
        let name = it.next()?.trim_start_matches('*');
        let base = name.rsplit('/').next().unwrap_or(name);
        (base == asset && hash.len() == 64 && hash.chars().all(|c| c.is_ascii_hexdigit()))
            .then(|| hash.to_ascii_lowercase())
    })
}

// ---------- ANSI ----------
pub fn tty_colors() -> bool {
    crate::logq::color_enabled(true)
}
fn c(code: &str, s: &str) -> String {
    if tty_colors() { format!("\x1b[{code}m{s}\x1b[0m") } else { s.to_string() }
}
pub fn bold(s: &str) -> String { c("1", s) }
pub fn green(s: &str) -> String { c("32", s) }
pub fn yellow(s: &str) -> String { c("33", s) }
pub fn cyan(s: &str) -> String { c("36", s) }
pub fn dim(s: &str) -> String { c("2", s) }

fn curl(args: &[&str], timeout_secs: u64) -> Result<String, String> {
    let out = Command::new("curl")
        .arg("-fsSL")
        .arg("--max-time")
        .arg(&timeout_secs.to_string())
        .args(args)
        .output()
        .map_err(|e| format!("curl unavailable: {e}"))?;
    if !out.status.success() {
        return Err(format!("curl exited {}", out.status.code().unwrap_or(-1)));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// The latest release tag (e.g. `"v0.9.0"`), or an `Err` explaining why (silently swallowed
/// by the boot checker; surfaced by `--update`).
pub fn latest_tag() -> Result<String, String> {
    let body = curl(&[&format!("https://api.github.com/repos/{REPO}/releases/latest")], 4)?;
    let t = body
        .split("\"tag_name\":")
        .nth(1)
        .and_then(|s| s.split('"').nth(1))
        .ok_or_else(|| "no tag_name in the API response".to_string())?;
    Ok(t.trim().to_string())
}

fn is_dirty_tree() -> bool {
    option_env!("TUNE_GIT_DIRTY").map(|d| d != "0").unwrap_or(true)
}

fn current_version() -> String {
    let mut v = env!("CARGO_PKG_VERSION").to_string();
    if is_dirty_tree() {
        v.push_str("-dev");
    }
    v
}

fn tag_version(tag: &str) -> String {
    tag.trim_start_matches('v').to_string()
}

/// Semver comparison by numeric segments (`major.minor.patch`).
fn newer_available(tag: &str) -> bool {
    let cur = current_version();
    let cur = cur.trim_end_matches("-dev");
    let (a, b) = (cur, tag_version(tag));
    let sa: Vec<u64> = a.split('.').map(|s| s.parse().unwrap_or(0)).collect();
    let sb: Vec<u64> = b.split('.').map(|s| s.parse().unwrap_or(0)).collect();
    sb > sa
}

/// Boot-time notification (never a replacement). One colored line on stderr when a newer
/// release exists and the network answered within the timeout; SILENT otherwise.
pub fn boot_check() {
    if is_dirty_tree() && is_dev_build().is_none() {
        eprintln!(
            "{} {} {}",
            yellow("note:"),
            dim("this installed binary was built from an uncommitted tree —"),
            dim("a reinstall (or `velo_inference --update` once a newer release is out) is recommended")
        );
    }
    let Ok(tag) = latest_tag() else { return };
    if newer_available(&tag) {
        eprintln!(
            "{} {} {} {} ({} {}): {}",
            yellow("update available:"),
            bold(&tag),
            dim("— current"),
            current_version(),
            dim("run"),
            cyan("velo_inference --update"),
            dim("to install it (same version on every TP node)")
        );
    }
}

// ---------- --update ----------

fn exe_path() -> Result<PathBuf, String> {
    std::env::current_exe().map_err(|e| format!("cannot resolve the running binary: {e}"))
}

fn dev_build_reason(p: &Path) -> Option<String> {
    for a in p.ancestors() {
        if a.join(".git").exists() {
            return Some(format!("the binary lives inside a checkout ({})", a.display()));
        }
        if a.file_name().map(|f| f == "target").unwrap_or(false) {
            return Some("the binary lives in a cargo target dir".into());
        }
    }
    None
}

fn is_dev_build() -> Option<String> {
    let p = exe_path().ok()?;
    dev_build_reason(&p)
}

/// `--update`: download the latest cross-platform release, strictly verify `SHA256SUMS`,
/// smoke-test `<staged_bin> --version`, and atomically flip the installed release bundle
/// (keeping `prev` for rollback and pruning older release directories).
pub fn update(skip_dev_guard: bool) -> i32 {
    println!(
        "{} {}",
        bold("VeloEngine self-update"),
        dim(&format!("(repo {REPO}, platform {}/{})", std::env::consts::OS, std::env::consts::ARCH))
    );
    if !skip_dev_guard {
        if let Some(why) = is_dev_build() {
            println!(
                "{} {} — {}",
                yellow("refused:"),
                why,
                dim("self-update is only valid for the installed app; update your checkout and rebuild")
            );
            return 2;
        }
    }
    let candidates = match asset_candidates_for("v0.0.0", std::env::consts::OS, std::env::consts::ARCH) {
        Ok(_) => None,
        Err(msg) => Some(msg),
    };
    if let Some(msg) = candidates {
        println!("{} {}", yellow("refused:"), msg);
        return 2;
    }

    let tag = match latest_tag() {
        Ok(t) => t,
        Err(e) => {
            println!("{} could not determine the latest release: {}", yellow("stopped:"), e);
            return 1;
        }
    };
    if !newer_available(&tag) {
        println!("{} already the latest release ({})", green("ok:"), tag);
        return 0;
    }
    println!("{} {}", "latest release:", bold(&tag));
    let candidates = match asset_candidates_for(&tag, std::env::consts::OS, std::env::consts::ARCH) {
        Ok(c) => c,
        Err(e) => {
            println!("{} {}", yellow("stopped:"), e);
            return 1;
        }
    };
    let base = format!("https://github.com/{REPO}/releases/download/{tag}");

    let tmp = std::env::temp_dir().join(format!("veloengine-update-{}-{}", std::process::id(), tag));
    let _ = std::fs::remove_dir_all(&tmp);
    if std::fs::create_dir_all(&tmp).is_err() {
        println!("{} cannot create {}", yellow("stopped:"), tmp.display());
        return 1;
    }

    let mut chosen: Option<(String, PathBuf)> = None;
    let mut last_err = String::new();
    for cand in &candidates {
        println!("{} {}", "downloading", cand);
        let path = tmp.join(cand);
        match curl_bin(&format!("{base}/{cand}"), &path, 600) {
            Ok(()) => {
                chosen = Some((cand.clone(), path));
                break;
            }
            Err(e) => {
                let _ = std::fs::remove_file(&path);
                last_err = e;
            }
        }
    }
    let Some((asset, tb)) = chosen else {
        let _ = std::fs::remove_dir_all(&tmp);
        println!("{} download failed for {:?}: {}", yellow("stopped:"), candidates, last_err);
        return 1;
    };

    // Mandatory SHA-256 verification against SHA256SUMS (or SHA256SUMS.txt).
    let sums = match curl(&[&format!("{base}/SHA256SUMS")], 15)
        .or_else(|_| curl(&[&format!("{base}/SHA256SUMS.txt")], 15))
    {
        Ok(s) => s,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&tmp);
            println!(
                "{} missing SHA256SUMS for {} ({}); refusing unverified update (current install untouched)",
                yellow("stopped:"),
                tag,
                e
            );
            return 1;
        }
    };
    let Some(want_sha) = match_sha256_line(&sums, &asset) else {
        let _ = std::fs::remove_dir_all(&tmp);
        println!(
            "{} no checksum entry for {} in SHA256SUMS; refusing unverified update (current install untouched)",
            yellow("stopped:"),
            asset
        );
        return 1;
    };
    match sha256_of(&tb) {
        Ok(h) if h == want_sha => println!("{} sha256 verified ({})", green("ok:"), &h[..12]),
        Ok(h) => {
            let _ = std::fs::remove_dir_all(&tmp);
            println!(
                "{} sha256 MISMATCH (got {}, expected {}) — current install untouched",
                yellow("stopped:"),
                &h[..12],
                &want_sha[..12]
            );
            return 1;
        }
        Err(e) => {
            let _ = std::fs::remove_dir_all(&tmp);
            println!("{} could not hash download ({e}) — current install untouched", yellow("stopped:"));
            return 1;
        }
    }

    println!("{} unpacking", "…");
    let st = Command::new("tar")
        .arg("-xzf")
        .arg(&tb)
        .arg("-C")
        .arg(&tmp)
        .status()
        .map_err(|e| e.to_string())
        .and_then(|s| if s.success() { Ok(()) } else { Err("tar failed".into()) });
    if let Err(e) = st {
        let _ = std::fs::remove_dir_all(&tmp);
        println!("{} {e}", yellow("stopped:"));
        return 1;
    }

    let exe = match exe_path() {
        Ok(p) => p,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&tmp);
            println!("{} {e}", yellow("stopped:"));
            return 1;
        }
    };
    let report = match apply_unpacked_update(&tmp, &exe, &tag, true) {
        Ok(r) => r,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&tmp);
            println!("{} {e}", yellow("stopped:"));
            return 1;
        }
    };
    let _ = std::fs::remove_dir_all(&tmp);
    println!(
        "{} installed {} {} — {}",
        green("done:"),
        bold(&tag),
        dim(&format!("(was v{})", current_version())),
        bold("restart the engine to run the new version")
    );
    if let Some(note) = &report.bundle_note {
        println!("{} {}", green("ok:"), note);
    }
    println!(
        "{} install the {} on every TP node; previous release kept at {}",
        yellow("note:"),
        bold("same version"),
        dim(&report.rollback_path.display().to_string())
    );
    0
}

#[derive(Debug)]
struct UpdateInstallReport {
    rollback_path: PathBuf,
    bundle_note: Option<String>,
    pruned_dirs: usize,
}

fn verify_staged_binary(bin_path: &Path) -> Result<String, String> {
    let out = Command::new(bin_path)
        .arg("--version")
        .output()
        .map_err(|e| format!("new binary failed pre-activation launch check ({e})"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        return Err(format!(
            "new binary failed `--version` linkage smoke check (exit {:?}): {}{}",
            out.status.code(),
            stdout.trim(),
            if stderr.trim().is_empty() { String::new() } else { format!(" | {}", stderr.trim()) }
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).lines().next().unwrap_or("").trim().to_string())
}

/// Prune old `<share>/releases/*` directories so at most `keep_current` and `keep_prev` remain.
fn prune_old_releases(releases_dir: &Path, keep_current: &Path, keep_prev: Option<&Path>) -> usize {
    let cur_canon = std::fs::canonicalize(keep_current).unwrap_or_else(|_| keep_current.to_path_buf());
    let prev_canon = keep_prev.map(|p| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()));
    let Ok(rd) = std::fs::read_dir(releases_dir) else { return 0 };
    let mut pruned = 0usize;
    for entry in rd.flatten() {
        let p = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&p) else { continue };
        if !meta.is_dir() {
            continue;
        }
        let fname = entry.file_name();
        if fname.to_string_lossy().contains(".tmp.") {
            continue;
        }
        let canon = std::fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
        if canon == cur_canon || prev_canon.as_ref().map_or(false, |pv| &canon == pv) {
            continue;
        }
        if std::fs::remove_dir_all(&p).is_ok() {
            pruned += 1;
        }
    }
    pruned
}

/// Apply an already-unpacked `veloengine-<tag>-*.tar.gz` bundle over `target_exe`:
///
/// 1. **Unified Versioned Bundle Install (`<share>/releases/<old_tag>/bin/velo_inference`):**
///    Used identically on `linux/aarch64` and `linux/x86_64` by `install.sh`.
///    Stages `bin/velo_inference`, optional `lib/*`, optional `scripts/*`, and optional
///    `THIRD_PARTY_NOTICES.txt` into `<share>/releases/<new_tag>`, runs `--version` smoke check
///    (when `run_smoke_check == true`), saves `<share>/prev`, atomically flips `<share>/current`,
///    and prunes older releases beyond `current` and `prev`.
/// 2. **Standalone Extracted Tarball (`<dir>/bin/velo_inference` or `<dir>/velo_inference`):**
///    Runs `--version` smoke check and atomically updates `velo_inference` (plus sibling `lib/` if
///    shipped in the tarball) while keeping `.prev` backups.
fn apply_unpacked_update(
    unpacked_root: &Path,
    target_exe: &Path,
    new_tag: &str,
    run_smoke_check: bool,
) -> Result<UpdateInstallReport, String> {
    let new_bin = find_binary(unpacked_root)
        .ok_or_else(|| format!("the release tarball does not contain a '{BIN_NAME}' binary"))?;
    let new_lib = find_lib_dir(unpacked_root);
    let pkg_root = find_package_root(&new_bin, new_lib.as_deref());
    let real_exe = std::fs::canonicalize(target_exe).unwrap_or_else(|_| target_exe.to_path_buf());

    // Case 1: unified versioned bundle layout `<share>/releases/<old_tag>/bin/velo_inference`
    // (applies on BOTH aarch64 and x86_64 regardless of whether `lib/` is populated).
    if let Some((share_dir, old_rel_dir)) = detect_versioned_bundle(&real_exe) {
        let releases_dir = share_dir.join("releases");
        let stage_dir = releases_dir.join(format!("{new_tag}.tmp.{}", std::process::id()));
        let final_dir = releases_dir.join(new_tag);
        let _ = std::fs::remove_dir_all(&stage_dir);
        let bin_name = real_exe
            .file_name()
            .unwrap_or_else(|| std::ffi::OsStr::new(BIN_NAME));
        std::fs::create_dir_all(stage_dir.join("bin"))
            .map_err(|e| format!("cannot create bundle bin dir: {e}"))?;
        let staged_bin = stage_dir.join("bin").join(bin_name);
        std::fs::copy(&new_bin, &staged_bin)
            .map_err(|e| format!("could not stage new binary: {e}"))?;
        set_exec_mode(&staged_bin);

        let has_lib = if let Some(src_lib) = &new_lib {
            copy_dir_recursive(src_lib, &stage_dir.join("lib"))
                .map_err(|e| format!("could not stage bundled runtime libs: {e}"))?;
            true
        } else {
            false
        };

        if let Some(root) = &pkg_root {
            let scripts_src = root.join("scripts");
            if scripts_src.is_dir() {
                let _ = copy_dir_recursive(&scripts_src, &stage_dir.join("scripts"));
            } else {
                for s in ["run_tp_node.sh", "run_tp_server.sh"] {
                    let sp = root.join(s);
                    if sp.is_file() {
                        let _ = std::fs::create_dir_all(stage_dir.join("scripts"));
                        let dst = stage_dir.join("scripts").join(s);
                        if std::fs::copy(&sp, &dst).is_ok() {
                            set_exec_mode(&dst);
                        }
                    }
                }
            }
            let notices = root.join("THIRD_PARTY_NOTICES.txt");
            if notices.is_file() {
                let _ = std::fs::copy(&notices, stage_dir.join("THIRD_PARTY_NOTICES.txt"));
            }
        }

        if run_smoke_check {
            if let Err(e) = verify_staged_binary(&staged_bin) {
                let _ = std::fs::remove_dir_all(&stage_dir);
                return Err(format!("{e} — current install untouched"));
            }
        }

        if final_dir.exists() && final_dir != old_rel_dir {
            let _ = std::fs::remove_dir_all(&final_dir);
        }
        std::fs::rename(&stage_dir, &final_dir)
            .map_err(|e| format!("could not finalize bundle release dir: {e}"))?;

        let prev_keep = if old_rel_dir != final_dir {
            let _ = atomic_symlink(&old_rel_dir, &share_dir.join("prev"));
            Some(old_rel_dir.as_path())
        } else {
            None
        };
        atomic_symlink(&final_dir, &share_dir.join("current"))
            .map_err(|e| format!("could not flip current release symlink: {e}"))?;
        let pruned = prune_old_releases(&releases_dir, &final_dir, prev_keep);

        let note = match (has_lib, pruned) {
            (true, n) if n > 0 => Some(format!(
                "runtime bundle updated atomically in {} (pruned {n} older release dir(s))",
                final_dir.display()
            )),
            (true, _) => Some(format!(
                "runtime bundle updated atomically in {}",
                final_dir.display()
            )),
            (false, n) if n > 0 => Some(format!(
                "release bundle activated in {} (pruned {n} older release dir(s))",
                final_dir.display()
            )),
            (false, _) => None,
        };
        return Ok(UpdateInstallReport {
            rollback_path: old_rel_dir,
            bundle_note: note,
            pruned_dirs: pruned,
        });
    }

    // Case 2: standalone extracted bundle or bare binary outside `<share>/releases/<tag>/`
    if let Some(src_lib) = new_lib {
        let sibling_lib = if real_exe.parent().and_then(|p| p.file_name()) == Some(std::ffi::OsStr::new("bin")) {
            real_exe
                .parent()
                .and_then(|p| p.parent())
                .unwrap_or_else(|| Path::new("."))
                .join("lib")
        } else {
            real_exe.parent().unwrap_or_else(|| Path::new(".")).join("lib")
        };
        let lib_stage = sibling_lib.with_file_name(format!("lib.new.{}", std::process::id()));
        let lib_prev = sibling_lib.with_file_name("lib.prev");
        let _ = std::fs::remove_dir_all(&lib_stage);
        copy_dir_recursive(&src_lib, &lib_stage)
            .map_err(|e| format!("could not stage bundled runtime libs: {e}"))?;
        let staged = real_exe.with_extension("new");
        if std::fs::copy(&new_bin, &staged).is_err() {
            let _ = std::fs::remove_dir_all(&lib_stage);
            return Err("could not stage the new binary".to_string());
        }
        set_exec_mode(&staged);
        if run_smoke_check {
            // Smoke-check the unpacked binary in place where its `$ORIGIN/../lib` already sits.
            if let Err(e) = verify_staged_binary(&new_bin) {
                let _ = std::fs::remove_file(&staged);
                let _ = std::fs::remove_dir_all(&lib_stage);
                return Err(format!("{e} — current install untouched"));
            }
        }
        let prev = real_exe.with_extension("prev");
        if std::fs::copy(&real_exe, &prev).is_err() {
            let _ = std::fs::remove_file(&staged);
            let _ = std::fs::remove_dir_all(&lib_stage);
            return Err("could not back up the current binary; aborting".to_string());
        }
        if sibling_lib.exists() {
            let _ = std::fs::remove_dir_all(&lib_prev);
            let _ = std::fs::rename(&sibling_lib, &lib_prev);
        }
        if let Err(e) = std::fs::rename(&lib_stage, &sibling_lib) {
            let _ = std::fs::remove_file(&staged);
            let _ = std::fs::remove_dir_all(&lib_stage);
            if lib_prev.exists() && !sibling_lib.exists() {
                let _ = std::fs::rename(&lib_prev, &sibling_lib);
            }
            return Err(format!("could not install bundled runtime libs ({e})"));
        }
        if let Err(e) = std::fs::rename(&staged, &real_exe) {
            let _ = std::fs::remove_file(&staged);
            return Err(format!("could not replace the binary ({e}); the current one still runs"));
        }
        return Ok(UpdateInstallReport {
            rollback_path: prev,
            bundle_note: Some(format!("bundled CUDA runtime libs updated in {}", sibling_lib.display())),
            pruned_dirs: 0,
        });
    }

    // Standalone single-binary replacement
    let staged = real_exe.with_extension("new");
    if std::fs::copy(&new_bin, &staged).is_err() {
        return Err("could not stage the new binary".to_string());
    }
    set_exec_mode(&staged);
    if run_smoke_check {
        if let Err(e) = verify_staged_binary(&staged) {
            let _ = std::fs::remove_file(&staged);
            return Err(format!("{e} — current install untouched"));
        }
    }
    let prev = real_exe.with_extension("prev");
    if std::fs::copy(&real_exe, &prev).is_err() {
        let _ = std::fs::remove_file(&staged);
        return Err("could not back up the current binary; aborting".to_string());
    }
    if let Err(e) = std::fs::rename(&staged, &real_exe) {
        let _ = std::fs::remove_file(&staged);
        return Err(format!("could not replace the binary ({e}); the current one still runs"));
    }
    Ok(UpdateInstallReport {
        rollback_path: prev,
        bundle_note: None,
        pruned_dirs: 0,
    })
}

fn find_package_root(new_bin: &Path, new_lib: Option<&Path>) -> Option<PathBuf> {
    if let Some(lib) = new_lib {
        if let Some(p) = lib.parent() {
            return Some(p.to_path_buf());
        }
    }
    let bin_parent = new_bin.parent()?;
    if bin_parent.file_name() == Some(std::ffi::OsStr::new("bin")) {
        bin_parent.parent().map(|p| p.to_path_buf())
    } else {
        Some(bin_parent.to_path_buf())
    }
}

fn set_exec_mode(p: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o755));
    }
}

/// Returns `(share_dir, release_dir)` when `real_exe` matches `<share>/releases/<tag>/bin/<exe>`.
fn detect_versioned_bundle(real_exe: &Path) -> Option<(PathBuf, PathBuf)> {
    let bin_dir = real_exe.parent()?;
    if bin_dir.file_name()? != "bin" {
        return None;
    }
    let rel_dir = bin_dir.parent()?;
    let releases_dir = rel_dir.parent()?;
    if releases_dir.file_name()? != "releases" {
        return None;
    }
    let share_dir = releases_dir.parent()?;
    Some((share_dir.to_path_buf(), rel_dir.to_path_buf()))
}

fn find_lib_dir(dir: &Path) -> Option<PathBuf> {
    fn has_shared_lib(d: &Path) -> bool {
        let Ok(rd) = std::fs::read_dir(d) else { return false };
        rd.flatten().any(|e| e.file_name().to_string_lossy().contains(".so"))
    }
    fn walk(d: &Path, found: &mut Option<PathBuf>) {
        if found.is_some() {
            return;
        }
        let Ok(rd) = std::fs::read_dir(d) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                if p.file_name().map(|f| f == "lib").unwrap_or(false) && has_shared_lib(&p) {
                    *found = Some(p);
                    return;
                }
                walk(&p, found);
            }
        }
    }
    let mut found = None;
    walk(dir, &mut found);
    found
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let sp = entry.path();
        let dp = dst.join(entry.file_name());
        let meta = std::fs::symlink_metadata(&sp)?;
        if meta.file_type().is_symlink() {
            #[cfg(unix)]
            {
                let target = std::fs::read_link(&sp)?;
                let _ = std::fs::remove_file(&dp);
                std::os::unix::fs::symlink(target, &dp)?;
            }
        } else if meta.is_dir() {
            copy_dir_recursive(&sp, &dp)?;
        } else {
            std::fs::copy(&sp, &dp)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&dp, std::fs::Permissions::from_mode(meta.permissions().mode()));
            }
        }
    }
    Ok(())
}

fn atomic_symlink(target: &Path, link_path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        let tmp_link = link_path.with_file_name(format!(
            ".{}.tmp.{}",
            link_path.file_name().and_then(|s| s.to_str()).unwrap_or("link"),
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp_link);
        std::os::unix::fs::symlink(target, &tmp_link)?;
        std::fs::rename(&tmp_link, link_path)?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = (target, link_path);
        Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "symlinks unsupported"))
    }
}

fn curl_bin(url: &str, to: &Path, timeout_secs: u64) -> Result<(), String> {
    let st = Command::new("curl")
        .arg("-fsSL")
        .arg("--max-time")
        .arg(&timeout_secs.to_string())
        .arg("-o")
        .arg(to)
        .arg(url)
        .status()
        .map_err(|e| format!("curl unavailable: {e}"))?;
    if st.success() {
        Ok(())
    } else {
        Err(format!("curl exited {}", st.code().unwrap_or(-1)))
    }
}

fn sha256_of(p: &Path) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    let b = std::fs::read(p).map_err(|e| e.to_string())?;
    let mut h = Sha256::new();
    h.update(&b);
    Ok(h.finalize().iter().map(|x| format!("{x:02x}")).collect())
}

fn find_binary(dir: &Path) -> Option<PathBuf> {
    fn walk(d: &Path, found: &mut Option<PathBuf>) {
        if found.is_some() {
            return;
        }
        let Ok(rd) = std::fs::read_dir(d) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, found);
            } else if p.file_name().map(|f| f == BIN_NAME).unwrap_or(false) {
                *found = Some(p);
                return;
            }
        }
    }
    let mut found = None;
    walk(dir, &mut found);
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_comparison() {
        assert!(!newer_available(&format!("v{}", current_version().trim_end_matches("-dev"))));
        assert!(newer_available("v999.0.0"));
        assert!(!newer_available("v0.0.1"));
    }

    #[test]
    fn tag_version_strips_v() {
        assert_eq!(tag_version("v0.9.0"), "0.9.0");
    }

    #[test]
    fn dev_build_guard_checks_location_only_not_git_dirty() {
        let base = std::env::temp_dir().join(format!("veloengine-selfupd-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let installed = base.join("local/share/veloengine/releases/v0.9.0/bin/velo_inference");
        let in_target = base.join("target/release/velo_inference");
        let checkout = base.join("repo");
        let in_checkout = checkout.join("bin/velo_inference");
        std::fs::create_dir_all(installed.parent().unwrap()).unwrap();
        std::fs::create_dir_all(in_target.parent().unwrap()).unwrap();
        std::fs::create_dir_all(checkout.join(".git")).unwrap();
        std::fs::create_dir_all(in_checkout.parent().unwrap()).unwrap();

        assert!(dev_build_reason(&installed).is_none());
        assert!(dev_build_reason(&in_target).unwrap().contains("target"));
        assert!(dev_build_reason(&in_checkout).unwrap().contains("checkout"));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn cross_platform_asset_candidates_and_strict_sha256_match() {
        let arm = asset_candidates_for("v0.9.0", "linux", "aarch64").unwrap();
        assert_eq!(
            arm,
            vec![
                "veloengine-v0.9.0-linux-aarch64-sm121.tar.gz",
                "veloengine-v0.9.0-linux-aarch64-sm120f.tar.gz",
            ]
        );
        // Blank-slate: legacy velogb10-* assets are NOT probed anymore.
        assert!(!arm.iter().any(|x| x.starts_with("velogb10-")));

        let x86 = asset_candidates_for("v0.9.0", "linux", "x86_64").unwrap();
        assert_eq!(x86, vec!["veloengine-v0.9.0-linux-x86_64-sm120f.tar.gz"]);

        // Unsupported OS/arch fails cleanly with explicit platform message.
        assert!(asset_candidates_for("v0.9.0", "macos", "aarch64").is_err());
        assert!(asset_candidates_for("v0.9.0", "windows", "x86_64").is_err());

        let valid_sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let other_sha = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
        let sums = format!(
            "{other_sha}  veloengine-v0.9.0-linux-x86_64-sm120f.tar.gz.bak\n{valid_sha}  *./veloengine-v0.9.0-linux-x86_64-sm120f.tar.gz\n"
        );
        assert_eq!(
            match_sha256_line(&sums, "veloengine-v0.9.0-linux-x86_64-sm120f.tar.gz").as_deref(),
            Some(valid_sha)
        );
        // Rejects malformed / non-64-hex hashes
        assert!(match_sha256_line("short  veloengine-v0.9.0-linux-x86_64-sm120f.tar.gz", "veloengine-v0.9.0-linux-x86_64-sm120f.tar.gz").is_none());
    }

    #[test]
    fn find_binary_blank_slate_requires_velo_inference() {
        let base = std::env::temp_dir().join(format!("veloengine-findbin-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let old = base.join("gb10_inference");
        std::fs::write(&old, b"old").unwrap();
        assert!(find_binary(&base).is_none());
        let new = base.join("velo_inference");
        std::fs::write(&new, b"new").unwrap();
        assert_eq!(find_binary(&base).as_deref(), Some(new.as_path()));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn unified_bundle_update_flips_symlink_prunes_old_releases_and_checks_smoke() {
        let base = std::env::temp_dir().join(format!("veloengine-bundle-upd-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let share = base.join("share/veloengine");

        // Seed an older v0.8.9 dir + active v0.9.0 dir to verify automatic pruning of v0.8.9!
        let ancient_rel = share.join("releases/v0.8.9");
        std::fs::create_dir_all(ancient_rel.join("bin")).unwrap();
        std::fs::write(ancient_rel.join("bin/velo_inference"), b"#!/bin/sh\necho 0.8.9\n").unwrap();

        let old_rel = share.join("releases/v0.9.0");
        std::fs::create_dir_all(old_rel.join("bin")).unwrap();
        std::fs::create_dir_all(old_rel.join("lib")).unwrap();
        std::fs::write(old_rel.join("bin/velo_inference"), b"#!/bin/sh\necho 'VeloEngine 0.9.0'\n").unwrap();
        set_exec_mode(&old_rel.join("bin/velo_inference"));
        std::fs::write(old_rel.join("lib/libcublas.so.13"), b"v090-cublas").unwrap();
        atomic_symlink(&old_rel, &share.join("current")).unwrap();

        let bin_dir = base.join("bin");
        std::fs::create_dir_all(&bin_dir).unwrap();
        let link_exe = bin_dir.join("velo_inference");
        atomic_symlink(&share.join("current/bin/velo_inference"), &link_exe).unwrap();

        // 1) Broken binary failing `--version` smoke check MUST abort without touching `current`!
        let broken = base.join("unpacked_broken/veloengine");
        std::fs::create_dir_all(broken.join("bin")).unwrap();
        std::fs::write(broken.join("bin/velo_inference"), b"#!/bin/sh\nexit 127\n").unwrap();
        set_exec_mode(&broken.join("bin/velo_inference"));
        let err = apply_unpacked_update(&base.join("unpacked_broken"), &link_exe, "v0.9.1", true).unwrap_err();
        assert!(err.contains("smoke check"), "{err}");
        assert!(std::fs::read_to_string(&link_exe).unwrap().contains("0.9.0"));

        // 2) Valid x86_64-style bundle (with `lib/`) flips `current`, sets `prev = v0.9.0`, and prunes `v0.8.9`!
        let unpacked = base.join("unpacked/veloengine");
        std::fs::create_dir_all(unpacked.join("bin")).unwrap();
        std::fs::create_dir_all(unpacked.join("lib")).unwrap();
        std::fs::create_dir_all(unpacked.join("scripts")).unwrap();
        std::fs::write(unpacked.join("bin/velo_inference"), b"#!/bin/sh\necho 'VeloEngine 0.9.1'\n").unwrap();
        std::fs::write(unpacked.join("lib/libcublas.so.13"), b"v091-cublas").unwrap();
        std::fs::write(unpacked.join("scripts/run_tp_node.sh"), b"#!/bin/sh\n").unwrap();
        std::fs::write(unpacked.join("THIRD_PARTY_NOTICES.txt"), b"NVIDIA notice").unwrap();

        let rep = apply_unpacked_update(&base.join("unpacked"), &link_exe, "v0.9.1", true).unwrap();
        assert_eq!(rep.pruned_dirs, 1);
        assert!(!ancient_rel.exists(), "v0.8.9 must be auto-pruned");
        assert!(std::fs::read_to_string(&link_exe).unwrap().contains("0.9.1"));
        assert_eq!(std::fs::read(share.join("current/lib/libcublas.so.13")).unwrap(), b"v091-cublas");
        assert!(share.join("current/scripts/run_tp_node.sh").is_file());
        assert_eq!(std::fs::read(share.join("current/THIRD_PARTY_NOTICES.txt")).unwrap(), b"NVIDIA notice");
        assert!(std::fs::read_to_string(share.join("prev/bin/velo_inference")).unwrap().contains("0.9.0"));

        // 3) Valid aarch64-style lean bundle (NO `lib/`) also updates `<share>/releases/<tag>` cleanly & prunes `v0.9.0`!
        let unpacked_arm = base.join("unpacked_arm/veloengine");
        std::fs::create_dir_all(unpacked_arm.join("bin")).unwrap();
        std::fs::write(unpacked_arm.join("bin/velo_inference"), b"#!/bin/sh\necho 'VeloEngine 0.9.2'\n").unwrap();
        let rep2 = apply_unpacked_update(&base.join("unpacked_arm"), &link_exe, "v0.9.2", true).unwrap();
        assert_eq!(rep2.pruned_dirs, 1);
        assert!(!old_rel.exists(), "v0.9.0 must be auto-pruned once v0.9.2 makes v0.9.1 prev");
        assert!(std::fs::read_to_string(&link_exe).unwrap().contains("0.9.2"));
        assert!(std::fs::read_to_string(share.join("prev/bin/velo_inference")).unwrap().contains("0.9.1"));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn standalone_bundle_and_single_binary_updates_preserve_backups() {
        let base = std::env::temp_dir().join(format!("veloengine-standalone-upd-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);

        // 1. Standalone extracted bundle (bin/ + lib/)
        let app = base.join("app");
        std::fs::create_dir_all(app.join("bin")).unwrap();
        std::fs::create_dir_all(app.join("lib")).unwrap();
        let app_exe = app.join("bin/velo_inference");
        std::fs::write(&app_exe, b"#!/bin/sh\necho old\n").unwrap();
        std::fs::write(app.join("lib/libcublas.so.13"), b"old-so").unwrap();

        let unpacked_b = base.join("unp_bundle/veloengine");
        std::fs::create_dir_all(unpacked_b.join("bin")).unwrap();
        std::fs::create_dir_all(unpacked_b.join("lib")).unwrap();
        std::fs::write(unpacked_b.join("bin/velo_inference"), b"#!/bin/sh\necho new\n").unwrap();
        set_exec_mode(&unpacked_b.join("bin/velo_inference"));
        std::fs::write(unpacked_b.join("lib/libcublas.so.13"), b"new-so").unwrap();

        let rep = apply_unpacked_update(&base.join("unp_bundle"), &app_exe, "v0.9.1", true).unwrap();
        assert!(rep.bundle_note.is_some());
        assert!(std::fs::read_to_string(&app_exe).unwrap().contains("new"));
        assert!(std::fs::read_to_string(app_exe.with_extension("prev")).unwrap().contains("old"));
        assert_eq!(std::fs::read(app.join("lib/libcublas.so.13")).unwrap(), b"new-so");
        assert_eq!(std::fs::read(app.join("lib.prev/libcublas.so.13")).unwrap(), b"old-so");

        // 2. Standalone single-binary replacement
        let solo_dir = base.join("solo");
        std::fs::create_dir_all(&solo_dir).unwrap();
        let solo_exe = solo_dir.join("velo_inference");
        std::fs::write(&solo_exe, b"#!/bin/sh\necho arm-old\n").unwrap();
        let unp_solo = base.join("unp_solo/veloengine");
        std::fs::create_dir_all(unp_solo.join("bin")).unwrap();
        std::fs::write(unp_solo.join("bin/velo_inference"), b"#!/bin/sh\necho arm-new\n").unwrap();
        let rep2 = apply_unpacked_update(&base.join("unp_solo"), &solo_exe, "v0.9.1", true).unwrap();
        assert!(rep2.bundle_note.is_none());
        assert!(std::fs::read_to_string(&solo_exe).unwrap().contains("arm-new"));
        assert!(std::fs::read_to_string(solo_exe.with_extension("prev")).unwrap().contains("arm-old"));

        let _ = std::fs::remove_dir_all(&base);
    }
}
