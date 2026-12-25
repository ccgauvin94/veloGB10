//! Cross-Family Static Parity Guards (`#[cfg(test)]` only — 0 B binary / 0.00 ms runtime cost).
//!
//! Enforces eighteen cross-family invariants mechanically via `cargo test`:
//! 1. `ptx_local_spill_ratchet`: pins exact `.local` stack-frame kernel counts per built PTX module.
//! 2. `pdl_entry_all_families`: verifies `griddepcontrol.wait` in compiled PTX across all PDL modules.
//! 3. `no_raw_safetensors_reads_ratchet`: prevents new loaders from bypassing `crate::io::ShardReader`.
//! 4. `shared_module_flags_are_family_agnostic`: enforces family-agnostic CLI flags in shared modules.
//! 5. `universal_reasoning_opts_all_families`: verifies EVERY serving model family (including any
//!    newly added `src/<family>/serve/`) wires `crate::reasoning_opts`.
//! 6. `universal_request_opts_all_families`: verifies EVERY serving model family + shared `src/server/*`
//!    wires `crate::request_opts` (random seed, null-safe max_tokens, strict sampling/penalties, stops).
//! 7. `common_http_shell_and_nodelay_all_families`: verifies EVERY serving family wires the common
//!    HTTP shell (`apply_common_shell` / `create_router` / `serve_kit`), `/v1/models/*id`, and `tcp_nodelay(true)`.
//! 8. `eos_array_and_gen_config_all_families`: verifies EVERY serving family handles scalar+array EOS
//!    (`load_eos_token_ids` / `parse_eos_value` / `EosTokenIds` / `collect_eos`) and `generation_config.json`.
//! 9. `universal_logprobs_all_families`: verifies exact full-vocab `logprobs`, `top_logprobs`,
//!    `return_tokens_as_token_ids`, and secret-scrub withholding across all families.
//! 10. `universal_kv_occupancy_metrics_all_families`: verifies Prometheus KV occupancy gauges.
//! 11. `all_built_ptx_modules_covered_by_ratchets`: verifies every `.ptx` emitted by `build.rs` is
//!     registered in the spill ratchet and PDL coverage list.
//! 12. `universal_kv_vmm_and_nvfp4_all_families`: verifies every serving family wires both VMM lazy
//!     KV paging and `--kv-cache nvfp4`.
//! 13. `oncelock_kernels_retain_cuda_device_arc`: verifies every `OnceLock<*Kernels>` holder retains
//!     a `CudaDevice` handle so primary CUDA contexts cannot drop before cached module handles.
//! 14. `multi_variant_attn_kind_exhaustive_match`: prevents non-exhaustive `AttnKind` equality checks
//!     from silently skipping new attention variants inside KV/VMM/prefix code.
//! 15. `no_direct_stdout_print_in_serve_hot_paths`: ratchets direct `println!`/`eprintln!` in
//!     `src/*/serve/` to enforce non-blocking `crate::logq` logging.
//! 16. `sampled_speculation_not_greedy_gated`: prevents silently gating speculation behind greedy-only checks.
//! 17. `universal_usage_cached_tokens_all_families`: verifies EVERY serving model family reports
//!     OpenAI `usage.prompt_tokens_details.cached_tokens` and updates `velogb10_prompt_tokens_cached_total`.
//! 18. `universal_max_lanes_32_all_families`: verifies EVERY serving model family supports up to
//!     32 concurrent lanes, wires pre-flight UMA/KV OOM fit checks, and avoids `.unwrap()`/`.expect()`
//!     on KV/state allocations.
//! 19. `tp_lockstep_collectives_and_negative_control`: Verified-Coding (`arXiv:2612.16993`) static
//!     TP collective deadlock guard (forbids rank-gated or wall-clock-gated `all_reduce`/`reduce_scatter`/
//!     `all_gather` inside `src/*/model/` & `src/*/tp/`) + negative-control mutation proof.

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::{Path, PathBuf};

    fn repo_root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
    }

    fn split_ptx_entries(ptx: &str) -> Vec<(String, &str)> {
        let mut out = Vec::new();
        let needle = ".visible .entry ";
        let idxs: Vec<usize> = ptx.match_indices(needle).map(|(i, _)| i).collect();
        for (k, &start) in idxs.iter().enumerate() {
            let end = idxs.get(k + 1).copied().unwrap_or(ptx.len());
            let body = &ptx[start..end];
            let rest = &body[needle.len()..];
            let name: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                out.push((name, body));
            }
        }
        out
    }

    const PTX_SPILL_BASELINE: &[(&str, usize)] = &[
        ("gpu_batch.ptx", 33),
        ("gpu_batch_b3.ptx", 33),
        ("gpu_kernels.ptx", 1),
        ("gpu_dsv4.ptx", 0),
        ("gpu_dsv4_attn.ptx", 0),
        ("gpu_dsv4_comp.ptx", 0),
        ("gpu_dflash.ptx", 0),
        ("gpu_dspark.ptx", 0),
        ("gpu_vision.ptx", 0),
        ("mxfp4_bench.ptx", 0),
        ("gpu_mxfp4.ptx", 2),
        ("gpu_mxfp4_moe.ptx", 0),
        ("gpu_w4a4.ptx", 1),
        ("exl3_bench.ptx", 8),
        ("gpu_naive.ptx", 3),
        ("gpu_naive_draft.ptx", 1),
        ("gpu_dsv41.ptx", 32),
        ("gpu_fp4l.ptx", 0),
        ("gpu_inkling2.ptx", 32),
        ("gpu_gemma4.ptx", 0),
        ("gpu_ling32.ptx", 0),
        ("gpu_glm53.ptx", 0),
        ("gpu_ergo.ptx", 0),
        ("gpu_minicpm5.ptx", 0),
        ("gpu_flint.ptx", 0),
        ("gpu_kimi31.ptx", 0),
        ("gpu_hidraft.ptx", 0),
        ("gpu_nemochonk.ptx", 0),
        ("gpu_hy4.ptx", 0),
        ("gpu_muse_glimmer.ptx", 0),
    ];

    const PDL_SUITES: &[(&str, usize, &[&str])] = &[
        ("gpu_naive.ptx", 50, &["nv_kernel_build_id"]),
        ("gpu_naive_draft.ptx", 20, &["nd_kernel_build_id"]),
        ("gpu_gemma4.ptx", 50, &["g4_kernel_build_id"]),
        ("gpu_ling32.ptx", 50, &[]),
        ("gpu_glm53.ptx", 65, &[]),
        ("gpu_flint.ptx", 60, &[]),
        ("gpu_muse_glimmer.ptx", 55, &[]),
        ("gpu_inkling2.ptx", 100, &[]),
        ("gpu_ergo.ptx", 100, &[]),
        ("gpu_minicpm5.ptx", 70, &[]),
        ("gpu_kimi31.ptx", 75, &[]),
        ("gpu_hidraft.ptx", 9, &[]),
        ("gpu_nemochonk.ptx", 50, &[]),
        ("gpu_hy4.ptx", 100, &[]),
        ("gpu_fp4l.ptx", 20, &["kernel_build_id"]),
        (
            "gpu_dsv41.ptx",
            100,
            &[
                "d41x_xc_clock",
                "d41x_xc_ctx_layout",
                "d41x_md_sizes",
                "d41x_mp_sizes",
                "d41x_dw_sizes",
                "d41x_l2_paced",
                "d41x_dd_sizes",
                "d41x_mc_sizes",
                "d41_idx_abi",
            ],
        ),
    ];

    /// Guard 1: Every compiled PTX module in `build.rs` has an exact ratcheted ceiling on kernels
    /// declaring `.local` memory (register spills or dynamically-indexed local arrays).
    /// Counts may only decrease (and tightening the baseline locks the win permanently).
    #[test]
    fn ptx_local_spill_ratchet() {
        let ptx_dir = repo_root().join("src/ptx");
        let baseline = PTX_SPILL_BASELINE;

        let mut regressions = Vec::new();
        let mut improvements = Vec::new();
        for &(file, max_allowed) in baseline {
            let path = ptx_dir.join(file);
            let txt = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("missing built PTX {}: {e}", path.display()));
            let entries = split_ptx_entries(&txt);
            assert!(
                !entries.is_empty(),
                "{file}: found 0 .visible .entry kernels — PTX parser broken"
            );
            let local_kernels: Vec<String> = entries
                .into_iter()
                .filter(|(_, body)| body.contains(".local ") || body.contains(".local\t"))
                .map(|(name, _)| name)
                .collect();
            if local_kernels.len() > max_allowed {
                regressions.push(format!(
                    "{file}: {} kernels with .local (max {max_allowed}) -> {:?}",
                    local_kernels.len(),
                    &local_kernels[..local_kernels.len().min(6)]
                ));
            } else if local_kernels.len() < max_allowed {
                improvements.push(format!(
                    "{file}: {} -> {} (tighten baseline in src/parity_guards.rs!)",
                    max_allowed,
                    local_kernels.len()
                ));
            }
        }
        assert!(
            regressions.is_empty(),
            "PTX .local spill regression detected:\n  {}",
            regressions.join("\n  ")
        );
        assert!(
            improvements.is_empty(),
            "PTX .local spill count IMPROVED — tighten baseline in src/parity_guards.rs to lock it in:\n  {}",
            improvements.join("\n  ")
        );
    }

    /// Guard 2: Every `__global__` kernel across all PDL-enabled PTX modules must emit
    /// `griddepcontrol.wait` in compiled PTX (catching both direct and macro-expanded kernels),
    /// unless explicitly listed in the small probe/metadata exempt list.
    #[test]
    fn pdl_entry_all_families() {
        let ptx_dir = repo_root().join("src/ptx");
        let suites = PDL_SUITES;

        let mut violations = Vec::new();
        let mut stale = Vec::new();
        for &(file, min_kernels, exempt) in suites {
            let txt = std::fs::read_to_string(ptx_dir.join(file))
                .unwrap_or_else(|e| panic!("read {file}: {e}"));
            let entries = split_ptx_entries(&txt);
            assert!(
                entries.len() >= min_kernels,
                "{file}: found only {} kernels (expected >= {min_kernels})",
                entries.len()
            );
            let exempt_set: BTreeSet<&str> = exempt.iter().copied().collect();
            let mut missing_set: BTreeSet<String> = BTreeSet::new();
            for (name, body) in entries {
                if !body.contains("griddepcontrol.wait") {
                    if !exempt_set.contains(name.as_str()) {
                        violations.push(format!("{file}: {name}"));
                    }
                    missing_set.insert(name);
                }
            }
            for &ex in exempt {
                if !missing_set.contains(ex) {
                    stale.push(format!("{file}: {ex}"));
                }
            }
        }
        assert!(
            violations.is_empty(),
            "Kernels missing PDL `griddepcontrol.wait`:\n  {}",
            violations.join("\n  ")
        );
        assert!(
            stale.is_empty(),
            "Stale PDL exemptions (kernel now has wait or was removed — prune list):\n  {}",
            stale.join("\n  ")
        );
    }

    fn walk_rs(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                walk_rs(&p, out);
            } else if p.extension().and_then(|e| e.to_str()) == Some("rs") {
                out.push(p);
            }
        }
    }

    /// Guard 3: Prevents new runtime weight loaders from reading `.safetensors` files via raw
    /// `SafeTensors::deserialize` / `std::fs::read` instead of `crate::io::ShardReader`.
    /// Existing legacy/drafter/offline-tool files sit on an exact shrinking allow-list.
    #[test]
    fn no_raw_safetensors_reads_ratchet() {
        let src_dir = repo_root().join("src");
        let mut files = Vec::new();
        walk_rs(&src_dir, &mut files);
        files.sort();

        // Exact allow-list of non-test files currently calling `SafeTensors::deserialize` directly.
        // Shrink this list as remaining drafter/legacy loaders move to `crate::io::ShardReader`.
        let allowed: BTreeSet<&str> = [
            "src/cli/probe_df2_round.rs",
            "src/cli/quantize.rs",
            "src/cli/stq.rs",
            "src/dflash.rs",
            "src/dflash2/load.rs",
            "src/dflash2/round/state.rs",
            "src/dspark/load.rs",
            "src/dsv4_convert.rs",
            "src/dsv4_load.rs",
            "src/gpu/load.rs",
            "src/inkling2/actq/probe.rs",
            "src/model.rs",
            "src/naive/cpu.rs",
            "src/naive/drafter_cpu.rs",
            "src/naive/drafter_gpu.rs",
        ]
        .into_iter()
        .collect();

        let mut found: BTreeSet<String> = BTreeSet::new();
        for p in files {
            let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if fname == "tests.rs" || fname.ends_with("_tests.rs") || fname == "parity_guards.rs" {
                continue;
            }
            let rel = p
                .strip_prefix(repo_root())
                .unwrap()
                .to_string_lossy()
                .to_string();
            let txt = std::fs::read_to_string(&p).unwrap_or_default();
            let code = txt.split("#[cfg(test)]").next().unwrap_or(&txt);
            let has_raw = code.lines().any(|l| {
                let t = l.trim_start();
                !t.starts_with("//") && t.contains("SafeTensors::deserialize")
            });
            if has_raw {
                found.insert(rel);
            }
        }

        let new_violators: Vec<&String> = found
            .iter()
            .filter(|r| !allowed.contains(r.as_str()))
            .collect();
        let stale: Vec<&&str> = allowed
            .iter()
            .filter(|a| !found.contains(**a))
            .collect();
        assert!(
            new_violators.is_empty(),
            "New raw SafeTensors::deserialize loader(s) bypass crate::io::ShardReader: {new_violators:?}"
        );
        assert!(
            stale.is_empty(),
            "Stale SafeTensors allow-list entries (migrated to ShardReader — remove to lock in!): {stale:?}"
        );
    }

    /// Guard 4: Enforces family-agnostic CLI flags in shared/neutral modules — no new family-prefixed
    /// CLI flag (`opt!("dsv41-...")`, `opt!("naive-...")`, etc.) may be read inside shared transport,
    /// server, cluster, scheduling, or I/O modules outside the shrinking legacy alias allow-list.
    #[test]
    fn shared_module_flags_are_family_agnostic() {
        let shared_paths = [
            "src/server",
            "src/reasoning_opts.rs",
            "src/net",
            "src/cluster",
            "src/kelly_sched.rs",
            "src/elastic_pool.rs",
            "src/shard_plan.rs",
            "src/exl3.rs",
            "src/cuda_graph.rs",
            "src/uma_mem.rs",
            "src/dsv41/tp/rdma.rs",
        ];
        let prefixes = [
            "dsv41-",
            "naive-",
            "gemma4-",
            "glm53-",
            "ling32-",
            "flint-",
            "muse-",
            "kimi31-",
            "inkling2-",
            "ergo-",
            "minicpm5-",
            "exl3-",
            "fp4l-",
        ];

        // Legacy family-prefixed flags currently read inside shared `dsv41/tp/rdma.rs` (tracked for
        // Tier-1 neutral aliasing `--wire-bf16`, `--dual-rail`, etc.).
        let allowed: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::from([(
            "src/dsv41/tp/rdma.rs",
            [
                "dsv41-dual-rail",
                "dsv41-dual-rail-min-kib",
                "dsv41-tp-pipe-min-kib",
                "dsv41-tp4-pipe-min-kib",
                "dsv41-tp4-rsag-min-kib",
                "dsv41-tp4-single-kib",
                "dsv41-tp8-rsag-min-kib",
                "dsv41-wire-bf16",
                "dsv41-xchg-trace",
            ]
            .into_iter()
            .collect(),
        )]);

        let mut files = Vec::new();
        for sp in shared_paths {
            let p = repo_root().join(sp);
            if p.is_dir() {
                walk_rs(&p, &mut files);
            } else if p.is_file() {
                files.push(p);
            }
        }
        files.sort();

        let mut found: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for p in files {
            let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if fname == "tests.rs" || fname.ends_with("_tests.rs") {
                continue;
            }
            let rel = p
                .strip_prefix(repo_root())
                .unwrap()
                .to_string_lossy()
                .to_string();
            let txt = std::fs::read_to_string(&p).unwrap_or_default();
            let code = txt.split("#[cfg(test)]").next().unwrap_or(&txt);
            for line in code.lines() {
                let t = line.trim_start();
                if t.starts_with("//") {
                    continue;
                }
                let mut rest = t;
                while let Some(pos) = rest.find("opt!(\"") {
                    rest = &rest[pos + 6..];
                    if let Some(end) = rest.find('"') {
                        let flag = &rest[..end];
                        if prefixes.iter().any(|pfx| flag.starts_with(pfx)) {
                            found.entry(rel.clone()).or_default().insert(flag.to_string());
                        }
                        rest = &rest[end + 1..];
                    }
                }
            }
        }

        let mut violations = Vec::new();
        for (file, flags) in &found {
            let ok = allowed.get(file.as_str());
            for fl in flags {
                if !ok.is_some_and(|s| s.contains(fl.as_str())) {
                    violations.push(format!("{file}: opt!(\"{fl}\")"));
                }
            }
        }
        let mut stale = Vec::new();
        for (file, flags) in &allowed {
            let got = found.get(*file);
            for fl in flags {
                if !got.is_some_and(|s| s.contains(*fl)) {
                    stale.push(format!("{file}: opt!(\"{fl}\")"));
                }
            }
        }
        assert!(
            violations.is_empty(),
            "Shared module reads family-prefixed CLI flag:\n  {}",
            violations.join("\n  ")
        );
        assert!(
            stale.is_empty(),
            "Legacy shared-module flag allow-list entry retired — prune in src/parity_guards.rs:\n  {}",
            stale.join("\n  ")
        );
    }

    /// Guard 5: Every serving model family (including shared `src/server/*` AND every `src/<family>/serve/`
    /// directory discovered dynamically on disk) MUST wire `crate::reasoning_opts` in non-test code so
    /// numeric `reasoning_effort: 0`, `"0"`, `"none"`, `"off"`, `"thinking"`, `"reasoning"`, and CLI
    /// `--reasoning-effort` / `--thinking` defaults are never forgotten on existing or future families.
    #[test]
    fn universal_reasoning_opts_all_families() {
        let root = repo_root();

        // 1. Shared OpenAI HTTP serving stack (`nvfp4_trunk`, `exl3_fp4l`, `naive`) must wire `reasoning_opts::`.
        for rel in [
            "src/server/mod.rs",
            "src/server/chat_params.rs",
            "src/server/tokenize.rs",
            "src/exl3_serve/builder.rs",
            "src/cli/serve.rs",
        ] {
            let txt = std::fs::read_to_string(root.join(rel))
                .unwrap_or_else(|e| panic!("read {rel}: {e}"));
            let code = txt.split("#[cfg(test)]").next().unwrap_or(&txt);
            assert!(
                code.contains("reasoning_opts::"),
                "{rel}: missing `reasoning_opts::` wiring (required for universal reasoning_effort=0 / thinking support)"
            );
        }

        // 2. Discover EVERY `src/<family>/serve` directory automatically so any newly added model family
        //    is caught immediately if it forgets to wire `crate::reasoning_opts`.
        let src_dir = root.join("src");
        let mut serve_families: Vec<String> = Vec::new();
        for ent in std::fs::read_dir(&src_dir).expect("read src/").flatten() {
            let p = ent.path();
            if p.is_dir() && p.join("serve").is_dir() {
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    serve_families.push(name.to_string());
                }
            }
        }
        serve_families.sort();
        assert!(
            serve_families.len() >= 9,
            "expected >= 9 per-family src/*/serve trees, found {serve_families:?}"
        );

        let mut missing = Vec::new();
        for fam in &serve_families {
            let mut files = Vec::new();
            walk_rs(&src_dir.join(fam), &mut files);
            let wired = files.iter().any(|f| {
                let fname = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if fname == "tests.rs" || fname.ends_with("_tests.rs") {
                    return false;
                }
                let txt = std::fs::read_to_string(f).unwrap_or_default();
                let code = txt.split("#[cfg(test)]").next().unwrap_or(&txt);
                code.lines().any(|l| {
                    let t = l.trim_start();
                    !t.starts_with("//") && t.contains("reasoning_opts::")
                })
            });
            if !wired {
                missing.push(fam.clone());
            }
        }
        assert!(
            missing.is_empty(),
            "Serving model family tree(s) missing `crate::reasoning_opts::` wiring: {missing:?}.\n\
             Every serving family MUST route reasoning_effort (including numeric 0 / \"0\" / \"none\" / \"off\"),\n\
             thinking, reasoning, enable_thinking, and CLI --reasoning-effort/--thinking through crate::reasoning_opts."
        );
    }

    fn discover_serve_families() -> Vec<String> {
        let src_dir = repo_root().join("src");
        let mut serve_families: Vec<String> = Vec::new();
        for ent in std::fs::read_dir(&src_dir).expect("read src/").flatten() {
            let p = ent.path();
            if p.is_dir() && p.join("serve").is_dir() {
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    serve_families.push(name.to_string());
                }
            }
        }
        serve_families.sort();
        assert!(
            serve_families.len() >= 10,
            "expected >= 10 per-family src/*/serve trees, found {serve_families:?}"
        );
        serve_families
    }

    fn strip_cfg_test_and_comments(src: &str) -> String {
        let mut out = String::with_capacity(src.len());
        let mut skipping_item = false;
        let mut brace_depth: usize = 0;
        let mut saw_open_brace = false;
        let mut raw_hashes: Option<usize> = None;

        let scan_braces = |s: &str,
                           depth: &mut usize,
                           saw_open: &mut bool,
                           skipping: &mut bool,
                           raw_h: &mut Option<usize>| {
            let b = s.as_bytes();
            let mut i = 0usize;
            while i < b.len() {
                if let Some(nh) = *raw_h {
                    if b[i] == b'"' && b[i + 1..].iter().take(nh).all(|&c| c == b'#')
                        && b.len() - (i + 1) >= nh
                    {
                        *raw_h = None;
                        i += 1 + nh;
                        continue;
                    }
                    i += 1;
                    continue;
                }
                if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
                    break;
                }
                if b[i] == b'r' {
                    let mut j = i + 1;
                    while j < b.len() && b[j] == b'#' {
                        j += 1;
                    }
                    if j < b.len() && b[j] == b'"' && (i == 0 || !b[i - 1].is_ascii_alphanumeric()) {
                        *raw_h = Some(j - (i + 1));
                        i = j + 1;
                        continue;
                    }
                }
                if b[i] == b'"' {
                    i += 1;
                    while i < b.len() {
                        if b[i] == b'\\' {
                            i += 2;
                            continue;
                        }
                        if b[i] == b'"' {
                            i += 1;
                            break;
                        }
                        i += 1;
                    }
                    continue;
                }
                if b[i] == b'\'' {
                    if i + 3 < b.len() && b[i + 1] == b'\\' && b[i + 3] == b'\'' {
                        i += 4;
                        continue;
                    }
                    if i + 2 < b.len() && b[i + 1] != b'\'' && b[i + 2] == b'\'' {
                        i += 3;
                        continue;
                    }
                }
                match b[i] {
                    b'{' => {
                        *depth += 1;
                        *saw_open = true;
                    }
                    b'}' => {
                        *depth = depth.saturating_sub(1);
                    }
                    b';' if !*saw_open => {
                        *skipping = false;
                    }
                    _ => {}
                }
                i += 1;
            }
            if *saw_open && *depth == 0 {
                *skipping = false;
                *saw_open = false;
            }
        };

        for line in src.lines() {
            let trimmed = line.trim();
            if skipping_item {
                if raw_hashes.is_none() && trimmed.starts_with("//") {
                    continue;
                }
                scan_braces(
                    line,
                    &mut brace_depth,
                    &mut saw_open_brace,
                    &mut skipping_item,
                    &mut raw_hashes,
                );
                continue;
            }
            if trimmed.starts_with("//") {
                continue;
            }
            if trimmed.starts_with("#[cfg(test)]") {
                skipping_item = true;
                brace_depth = 0;
                saw_open_brace = false;
                raw_hashes = None;
                let rest = trimmed.trim_start_matches("#[cfg(test)]").trim();
                if !rest.is_empty() {
                    scan_braces(
                        rest,
                        &mut brace_depth,
                        &mut saw_open_brace,
                        &mut skipping_item,
                        &mut raw_hashes,
                    );
                }
                continue;
            }
            out.push_str(line);
            out.push('\n');
        }
        out
    }

    fn non_test_tree_contains_any(dir: &Path, needles: &[&str]) -> bool {
        let mut files = Vec::new();
        walk_rs(dir, &mut files);
        files.iter().any(|f| {
            let fname = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if fname == "tests.rs" || fname.ends_with("_tests.rs") {
                return false;
            }
            let txt = std::fs::read_to_string(f).unwrap_or_default();
            let code = strip_cfg_test_and_comments(&txt);
            needles.iter().any(|n| code.contains(n))
        })
    }

    /// Guard 6: Every serving model family + shared `src/server/*` MUST wire `crate::request_opts::`
    /// so random seeds, null-safe `max_completion_tokens`/`max_tokens`, strict sampling/penalties,
    /// `n` validation, `stop` parsing, and `generation_config.json` defaults never drift per family.
    #[test]
    fn universal_request_opts_all_families() {
        let root = repo_root();
        for rel in [
            "src/server/chat.rs",
            "src/server/completions.rs",
            "src/server/helpers.rs",
            "src/exl3_serve/builder.rs",
            "src/qwen.rs",
        ] {
            let txt = std::fs::read_to_string(root.join(rel))
                .unwrap_or_else(|e| panic!("read {rel}: {e}"));
            let code = strip_cfg_test_and_comments(&txt);
            assert!(
                code.contains("request_opts::"),
                "{rel}: missing `request_opts::` wiring"
            );
        }
        let mut missing = Vec::new();
        for fam in discover_serve_families() {
            if !non_test_tree_contains_any(&root.join("src").join(&fam), &["request_opts::"]) {
                missing.push(fam);
            }
        }
        assert!(
            missing.is_empty(),
            "Serving model family tree(s) missing `crate::request_opts::` wiring: {missing:?}"
        );
    }

    /// Guard 7: Every serving model family MUST wire the shared HTTP shell (`apply_common_shell`
    /// or `crate::server::create_router`), wildcard `/v1/models/*id`, and `tcp_nodelay(true)`.
    #[test]
    fn common_http_shell_and_nodelay_all_families() {
        let root = repo_root();
        let mut missing_shell = Vec::new();
        let mut missing_model_one = Vec::new();
        let mut missing_nodelay = Vec::new();
        for fam in discover_serve_families() {
            let dir = root.join("src").join(&fam).join("serve");
            if !non_test_tree_contains_any(
                &dir,
                &["apply_common_shell", "crate::server::create_router", "serve_kit::serve_http"],
            ) {
                missing_shell.push(fam.clone());
            }
            if !non_test_tree_contains_any(
                &dir,
                &["/v1/models/*id", "crate::server::create_router", "serve_kit::serve_http"],
            ) {
                missing_model_one.push(fam.clone());
            }
            if !non_test_tree_contains_any(&dir, &["tcp_nodelay(true)", "serve_kit::serve_http"]) {
                missing_nodelay.push(fam);
            }
        }
        assert!(missing_shell.is_empty(), "Families missing common HTTP shell: {missing_shell:?}");
        assert!(missing_model_one.is_empty(), "Families missing /v1/models/*id route: {missing_model_one:?}");
        assert!(missing_nodelay.is_empty(), "Families missing tcp_nodelay(true): {missing_nodelay:?}");
    }

    /// Guard 8: Every serving model family MUST handle multi-EOS arrays (`load_eos_token_ids`,
    /// `parse_eos_value`, `stop_token_ids`, `collect_eos`, or `EosTokenIds`) and `generation_config.json`
    /// sampling defaults (`load_gen_sampling_defaults` or `generation_config.json`).
    #[test]
    fn eos_array_and_gen_config_all_families() {
        let root = repo_root();
        let mut missing_eos = Vec::new();
        let mut missing_gen = Vec::new();
        for fam in discover_serve_families() {
            let dir = root.join("src").join(&fam);
            if !non_test_tree_contains_any(
                &dir,
                &[
                    "load_eos_token_ids",
                    "parse_eos_value",
                    "stop_token_ids",
                    "collect_eos",
                    "EosTokenIds",
                ],
            ) {
                missing_eos.push(fam.clone());
            }
            if !non_test_tree_contains_any(
                &dir,
                &["load_gen_sampling_defaults", "generation_config.json"],
            ) {
                missing_gen.push(fam);
            }
        }
        assert!(missing_eos.is_empty(), "Families missing scalar+array EOS handling: {missing_eos:?}");
        assert!(missing_gen.is_empty(), "Families missing generation_config.json sampling defaults: {missing_gen:?}");
    }

    /// Guard 9: Every serving model family + shared `src/server/*` MUST wire exact full-vocab
    /// `logprobs` & `top_logprobs` via `crate::request_opts::` (`parse_chat_logprobs`,
    /// `parse_completion_logprobs`, `gate_logprobs_with_scrub`, `return_tokens_as_token_ids` +
    /// `completion_logprobs_json_ex`) so no family silently returns `logprobs: null`, drops
    /// `return_tokens_as_token_ids`, or bypasses `--scrub-tool-secrets` withholding.
    #[test]
    fn universal_logprobs_all_families() {
        let root = repo_root();
        for rel in ["src/server/chat.rs", "src/server/completions.rs"] {
            let txt = std::fs::read_to_string(root.join(rel))
                .unwrap_or_else(|e| panic!("read {rel}: {e}"));
            let code = strip_cfg_test_and_comments(&txt);
            assert!(
                code.contains("logprobs_gate")
                    && (code.contains("chat_logprobs_param") || code.contains("completion_logprobs_param")),
                "{rel}: missing logprobs + scrub-gate wiring"
            );
            if rel.ends_with("completions.rs") {
                assert!(
                    code.contains("return_tokens_as_token_ids") && code.contains("completion_logprobs_json_ex"),
                    "{rel}: missing return_tokens_as_token_ids wiring"
                );
            }
        }
        let mut missing = Vec::new();
        let mut missing_token_ids = Vec::new();
        for fam in discover_serve_families() {
            let dir = root.join("src").join(&fam);
            let uses_shared_http = non_test_tree_contains_any(&dir, &["crate::server::create_router"]);
            let ok = if uses_shared_http {
                non_test_tree_contains_any(&dir, &["logprobs", "nv_log_softmax_top21"])
            } else {
                non_test_tree_contains_any(
                    &dir,
                    &[
                        "gate_logprobs_with_scrub",
                        "parse_chat_logprobs",
                        "parse_completion_logprobs",
                    ],
                )
            };
            if !ok {
                missing.push(fam.clone());
            }
            if !uses_shared_http
                && !(non_test_tree_contains_any(&dir, &["parse_return_tokens_as_token_ids"])
                    && non_test_tree_contains_any(&dir, &["completion_logprobs_json_ex"]))
            {
                missing_token_ids.push(fam);
            }
        }
        assert!(
            missing.is_empty(),
            "Serving model family tree(s) missing universal logprobs + scrub-gate wiring: {missing:?}"
        );
        assert!(
            missing_token_ids.is_empty(),
            "Serving model family tree(s) missing `/v1/completions` `return_tokens_as_token_ids` wiring: {missing_token_ids:?}"
        );
    }

    /// Guard 10: Every serving model family MUST wire the shared Prometheus KV occupancy and
    /// allocation gauges (`metrics::kv_pool_init`, `metrics::kv_pool_add_bytes`, `metrics::kv_publish`).
    #[test]
    fn universal_kv_occupancy_metrics_all_families() {
        let root = repo_root();
        let mut missing = Vec::new();
        for fam in discover_serve_families() {
            let dir = root.join("src").join(&fam);
            let has_init = non_test_tree_contains_any(&dir, &["metrics::kv_pool_init"]);
            let has_bytes = non_test_tree_contains_any(&dir, &["metrics::kv_pool_add_bytes"]);
            let has_pub = non_test_tree_contains_any(&dir, &["metrics::kv_publish"]);
            if !(has_init && has_bytes && has_pub) {
                missing.push(format!("{fam} (init={has_init}, bytes={has_bytes}, publish={has_pub})"));
            }
        }
        assert!(
            missing.is_empty(),
            "Serving model family tree(s) missing universal KV occupancy /metrics gauges: {missing:?}"
        );
    }

    /// Guard 11: Every `.ptx` artifact built by `build.rs` MUST be tracked in `PTX_SPILL_BASELINE`
    /// (Guard 1) AND either in `PDL_SUITES` (Guard 2) or in the explicit non-PDL legacy/bench allow-list.
    #[test]
    fn all_built_ptx_modules_covered_by_ratchets() {
        let brs = std::fs::read_to_string(repo_root().join("build.rs")).expect("read build.rs");
        let code = strip_cfg_test_and_comments(&brs);
        let mut built: BTreeSet<String> = BTreeSet::new();
        let mut rest = code.as_str();
        while let Some(q0) = rest.find('"') {
            rest = &rest[q0 + 1..];
            let Some(q1) = rest.find('"') else { break };
            let lit = &rest[..q1];
            if lit.ends_with(".ptx")
                && !lit.contains('/')
                && lit.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
            {
                built.insert(lit.to_string());
            }
            rest = &rest[q1 + 1..];
        }
        assert!(built.len() >= 25, "expected >= 25 .ptx outputs in build.rs, got {}", built.len());

        let spill_set: BTreeSet<&str> = PTX_SPILL_BASELINE.iter().map(|(f, _)| *f).collect();
        let missing_spill: Vec<&String> = built.iter().filter(|f| !spill_set.contains(f.as_str())).collect();
        let stale_spill: Vec<&&str> = spill_set.iter().filter(|f| !built.contains(**f)).collect();
        assert!(
            missing_spill.is_empty(),
            "PTX module(s) built by build.rs missing from PTX_SPILL_BASELINE (Guard 1): {missing_spill:?}"
        );
        assert!(
            stale_spill.is_empty(),
            "Stale PTX_SPILL_BASELINE entry not built by build.rs: {stale_spill:?}"
        );

        let pdl_set: BTreeSet<&str> = PDL_SUITES.iter().map(|(f, _, _)| *f).collect();
        let non_pdl_exempt: BTreeSet<&str> = [
            "exl3_bench.ptx",
            "gpu_batch.ptx",
            "gpu_batch_b3.ptx",
            "gpu_dflash.ptx",
            "gpu_dspark.ptx",
            "gpu_dsv4.ptx",
            "gpu_dsv4_attn.ptx",
            "gpu_dsv4_comp.ptx",
            "gpu_kernels.ptx",
            "gpu_mxfp4.ptx",
            "gpu_mxfp4_moe.ptx",
            "gpu_vision.ptx",
            "gpu_w4a4.ptx",
            "mxfp4_bench.ptx",
        ]
        .into_iter()
        .collect();
        let uncovered_pdl: Vec<&String> = built
            .iter()
            .filter(|f| !pdl_set.contains(f.as_str()) && !non_pdl_exempt.contains(f.as_str()))
            .collect();
        assert!(
            uncovered_pdl.is_empty(),
            "New PTX module(s) must be added to PDL_SUITES (Guard 2): {uncovered_pdl:?}"
        );
    }

    /// Guard 12: Every serving model family MUST wire both CUDA VMM lazy KV paging (`PlanePool` /
    /// `KvVmm` + `alias_fork` / `privatize_past` + `kv_vmm::bind_notice`) AND `--kv-cache nvfp4`.
    #[test]
    fn universal_kv_vmm_and_nvfp4_all_families() {
        let root = repo_root();
        let mut missing_vmm = Vec::new();
        let mut missing_nvfp4 = Vec::new();
        for fam in discover_serve_families() {
            let dir = root.join("src").join(&fam);
            let has_pool = non_test_tree_contains_any(&dir, &["PlanePool::from_opts", "PlanePool::new", "KvVmm"]);
            let has_cow = non_test_tree_contains_any(
                &dir,
                &["alias_fork", "privatize_past", "privatize_with_evict"],
            );
            let has_notice = non_test_tree_contains_any(&dir, &["kv_vmm::bind_notice", "kv_vmm::note_tp_role"]);
            if !(has_pool && has_cow && has_notice) {
                missing_vmm.push(format!("{fam} (pool={has_pool}, cow={has_cow}, notice={has_notice})"));
            }
            if !non_test_tree_contains_any(
                &dir,
                &["\"nvfp4\"", "kv_nvfp4", "Nvfp4", "NvFp4", "e2m1_round"],
            ) {
                missing_nvfp4.push(fam);
            }
        }
        assert!(
            missing_vmm.is_empty(),
            "Serving model family tree(s) missing CUDA VMM lazy KV pool wiring: {missing_vmm:?}"
        );
        assert!(
            missing_nvfp4.is_empty(),
            "Serving model family tree(s) missing --kv-cache nvfp4 wiring: {missing_nvfp4:?}"
        );
    }

    /// Guard 13: Every `OnceLock<*Kernels>` holder under `src/*/gpu*.rs` MUST retain a `CudaDevice`
    /// (`Arc<CudaDevice>` or `PtxModule`) field so the CUDA primary context cannot drop before
    /// process-lifetime cached kernel handles.
    #[test]
    fn oncelock_kernels_retain_cuda_device_arc() {
        let root = repo_root();
        let mut checked = 0usize;
        let mut violations = Vec::new();
        for fam in discover_serve_families() {
            let mut files = Vec::new();
            let gpu_dir = root.join("src").join(&fam).join("gpu");
            if gpu_dir.is_dir() {
                walk_rs(&gpu_dir, &mut files);
            }
            let gpu_file = root.join("src").join(&fam).join("gpu.rs");
            if gpu_file.is_file() {
                files.push(gpu_file);
            }
            for f in files {
                let txt = std::fs::read_to_string(&f).unwrap_or_default();
                let code = strip_cfg_test_and_comments(&txt);
                let Some(pos) = code.find("OnceLock<") else { continue };
                let after = &code[pos + "OnceLock<".len()..];
                let ty: String = after
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if !ty.ends_with("Kernels") {
                    continue;
                }
                checked += 1;
                let needle = format!("struct {ty}");
                let Some(spos) = code.find(&needle) else { continue };
                let Some(open) = code[spos..].find('{') else { continue };
                let Some(close) = code[spos + open..].find('}') else { continue };
                let body = &code[spos + open..spos + open + close];
                if !body.contains("CudaDevice") && !body.contains("PtxModule") {
                    violations.push(format!("{} ({ty})", f.strip_prefix(root).unwrap().display()));
                }
            }
        }
        assert!(checked >= 8, "expected >= 8 OnceLock<*Kernels> structs, checked {checked}");
        assert!(
            violations.is_empty(),
            "OnceLock<*Kernels> struct(s) missing Arc<CudaDevice> / PtxModule owner (primary-context drop-order hazard): {violations:?}"
        );
    }

    /// Guard 14: Prevents non-exhaustive `AttnKind` equality checks (`== AttnKind::Dsa` / `!= AttnKind::Dsa`)
    /// from silently bypassing KV/VMM/prefix logic when a 3rd attention variant (e.g. `AttnKind::Full`)
    /// is added to a multi-attention engine.
    #[test]
    fn multi_variant_attn_kind_exhaustive_match() {
        let root = repo_root();
        let mut files = Vec::new();
        walk_rs(&root.join("src/naive"), &mut files);
        files.sort();

        // Detect how many variants `enum AttnKind` currently defines.
        let cfg_txt = std::fs::read_to_string(root.join("src/naive/config.rs"))
            .expect("read src/naive/config.rs");
        let cfg_code = strip_cfg_test_and_comments(&cfg_txt);
        let enum_pos = cfg_code.find("enum AttnKind").expect("enum AttnKind");
        let open = cfg_code[enum_pos..].find('{').unwrap();
        let close = cfg_code[enum_pos + open..].find('}').unwrap();
        let variant_count = cfg_code[enum_pos + open + 1..enum_pos + open + close]
            .lines()
            .filter(|l| {
                let t = l.trim();
                !t.is_empty() && !t.starts_with('#')
            })
            .count();

        // Exact shrinking allow-list for binary (`Swa | Dsa`) KV/VMM/prefix sites.
        // The moment `AttnKind` gains a 3rd variant (`variant_count >= 3`), EVERY KV/VMM/prefix
        // equality check against `AttnKind::Dsa` becomes a hard error — use exhaustive `match` or `is_global()`.
        let kv_vmm_files = [
            "src/naive/model/load.rs",
            "src/naive/serve/engine.rs",
            "src/naive/stage.rs",
        ];
        let binary_baseline: BTreeMap<&str, usize> = BTreeMap::from([
            ("src/naive/model/load.rs", 4),
            ("src/naive/serve/engine.rs", 3),
            ("src/naive/stage.rs", 2),
        ]);

        let mut violations = Vec::new();
        for rel in kv_vmm_files {
            let txt = std::fs::read_to_string(root.join(rel)).expect("read naive file");
            let code = strip_cfg_test_and_comments(&txt);
            let hits: Vec<String> = code
                .lines()
                .filter(|l| l.contains("== AttnKind::Dsa") || l.contains("!= AttnKind::Dsa")
                    || l.contains("== super::config::AttnKind::Dsa")
                    || l.contains("!= super::config::AttnKind::Dsa"))
                .map(|l| l.trim().to_string())
                .collect();
            let max_allowed = if variant_count >= 3 {
                // Only indexer-specific checks (`let idx = ...`, `if c.attn[l] == AttnKind::Dsa` for indexer)
                // should match `Dsa`; VMM/KV/prefix must use exhaustive `match` or `is_global()`.
                1
            } else {
                *binary_baseline.get(rel).unwrap_or(&0)
            };
            if hits.len() > max_allowed {
                violations.push(format!(
                    "{rel}: {} non-exhaustive AttnKind::Dsa checks (max {max_allowed} for {variant_count} variants): {:?}",
                    hits.len(),
                    &hits[..hits.len().min(3)]
                ));
            }
        }
        assert!(
            violations.is_empty(),
            "Non-exhaustive AttnKind::Dsa check(s) in KV/VMM/prefix path (use exhaustive match or AttnKind::is_global()):\n  {}",
            violations.join("\n  ")
        );
    }

    /// Guard 15: Prevents blocking `println!`/`eprintln!` calls in serving loops (`src/*/serve/`),
    /// enforcing non-blocking `crate::logq` / `crate::dprintln!` outside the shrinking legacy allow-list.
    #[test]
    fn no_direct_stdout_print_in_serve_hot_paths() {
        let root = repo_root();
        let allowed_files: BTreeSet<&str> = [
            "src/dsv41/serve/engine.rs",
            "src/dsv41/serve/mod.rs",
            "src/naive/serve/engine.rs",
            "src/naive/serve/flags.rs",
            "src/naive/serve/head.rs",
            "src/naive/serve/loops.rs",
        ]
        .into_iter()
        .collect();

        let mut violations = Vec::new();
        for fam in discover_serve_families() {
            let mut files = Vec::new();
            walk_rs(&root.join("src").join(&fam).join("serve"), &mut files);
            for f in files {
                let fname = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if fname == "tests.rs" || fname.ends_with("_tests.rs") || fname == "probes.rs" {
                    continue;
                }
                let rel = f.strip_prefix(root).unwrap().to_string_lossy().to_string();
                let txt = std::fs::read_to_string(&f).unwrap_or_default();
                let code = strip_cfg_test_and_comments(&txt);
                let has_print = code.lines().any(|l| {
                    let bytes = l.as_bytes();
                    let matches_macro = |needle: &str| {
                        l.match_indices(needle).any(|(idx, _)| {
                            idx == 0
                                || !(bytes[idx - 1].is_ascii_alphanumeric() || bytes[idx - 1] == b'_')
                        })
                    };
                    matches_macro("println!(") || matches_macro("eprintln!(")
                });
                if has_print && !allowed_files.contains(rel.as_str()) {
                    violations.push(rel);
                }
            }
        }
        assert!(
            violations.is_empty(),
            "Direct println!/eprintln! in serving tree (use crate::dprintln! / crate::logq): {violations:?}"
        );
    }

    /// Guard 16: Prevents silently gating speculative decoding or fast paths behind greedy-only
    /// predicates (`is_pure_greedy()`). Existing legitimate sampled-branch dispatchers sit on an
    /// exact allow-list.
    #[test]
    fn sampled_speculation_not_greedy_gated() {
        let root = repo_root();
        let allowed_files: BTreeSet<&str> = [
            "src/kimi31/serve/batched.rs",
            "src/kimi31/serve/mod.rs",
            "src/kimi31/serve/sample.rs",
        ]
        .into_iter()
        .collect();

        let mut files = Vec::new();
        walk_rs(&root.join("src"), &mut files);
        let mut violations = Vec::new();
        for f in files {
            let fname = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if fname == "tests.rs" || fname.ends_with("_tests.rs") || fname == "parity_guards.rs" {
                continue;
            }
            let rel = f.strip_prefix(root).unwrap().to_string_lossy().to_string();
            let txt = std::fs::read_to_string(&f).unwrap_or_default();
            let code = strip_cfg_test_and_comments(&txt);
            if code.contains("is_pure_greedy") && !allowed_files.contains(rel.as_str()) {
                violations.push(rel);
            }
        }
        assert!(
            violations.is_empty(),
            "New is_pure_greedy() gate found — ensure sampled (temperature > 0) fast paths remain enabled: {violations:?}"
        );
    }

    /// Guard 17: Every serving model family + shared `src/server/*` MUST emit OpenAI
    /// `usage.prompt_tokens_details.cached_tokens` (wired to real prefix-cache / VMM-fork reuse)
    /// and update `velogb10_prompt_tokens_cached_total` (`record_prompt_tokens_cached` or `TokEvent::Admitted`),
    /// so external harnesses never observe `0%` cached input when the prefix cache is actively hitting.
    #[test]
    fn universal_usage_cached_tokens_all_families() {
        let root = repo_root();
        for rel in [
            "src/server/chat.rs",
            "src/server/chat_stream.rs",
            "src/server/completions.rs",
            "src/server/mod.rs",
        ] {
            let txt = std::fs::read_to_string(root.join(rel))
                .unwrap_or_else(|e| panic!("read {rel}: {e}"));
            let code = strip_cfg_test_and_comments(&txt);
            assert!(
                code.contains("prompt_tokens_details") && code.contains("cached_tokens"),
                "{rel}: missing `prompt_tokens_details.cached_tokens` usage reporting"
            );
        }

        let mut missing_usage = Vec::new();
        let mut missing_metric = Vec::new();
        for fam in discover_serve_families() {
            let dir = root.join("src").join(&fam);
            let uses_shared_http = non_test_tree_contains_any(&dir, &["crate::server::create_router"]);
            if uses_shared_http {
                if !non_test_tree_contains_any(&dir, &["TokEvent::Admitted"]) {
                    missing_usage.push(format!("{fam} (missing TokEvent::Admitted)"));
                }
            } else {
                let has_ptd = non_test_tree_contains_any(&dir, &["\"prompt_tokens_details\""]);
                let has_ct = non_test_tree_contains_any(&dir, &["\"cached_tokens\""]);
                if !(has_ptd && has_ct) {
                    missing_usage.push(format!("{fam} (prompt_tokens_details={has_ptd}, cached_tokens={has_ct})"));
                }
                if !non_test_tree_contains_any(&dir, &["record_prompt_tokens_cached"]) {
                    missing_metric.push(fam);
                }
            }
        }
        assert!(
            missing_usage.is_empty(),
            "Serving model family tree(s) missing `usage.prompt_tokens_details.cached_tokens` wiring: {missing_usage:?}"
        );
        assert!(
            missing_metric.is_empty(),
            "Serving model family tree(s) missing `metrics::record_prompt_tokens_cached` wiring: {missing_metric:?}"
        );
    }

    /// Guard 18: Every serving model family (all `src/*/serve/` trees + `batch` + `exl3_serve`)
    /// MUST support up to 32 concurrent lanes, wire upfront pre-flight UMA/KV OOM fit checks before
    /// bulk allocation, and avoid `.unwrap()`/`.expect()` panics on `alloc_zeros` allocations.
    #[test]
    fn universal_max_lanes_32_all_families() {
        let root = repo_root();
        let mut trees: Vec<String> = discover_serve_families();
        trees.push("batch".to_string());
        trees.push("exl3_serve".to_string());
        trees.sort();
        trees.dedup();
        assert!(
            trees.len() >= 11,
            "expected >= 11 serving trees, found {trees:?}"
        );

        let cap_patterns = [
            "MAX_LANES: usize = 32",
            "SERVE_MAX_LANES: usize = 32",
            "EXL3_MAX_LANES: usize = 32",
        ];
        let oom_patterns = [
            "check_boot_kv_fit",
            "apply_memory_fit",
            "memwatch::mem_available_bytes",
        ];

        let mut missing_cap32 = Vec::new();
        let mut missing_oom_check = Vec::new();
        let mut alloc_panics = Vec::new();

        for fam in &trees {
            let dir = root.join("src").join(fam);
            if !non_test_tree_contains_any(&dir, &cap_patterns) {
                missing_cap32.push(fam.clone());
            }
            if !non_test_tree_contains_any(&dir, &oom_patterns) {
                missing_oom_check.push(fam.clone());
            }

            let mut files = Vec::new();
            walk_rs(&dir, &mut files);
            for f in files {
                let fname = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if fname == "tests.rs" || fname.ends_with("_tests.rs") || fname.ends_with("_test.rs") {
                    continue;
                }
                let rel = f.strip_prefix(root).unwrap().to_string_lossy().to_string();
                let txt = std::fs::read_to_string(&f).unwrap_or_default();
                let code = strip_cfg_test_and_comments(&txt);
                for (ln, line) in code.lines().enumerate() {
                    if line.contains("alloc_zeros") && (line.contains(".unwrap(") || line.contains(".expect(")) {
                        alloc_panics.push(format!("{rel}:{}: {}", ln + 1, line.trim()));
                    }
                }
            }
        }

        // Also enforce zero `alloc_zeros` `.unwrap()`/`.expect(` in shared recurrent/KV `src/gpu/state.rs`.
        let state_rel = "src/gpu/state.rs";
        let state_txt = std::fs::read_to_string(root.join(state_rel)).expect("read src/gpu/state.rs");
        let state_code = strip_cfg_test_and_comments(&state_txt);
        for (ln, line) in state_code.lines().enumerate() {
            if line.contains("alloc_zeros") && (line.contains(".unwrap(") || line.contains(".expect(")) {
                alloc_panics.push(format!("{state_rel}:{}: {}", ln + 1, line.trim()));
            }
        }

        assert!(
            missing_cap32.is_empty(),
            "Serving family tree(s) missing 32-lane cap (`*MAX_LANES: usize = 32`): {missing_cap32:?}"
        );
        assert!(
            missing_oom_check.is_empty(),
            "Serving family tree(s) missing upfront pre-flight OOM/UMA check (`check_boot_kv_fit` / `Fit::check` / `memwatch`): {missing_oom_check:?}"
        );
        assert!(
            alloc_panics.is_empty(),
            "Non-test `alloc_zeros` with `.unwrap()`/`.expect()` found (must propagate OOM Result cleanly):\n  {}",
            alloc_panics.join("\n  ")
        );
    }

    /// Verified-Coding (`arXiv:2612.16993`) static TP collective deadlock scanner:
    /// inspects a Rust source string (with `#[cfg(test)]` & comments stripped) for two classic
    /// multi-rank deadlock antipatterns:
    ///   1. Single-line rank-gated collectives (`if ...rank == 0 { ... all_reduce/reduce_scatter/all_gather ... }`).
    ///   2. Wall-clock-gated collectives (`if ...elapsed() ... { ... all_reduce/reduce_scatter/all_gather ... }`).
    fn scan_tp_collective_deadlocks(rel: &str, code: &str) -> Result<(), Vec<String>> {
        let collectives = [".all_reduce(", ".all_reduce_bf16", ".all_reduce_f32", ".reduce_scatter", ".all_gather_bytes(", ".all_to_all_bf16("];
        let mut hits = Vec::new();
        let lines: Vec<&str> = code.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            if !collectives.iter().any(|c| trimmed.contains(c)) {
                continue;
            }
            // Skip method definitions (`fn all_reduce(...)`)
            if trimmed.starts_with("pub fn ") || trimmed.starts_with("fn ") {
                continue;
            }
            // Check same line and immediate enclosing `if` guard (1 line above) for rank-0-only or wall-clock gating.
            let prev = if i > 0 { lines[i - 1].trim() } else { "" };
            let window = format!("{prev} {trimmed}");
            let rank_gated = (window.contains("if ") && (window.contains("rank == 0") || window.contains("rank != 0")))
                && !window.contains("world");
            let clock_gated = window.contains("if ")
                && (window.contains(".elapsed()") || window.contains("Instant::now()"));
            if rank_gated {
                hits.push(format!("{rel}:{}: rank-gated TP collective deadlock: {}", i + 1, trimmed));
            }
            if clock_gated {
                hits.push(format!("{rel}:{}: wall-clock-gated TP collective deadlock: {}", i + 1, trimmed));
            }
        }
        if hits.is_empty() { Ok(()) } else { Err(hits) }
    }

    /// Guard 19 (B-Tier #16 Verified-Coding, `arXiv:2612.16993`):
    /// 1. Scans all non-test `src/*/model/` and `src/*/tp/` files for rank-gated or wall-clock-gated
    ///    TP collectives (deadlock hazard across TP=2/3/4/6/8).
    /// 2. Verifies every TP transport `src/*/tp/xport.rs` exposes `abort_code` / `check` health gates.
    /// 3. Runs negative-control mutations proving the scanner rejects synthetic rank-gated & clock-gated deadlocks.
    #[test]
    fn tp_lockstep_collectives_and_negative_control() {
        // Negative-control mutations FIRST: prove the detector cannot pass vacuously!
        let bad_rank = "if rank == 0 {\n    xport.all_reduce(&dev, st, ptr, n)?;\n}\n";
        assert!(
            scan_tp_collective_deadlocks("synthetic_rank.rs", bad_rank).is_err(),
            "negative control failed: rank-gated collective was not caught"
        );
        let bad_clock = "if t0.elapsed().as_millis() > 5 { xport.reduce_scatter_bf16(&dev, st, ptr, h, &blk)?; }\n";
        assert!(
            scan_tp_collective_deadlocks("synthetic_clock.rs", bad_clock).is_err(),
            "negative control failed: wall-clock-gated collective was not caught"
        );
        let good_spmd = "if xport.world > 1 {\n    xport.all_reduce(&dev, st, ptr, n)?;\n}\n";
        assert!(
            scan_tp_collective_deadlocks("synthetic_good.rs", good_spmd).is_ok(),
            "clean SPMD collective should pass"
        );

        let root = repo_root();
        let src_dir = root.join("src");
        let mut violations = Vec::new();
        let mut xports_missing_abort = Vec::new();

        for ent in std::fs::read_dir(&src_dir).expect("read src/").flatten() {
            let path = ent.path();
            if !path.is_dir() {
                continue;
            }
            for sub in ["model", "tp"] {
                let sdir = path.join(sub);
                if !sdir.is_dir() {
                    continue;
                }
                let mut files = Vec::new();
                walk_rs(&sdir, &mut files);
                for f in files {
                    let fname = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if fname == "tests.rs" || fname.ends_with("_tests.rs") || fname.ends_with("_test.rs") {
                        continue;
                    }
                    let rel = f.strip_prefix(root).unwrap().to_string_lossy().to_string();
                    let txt = std::fs::read_to_string(&f).unwrap_or_default();
                    let code = strip_cfg_test_and_comments(&txt);
                    if let Err(mut errs) = scan_tp_collective_deadlocks(&rel, &code) {
                        violations.append(&mut errs);
                    }
                    if sub == "tp" && fname == "xport.rs" && code.contains("RdmaXport") {
                        if !(code.contains("abort_code") || code.contains("fn check(")) {
                            xports_missing_abort.push(rel);
                        }
                    }
                }
            }
        }

        assert!(
            violations.is_empty(),
            "TP collective lockstep deadlock violations:\n  {}",
            violations.join("\n  ")
        );
        assert!(
            xports_missing_abort.is_empty(),
            "TP RDMA transports missing abort_code/check health gate: {xports_missing_abort:?}"
        );
    }

    /// Guard: no non-test launch site may hardcode `GB10_SMS` (48 SMs); all grid/split-K sizing
    /// must query runtime `crate::gpu::device_sm_count()` so kernels scale across 48-SM GB10 and
    /// 84..188+-SM discrete Blackwell GPUs from one shared source tree.
    #[test]
    fn no_hardcoded_gb10_sm_caps() {
        let root = repo_root().join("src");
        let mut files = Vec::new();
        walk_rs(&root, &mut files);
        let mut violations = Vec::new();
        for f in files {
            let fname = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if fname == "tests.rs" || fname.ends_with("_tests.rs") || fname.ends_with("_test.rs") {
                continue;
            }
            let rel = f.strip_prefix(&root).unwrap().to_string_lossy().to_string();
            // Allowed: fallback definition in `gpu/mod.rs` and the `sms > GB10_SMS` threshold check in `gpu/gemm_policy.rs`.
            if rel == "gpu/mod.rs" || rel == "gpu/gemm_policy.rs" || rel == "parity_guards.rs" {
                continue;
            }
            let txt = std::fs::read_to_string(&f).unwrap_or_default();
            let code = strip_cfg_test_and_comments(&txt);
            if code.contains("GB10_SMS") {
                violations.push(rel);
            }
        }
        assert!(
            violations.is_empty(),
            "Hardcoded `GB10_SMS` found in production launch code (use `crate::gpu::device_sm_count()` instead): {violations:?}"
        );
    }
}
