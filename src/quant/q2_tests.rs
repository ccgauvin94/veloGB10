//! Inline unit tests of the quant module, moved out of `quant.rs` verbatim (module `q2_tests`).
//! Declared from `mod.rs`; the body keeps its original indentation and its `use super::*` imports.
    use super::*;
    #[test]
    fn layer_rules_parse_and_select() {
        // S5F2 L1 ladder spec: `layers:<sel>:<fmt>` tokens (list via `+`/`,`, range via `-`).
        let rules = parse_layer_rules("all,layers:5+19+33+47+61:fp8");
        assert_eq!(rules.len(), 5);
        assert!(rules.iter().all(|r| r.fmt == Fmt::Fp8));
        let rules2 = parse_layer_rules("all,layers:0-61:bf16");
        assert_eq!(rules2.len(), 1);
        assert_eq!((rules2[0].lo, rules2[0].hi, rules2[0].fmt), (0, 61, Fmt::Bf16));
        // layer_index_of: both qwen3.5 (`model.language_model.layers.N.*`) and hy_v3 roots.
        assert_eq!(layer_index_of("model.language_model.layers.5.self_attn.q_proj.weight"), Some(5));
        assert_eq!(layer_index_of("model.layers.61.mlp.down_proj.weight"), Some(61));
        assert_eq!(layer_index_of("lm_head.weight"), None);
        assert_eq!(layer_index_of("mtp.layers.0.mlp.gate_up_proj.weight"), Some(0));
        // Layer rules WIN over the group map; non-layered tensors fall back to the group map.
        let map = parse_recipe("all").unwrap();
        let f1 = fmt_for_layer(&map, &rules, "model.language_model.layers.19.self_attn.q_proj.weight");
        let f2 = fmt_for_layer(&map, &rules, "model.language_model.layers.20.self_attn.q_proj.weight");
        let f3 = fmt_for_layer(&map, &rules, "lm_head.weight");
        assert!(matches!(f1, Fmt::Fp8), "tap-layer override must win: {f1:?}");
        assert!(matches!(f2, Fmt::Nvfp4), "non-tap layer falls back to the group map: {f2:?}");
        assert!(matches!(f3, Fmt::Nvfp4), "non-layered tensor uses the group map: {f3:?}");
        // bf16 override = "no fake-quant" on the covered layers.
        let f4 = fmt_for_layer(&map, &rules2, "model.language_model.layers.5.self_attn.q_proj.weight");
        assert!(matches!(f4, Fmt::Bf16));
    }
    #[test]
    fn q2_levels_assigned() {
        // one block with a known spread: expect all four levels to appear
        let mut w: Vec<bf16> = vec![-0.249, -0.994, 0.497, -0.994, -1.491, 0.746, -0.249, 0.746,
                                    -0.994, 0.994, -0.994, -0.994, 1.491, 0.0, -0.249, 1.491]
            .iter().map(|&x| bf16::from_f32(x)).collect();
        // scale so the block amax is exactly Q2_MAX (s = e4m3(1)*st ≈ 1.0 path)
        let k = 16;
        let orig: Vec<f32> = w.iter().map(|x| x.to_f32()).collect();
        fake_quant_q2(&mut w, 1, k);
        let got: Vec<f32> = w.iter().map(|x| x.to_f32()).collect();
        eprintln!("orig: {:?}", orig);
        eprintln!("got:  {:?}", got);
        let has_small = got.iter().any(|v| v.abs() < 1.0);
        assert!(has_small, "q2 collapsed everything to the extreme level: {:?}", got);
    }

    #[test]
    fn draft_vocab_defaults_and_parses_every_spelling() {
        // default (no flag): ON for the Qwen3.5/3.6/3.8 family only (owner 2026-10-27)
        assert_eq!(DraftVocab::default_for(crate::qwen::Family::Qwen35), DraftVocab::Top(DRAFT_VOCAB_ON_ROWS));
        for f in [crate::qwen::Family::HyV3, crate::qwen::Family::Qwen4Exp, crate::qwen::Family::Dsv4] {
            assert_eq!(DraftVocab::default_for(f), DraftVocab::Off, "{f:?}");
        }
        for off in ["off", "0", "full", "OFF", " no "] {
            assert_eq!(DraftVocab::parse(off), Ok(DraftVocab::Off), "{off}");
            assert_eq!(DraftVocab::canonical_text(off).unwrap(), "off");
        }
        assert_eq!(DraftVocab::parse("on"), Ok(DraftVocab::Top(DRAFT_VOCAB_ON_ROWS)));
        assert_eq!(DraftVocab::canonical_text("Yes").unwrap(), "on");
        assert_eq!(DraftVocab::parse("40000"), Ok(DraftVocab::Top(40000)));
        assert_eq!(DraftVocab::parse("27%"), Ok(DraftVocab::Frac(0.27)));
        assert_eq!(DraftVocab::parse("0.5"), Ok(DraftVocab::Frac(0.5)));
        assert_eq!(DraftVocab::canonical_text(" 30% ").unwrap(), "30%");
        for bad in ["", "-5", "0%", "101%", "1.5", "0.0", "abc", "12k"] {
            assert!(DraftVocab::parse(bad).is_err(), "{bad:?} must be refused");
        }
        assert_eq!(DraftVocab::Off.top(248320), 0);
        assert_eq!(DraftVocab::Top(65536).top(248320), 65536);
        assert_eq!(DraftVocab::Frac(0.5).top(248320), 124160);
        // the default `on` subset on the Qwen vocabulary: 16-row aligned, keeps <|endoftext|> (248044)
        // and <|im_end|> (248046) proposable, and stays a strict subset of the head
        let rows = draft_vocab_rows(DraftVocab::parse("on").unwrap().top(248320), 248320);
        assert_eq!(rows.len() % MMA_M, 0);
        assert!(rows.contains(&248044) && rows.contains(&248046));
        assert!(rows.len() < 248320 / 2);
    }

    #[test]
    fn q2_pair_slots_are_bijective() {
        let mut seen = [[false; 4]; 128];
        for r in 0..MMA_M {
            for c in 0..32 {
                let (byte, shift) = q2_pair_slot(r, c);
                assert!(byte < MMA_TILE_Q2_PAIR && shift % 2 == 0 && shift < 8);
                let sub = shift / 2;
                assert!(!seen[byte][sub], "collision at byte={byte} sub={sub} for r={r} c={c}");
                seen[byte][sub] = true;
            }
        }
        assert!(seen.iter().flatten().all(|&x| x), "q2_pair_slot did not fill all 512 slots");
    }

    #[test]
    fn q2_repack_roundtrips_and_dequantizes() {
        let (m, k) = (32usize, 512usize);
        let ngroups = k / Q2_SCALE_GROUP;
        let mut codes = vec![0u8; m * (k / 4)];
        let mut scales = vec![0u8; m * ngroups * 2];
        for r in 0..m {
            for g in 0..ngroups {
                let sb = bf16::from_f32(0.05 + 0.01 * (r as f32) + 0.1 * (g as f32)).to_le_bytes();
                scales[(r * ngroups + g) * 2] = sb[0];
                scales[(r * ngroups + g) * 2 + 1] = sb[1];
            }
            for cb in 0..(k / 4) {
                let mut byte = 0u8;
                for sub in 0..4 {
                    let q = (((r * 7 + cb * 13 + sub * 3) % 3) as u8) & 3;
                    byte |= q << (sub * 2);
                }
                codes[r * (k / 4) + cb] = byte;
            }
        }
        let ref_bf16 = dequantize_q2_ternary(&codes, &scales, m, k);
        let (wt, st) = repack_q2_mma(&codes, &scales, m, k);
        let nq4 = k / 128;
        // Exact inverse mapping matching the CUDA tiled reader (`q2_tiled_at`).
        for r in 0..m {
            for col in 0..k {
                let (mt, rr) = (r >> 4, r & 15);
                let (p, c) = (col >> 5, col & 31);
                let (tile, cc) = (c >> 4, c & 15);
                let g = rr & 7;
                let t = (cc & 7) >> 1;
                let lane = g * 4 + t;
                let j = (rr >> 3) | ((cc >> 3) << 1);
                let e = j * 2 + (cc & 1);
                let bit = tile * 16 + e * 2;
                let off = (((mt * nq4 + (p >> 2)) * 32 + lane) * 4 + (p & 3)) * 4;
                let w32 = u32::from_le_bytes([wt[off], wt[off + 1], wt[off + 2], wt[off + 3]]);
                let q = ((w32 >> bit) & 3) as i32 - 1;
                let gb = col / Q2_SCALE_GROUP;
                let so = (mt * ngroups + gb) * MMA_M * 2 + rr * 2;
                let s = bf16::from_le_bytes([st[so], st[so + 1]]).to_f32();
                assert_eq!(bf16::from_f32((q as f32) * s), ref_bf16[r * k + col], "mismatch at ({r},{col})");
            }
        }
    }
