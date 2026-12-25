//! `muse_glimmer::chat` — Meta Muse-Glimmer-1.5 Harmony channel framing
//! (`<|start|>... to=self|commentary|user|<tool><|message|>...<|eom|>/<|eot|>`),
//! `<atem:function_calls>` XML-regex tool parsing, universal `crate::reasoning_opts`,
//! multimodal image/video placeholder extraction, and `to=self`-aware JSON Schema FSM guard.

pub mod parse;
pub mod request;
pub mod special;
