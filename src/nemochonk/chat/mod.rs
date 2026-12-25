//! `nemochonk::chat` — Native Tekken v15 tokenizer, v15 chat/tool/`[MODEL_SETTINGS]` renderer
//! (routed through `crate::reasoning_opts`), and token-ID streaming parser.

pub mod parser;
pub mod tekken;
pub mod template;

pub use parser::{generate_call_id, NemoChonkParsedToolCall, NemoChonkStreamDelta, NemoChonkStreamParser};
pub use tekken::{
    split_tekken_pieces, TekkenImageConfig, TekkenModelSettingsSpec, TekkenSpecialIds,
    TekkenStreamDecoder, TekkenTokenizer,
};
pub use template::{
    compute_image_grid, extract_model_settings_schema, render_chat_prompt,
    resolve_v15_reasoning_setting, to_python_json, NemoChonkChunk, NemoChonkMessage,
    NemoChonkRenderedPrompt, NemoChonkToolCall, NemoChonkToolDef,
};
