//! Mistral v15 (Tekken v15 / InstructTokenizerV15) chat encoder for Mistral 5 Nano.
//!
//! Emits token IDs matching mistral-common >= 2.0.0rc1 directly:
//!   <s> [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
//!   [AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]            (at first user message if tools present)
//!   [MODEL_SETTINGS]{"json_schema": ..., "reasoning_effort": "..."}[/MODEL_SETTINGS]
//!   (for response_format json_object, json_schema is {"type":"object"} to match the shared
//!    crate::json_schema V1 object-only mask)
//!   [INST]...[/INST]
//!   [THINK]...[/THINK]...([TOOL_CALLS]name[ARGS]{...})</s>
//!   [TOOL_RESULTS]...[/TOOL_RESULTS]

use super::config::*;
use super::tok::TekkenTokenizer;
use super::vision::preproc::{
    process_image_url_cached, ImageProcessOptions, ProcessedImage,
};
use super::vision::{emit_image_placeholders, MAX_IMAGES_PER_REQUEST, MAX_TOTAL_PATCHES};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{Map, Value};

#[derive(Clone, Debug, Default)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

/// Ordered content part of a chat message. Text-only messages may leave `parts` empty
/// and use `content`; messages with images populate `parts` so image placeholders stay
/// at their exact position relative to surrounding text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContentPart {
    Text(String),
    ImageUrl(String),
}

#[derive(Clone, Debug, Default)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: String,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: String,
    pub parts: Vec<ContentPart>,
}

/// One processed image and its placeholder span in the encoded prompt.
#[derive(Clone, Debug)]
pub struct ChatImage {
    pub image: ProcessedImage,
    pub token_offset: usize,
    pub token_count: usize,
}

/// Encoded Mistral v15 prompt with processed images (empty for text-only).
#[derive(Clone, Debug, Default)]
pub struct EncodedChat {
    pub token_ids: Vec<u32>,
    pub images: Vec<ChatImage>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ResponseFormat {
    #[default]
    None,
    JsonObject,
    JsonSchema(String),
}

/// Maximum function name length accepted by the Mistral v15 OpenAI tool renderer and by the
/// output tool-call parser (bytes). Shared so request validation and output parsing agree.
pub const TOOL_NAME_MAX_LEN: usize = 64;

/// Python `json.dumps(obj, ensure_ascii=False)` compatible serializer (", " / ": "),
/// preserving object key order (serde_json `preserve_order` is enabled crate-wide).
pub fn py_json(v: &Value) -> String {
    let mut out = String::new();
    write_py_json(v, &mut out);
    out
}

fn write_py_string(s: &str, out: &mut String) {
    // CPython json.encoder with ensure_ascii=False: raw Unicode (including U+2028),
    // short escapes for \b \f \n \r \t, lowercase \u00xx for other C0 controls.
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Format a finite f64 like CPython's `float.__repr__` (what `json.dumps` emits for floats).
///
/// Differences from Rust's `{}` / serde_json's `Number` display:
///   * always keeps a decimal point in fixed notation (`1.0`, `-0.0`)
///   * switches to scientific notation for decimal exponent < -4 or >= 16
///   * scientific exponent always carries a sign and at least two digits (`1e-05`, `1e+20`)
fn py_float(x: f64) -> String {
    if !x.is_finite() {
        // JSON has no NaN/Inf; serde_json never constructs such a Number from valid JSON.
        return "null".to_string();
    }
    let neg = x.is_sign_negative();
    let abs = x.abs();
    let body = if abs == 0.0 {
        if neg {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        }
    } else {
        // Rust's LowerExp emits the shortest round-tripping decimal digits.
        let exp_repr = format!("{:e}", abs);
        let (mant, exp_str) = exp_repr.split_once('e').unwrap_or((&exp_repr, "0"));
        let exp: i32 = exp_str.parse().unwrap_or(0);
        let mut digits = String::with_capacity(mant.len());
        for c in mant.chars() {
            if c != '.' {
                digits.push(c);
            }
        }
        let fixed = if exp < -4 || exp >= 16 {
            None
        } else if exp >= 0 {
            let int_digits = exp as usize + 1;
            let mut s = String::new();
            if int_digits >= digits.len() {
                s.push_str(&digits);
                for _ in 0..(int_digits - digits.len()) {
                    s.push('0');
                }
                s.push_str(".0");
            } else {
                s.push_str(&digits[..int_digits]);
                s.push('.');
                s.push_str(&digits[int_digits..]);
            }
            Some(s)
        } else {
            let zeros = (-exp - 1) as usize;
            let mut s = String::from("0.");
            for _ in 0..zeros {
                s.push('0');
            }
            s.push_str(&digits);
            Some(s)
        };
        let unsigned = match fixed {
            Some(s) => s,
            None => {
                let mut s = String::new();
                s.push_str(&digits[..1]);
                if digits.len() > 1 {
                    s.push('.');
                    s.push_str(&digits[1..]);
                }
                s.push('e');
                s.push(if exp < 0 { '-' } else { '+' });
                let ae = exp.unsigned_abs();
                if ae < 10 {
                    s.push('0');
                }
                use std::fmt::Write as _;
                let _ = write!(s, "{ae}");
                s
            }
        };
        if neg {
            format!("-{unsigned}")
        } else {
            unsigned
        }
    };
    body
}

fn py_number(n: &serde_json::Number) -> String {
    if n.is_f64() {
        if let Some(f) = n.as_f64() {
            return py_float(f);
        }
    }
    if let Some(i) = n.as_i64() {
        return i.to_string();
    }
    if let Some(u) = n.as_u64() {
        return u.to_string();
    }
    n.to_string()
}

fn write_py_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&py_number(n)),
        Value::String(s) => write_py_string(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, item) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json(item, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            for (i, (k, val)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_string(k, out);
                out.push_str(": ");
                write_py_json(val, out);
            }
            out.push('}');
        }
    }
}

fn append_text(tok: &TekkenTokenizer, text: &str, out: &mut Vec<u32>) {
    if !text.is_empty() {
        tok.encode_bytes(text.as_bytes(), false, out);
    }
}

pub fn resolve_effort(
    requested: Option<&str>,
    tok: &TekkenTokenizer,
    default_effort: &str,
) -> Result<String> {
    let name = match requested {
        Some(s) => s.to_string(),
        None => {
            if default_effort.is_empty() {
                tok.default_effort.clone()
            } else {
                default_effort.to_string()
            }
        }
    };
    if tok.valid_efforts.iter().any(|v| v == &name) {
        return Ok(name);
    }
    bail!(
        "reasoning_effort '{}' is not supported by Mistral 5 Nano (supported: {})",
        name,
        tok.valid_efforts.join(", ")
    )
}

/// One validated OpenAI function-tool definition rendered in chonkengine's Mistral v15 wire
/// form. The `name` is kept alongside the rendered JSON so request handlers can implement
/// `tool_choice` filtering without re-parsing the payload.
#[derive(Clone, Debug)]
pub struct RenderedTool {
    pub name: String,
    pub json: String,
}

/// Validate OpenAI-request `tools` entries and render chonkengine's tool-definition JSON strings
/// in the exact key order {"type":"function","function":{"name","parameters","strict",["description"]}}.
///
/// `strict: true` is refused with a clear error: the chonkengine/Mistral v15 tool protocol
/// (inspected in `src/serve/openai_chat_request.cpp` + `translate.cpp`) always renders
/// `"strict": false` and rejects strict=true because function arguments are free-form tokens
/// without schema-guided decoding.
pub fn render_tool_definitions(tools: &Value) -> Result<Vec<RenderedTool>> {
    let Some(arr) = tools.as_array() else {
        bail!("tools must be an array");
    };
    let mut out = Vec::with_capacity(arr.len());
    for (tool_idx, item) in arr.iter().enumerate() {
        if !item.is_object() {
            bail!("tools[{tool_idx}] must be an object");
        }
        let Some(ty) = item.get("type").and_then(|x| x.as_str()) else {
            bail!("tools[{tool_idx}]: entries must contain a string type");
        };
        if ty != "function" {
            bail!("tools[{tool_idx}]: unsupported tool type '{ty}' (only 'function' is supported)");
        }
        let func = item
            .get("function")
            .filter(|x| x.is_object())
            .with_context(|| format!("tools[{tool_idx}]: function must be an object"))?;
        let name = func
            .get("name")
            .and_then(|x| x.as_str())
            .with_context(|| format!("tools[{tool_idx}]: function name must be a string"))?;
        if name.is_empty() || name.len() > TOOL_NAME_MAX_LEN {
            bail!("tools[{tool_idx}]: function name must match [A-Za-z0-9_-]{{1,64}}");
        }
        if !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
            bail!("tools[{tool_idx}]: function name must match [A-Za-z0-9_-]{{1,64}}");
        }
        // chonkengine defaults an absent/null parameters schema to an empty object schema.
        let default_params = serde_json::json!({"type": "object", "properties": {}});
        let params: &Value = match func.get("parameters") {
            None | Some(Value::Null) => &default_params,
            Some(v) if v.is_object() => v,
            Some(_) => bail!("tools[{tool_idx}]: function parameters must be a JSON object"),
        };
        let strict = match func.get("strict") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => bail!("function '{}': strict must be a boolean", name),
        };
        if strict {
            bail!(
                "strict tools are not supported (function '{}': strict=true); \
                 Mistral 5 Nano tool definitions require strict=false or an omitted strict flag",
                name
            );
        }
        let description = match func.get("description") {
            None | Some(Value::Null) => "",
            Some(Value::String(s)) => s.as_str(),
            Some(_) => bail!("function description must be a string"),
        };
        let mut function = Map::new();
        function.insert("name".into(), Value::String(name.to_string()));
        function.insert("parameters".into(), params.clone());
        function.insert("strict".into(), Value::Bool(false));
        if !description.is_empty() {
            function.insert("description".into(), Value::String(description.to_string()));
        }
        let mut obj = Map::new();
        obj.insert("type".into(), Value::String("function".into()));
        obj.insert("function".into(), Value::Object(function));
        out.push(RenderedTool {
            name: name.to_string(),
            json: py_json(&Value::Object(obj)),
        });
    }
    Ok(out)
}

/// Backwards-compatible string-only wrapper used by /tokenize and the chat request path.
pub fn render_tools_from_request(tools: &Value) -> Result<Vec<String>> {
    Ok(render_tool_definitions(tools)?.into_iter().map(|t| t.json).collect())
}

fn encode_available_tools(
    tok: &TekkenTokenizer,
    tool_jsons: &[String],
    out: &mut Vec<u32>,
) -> Result<()> {
    if tool_jsons.is_empty() {
        return Ok(());
    }
    let mut arr = Vec::with_capacity(tool_jsons.len());
    for raw in tool_jsons {
        // Rendered definitions are already Python-spaced JSON; re-serialize to match
        // chonkengine's parse -> dump_python_json round trip.
        let v: Value = serde_json::from_str(raw)
            .map_err(|e| anyhow!("invalid tool JSON: {e}"))?;
        arr.push(v);
    }
    out.push(TOK_BEGIN_TOOLS);
    append_text(tok, &py_json(&Value::Array(arr)), out);
    out.push(TOK_END_TOOLS);
    Ok(())
}

fn encode_model_settings(
    tok: &TekkenTokenizer,
    effort: &str,
    response_format: &ResponseFormat,
    out: &mut Vec<u32>,
) -> Result<()> {
    let mut settings = Map::new();
    match response_format {
        ResponseFormat::None => {}
        ResponseFormat::JsonObject => {
            // Shared `crate::json_schema` V1 masks `response_format: {"type":"json_object"}`
            // as an object-only schema (`compile_response_format`), so the prompt advertises
            // the same object-only schema. (chonkengine's template emits anyOf object/array;
            // we deliberately align the prompt setting with the enforced mask.)
            let mut schema = Map::new();
            schema.insert("type".into(), Value::String("object".into()));
            settings.insert("json_schema".into(), Value::Object(schema));
        }
        ResponseFormat::JsonSchema(raw) => {
            let v: Value = serde_json::from_str(raw).map_err(|e| {
                anyhow!("invalid response_format json_schema: {e}")
            })?;
            settings.insert("json_schema".into(), v);
        }
    }
    settings.insert("reasoning_effort".into(), Value::String(effort.to_string()));
    out.push(TOK_BEGIN_MODEL_SETTINGS);
    append_text(tok, &py_json(&Value::Object(settings)), out);
    out.push(TOK_END_MODEL_SETTINGS);
    Ok(())
}

fn encode_message_parts(
    tok: &TekkenTokenizer,
    msg: &ChatMessage,
    out: &mut Vec<u32>,
    images: &mut Vec<ChatImage>,
) -> Result<()> {
    if msg.parts.is_empty() {
        append_text(tok, &msg.content, out);
        return Ok(());
    }
    for part in &msg.parts {
        match part {
            ContentPart::Text(text) => append_text(tok, text, out),
            ContentPart::ImageUrl(url) => {
                if images.len() >= MAX_IMAGES_PER_REQUEST {
                    bail!("too many images in one request (maximum {MAX_IMAGES_PER_REQUEST})");
                }
                let img = process_image_url_cached(url, &ImageProcessOptions::default())
                    .map_err(|e| anyhow!("invalid image: {e:#}"))?;
                let total_patches: usize =
                    images.iter().map(|i| i.image.num_patches()).sum::<usize>() + img.num_patches();
                if total_patches > MAX_TOTAL_PATCHES {
                    bail!(
                        "request image patch count {total_patches} exceeds maximum {MAX_TOTAL_PATCHES}"
                    );
                }
                let token_offset = emit_image_placeholders(img.grid_h, img.grid_w, out)?;
                let token_count = img.num_image_tokens();
                images.push(ChatImage {
                    image: img,
                    token_offset,
                    token_count,
                });
            }
        }
    }
    Ok(())
}

/// Encode a Mistral v15 chat prompt, decoding/preprocessing image content parts and
/// emitting the `[IMG]` / `[IMG_BREAK]` / `[IMG_END]` placeholder sequence in order.
pub fn encode_chat_with_images(
    tok: &TekkenTokenizer,
    messages: &[ChatMessage],
    effort: Option<&str>,
    default_effort: &str,
    response_format: &ResponseFormat,
    tool_jsons: &[String],
) -> Result<EncodedChat> {
    if messages.is_empty() {
        bail!("messages must not be empty");
    }
    let effort = resolve_effort(effort, tok, default_effort)?;
    let mut out = Vec::with_capacity(256);
    let mut images: Vec<ChatImage> = Vec::new();
    out.push(TOK_BOS);
    let mut emitted_preamble = false;
    let mut emit_preamble = |out: &mut Vec<u32>| -> Result<()> {
        if emitted_preamble {
            return Ok(());
        }
        emitted_preamble = true;
        encode_available_tools(tok, tool_jsons, out)?;
        encode_model_settings(tok, &effort, response_format, out)?;
        Ok(())
    };
    for msg in messages {
        match msg.role.as_str() {
            "system" | "developer" => {
                out.push(TOK_BEGIN_SYSTEM);
                if msg.parts.is_empty() {
                    append_text(tok, &msg.content, &mut out);
                } else {
                    for part in &msg.parts {
                        match part {
                            ContentPart::Text(text) => append_text(tok, text, &mut out),
                            ContentPart::ImageUrl(_) => {
                                bail!("images are not supported in system messages")
                            }
                        }
                    }
                }
                out.push(TOK_END_SYSTEM);
            }
            "user" => {
                emit_preamble(&mut out)?;
                out.push(TOK_BEGIN_INST);
                encode_message_parts(tok, msg, &mut out, &mut images)?;
                out.push(TOK_END_INST);
            }
            "assistant" => {
                emit_preamble(&mut out)?;
                if !msg.reasoning_content.is_empty() {
                    out.push(TOK_BEGIN_THINK);
                    append_text(tok, &msg.reasoning_content, &mut out);
                    out.push(TOK_END_THINK);
                }
                if msg.parts.is_empty() {
                    if !msg.content.is_empty() {
                        append_text(tok, &msg.content, &mut out);
                    }
                } else {
                    for part in &msg.parts {
                        if let ContentPart::Text(text) = part {
                            append_text(tok, text, &mut out);
                        }
                    }
                }
                for tc in &msg.tool_calls {
                    out.push(TOK_TOOL_CALLS);
                    append_text(tok, &tc.name, &mut out);
                    out.push(TOK_ARGS);
                    let args_str = if tc.arguments_json.is_empty() {
                        "{}".to_string()
                    } else {
                        match serde_json::from_str::<Value>(&tc.arguments_json) {
                            Ok(v) => py_json(&v),
                            Err(_) => tc.arguments_json.clone(),
                        }
                    };
                    append_text(tok, &args_str, &mut out);
                }
                out.push(TOK_EOS);
            }
            "tool" => {
                emit_preamble(&mut out)?;
                out.push(TOK_BEGIN_TOOL_RESULTS);
                encode_message_parts(tok, msg, &mut out, &mut images)?;
                out.push(TOK_END_TOOL_RESULTS);
            }
            other => bail!("unsupported role: {other}"),
        }
    }
    emit_preamble(&mut out)?;
    Ok(EncodedChat { token_ids: out, images })
}

/// Text-only-compatible wrapper returning just the token ids.
pub fn encode_chat(
    tok: &TekkenTokenizer,
    messages: &[ChatMessage],
    effort: Option<&str>,
    default_effort: &str,
    response_format: &ResponseFormat,
    tool_jsons: &[String],
) -> Result<Vec<u32>> {
    Ok(encode_chat_with_images(
        tok,
        messages,
        effort,
        default_effort,
        response_format,
        tool_jsons,
    )?
    .token_ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_json_spacing() {
        let v: Value = serde_json::from_str(r#"{"b":[1,2,{"c":true}],"a":"x"}"#).unwrap();
        // serde_json::Value Map with preserve_order keeps parsed key order b then a
        assert_eq!(py_json(&v), r#"{"b": [1, 2, {"c": true}], "a": "x"}"#);
    }

    #[test]
    fn python_json_float_and_escape_parity() {
        // Expected strings measured from CPython json.dumps(..., ensure_ascii=False).
        let cases: &[(f64, &str)] = &[
            (1e-5, "1e-05"),
            (1e20, "1e+20"),
            (1.0, "1.0"),
            (-0.0, "-0.0"),
            (1e-4, "0.0001"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.2345678901234567e-5, "1.2345678901234568e-05"),
            (123.456, "123.456"),
            (0.1, "0.1"),
            (1e-7, "1e-07"),
            (1.5e20, "1.5e+20"),
        ];
        for (x, want) in cases {
            assert_eq!(py_float(*x), *want, "py_float({x:?})");
            assert_eq!(py_json(&serde_json::json!(*x)), *want, "json!({x:?})");
        }
        let v = serde_json::json!({"é": "a\u{0001}\n\t\"\\", "🚀": "x"});
        assert_eq!(
            py_json(&v),
            "{\"é\": \"a\\u0001\\n\\t\\\"\\\\\", \"🚀\": \"x\"}"
        );
        let v = serde_json::json!({"a": [1, 2, 3.0, -0.0, 1e-5, 1e20]});
        assert_eq!(
            py_json(&v),
            "{\"a\": [1, 2, 3.0, -0.0, 1e-05, 1e+20]}"
        );
        // Parsed JSON floats (Number stores floats only when a decimal/exponent is present).
        let parsed: Value =
            serde_json::from_str(r#"{"a": 1, "b": 1.0, "c": 1e-5, "d": 1e20}"#).unwrap();
        assert_eq!(
            py_json(&parsed),
            r#"{"a": 1, "b": 1.0, "c": 1e-05, "d": 1e+20}"#
        );
    }

    #[test]
    fn encoder_rejects_invalid_json_inputs() {
        let Some(tok) = test_tok() else { return };
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "Hi".into(),
            ..Default::default()
        }];
        let err = encode_chat(
            &tok,
            &msgs,
            Some("high"),
            "high",
            &ResponseFormat::None,
            &["{not json".to_string()],
        )
        .unwrap_err();
        assert!(err.to_string().contains("invalid tool JSON"), "{err}");
        let err = encode_chat(
            &tok,
            &msgs,
            Some("high"),
            "high",
            &ResponseFormat::JsonSchema("{not json".to_string()),
            &[],
        )
        .unwrap_err();
        assert!(err.to_string().contains("invalid response_format json_schema"), "{err}");
    }

    fn test_tok() -> Option<TekkenTokenizer> {
        for dir in [
            "/home/colin/work/velogb10",
            "/home/colin/velo-src",
            "/home/colin/models/NemoChonk-Nano-95B-A7B-Preview",
            "/mnt/data/model-archive/mistral-5-nano-95b-a7b-preview-mxfp4",
        ] {
            let p = std::path::Path::new(dir).join("tekken.json");
            if p.is_file() {
                return Some(TekkenTokenizer::load(std::path::Path::new(dir)).unwrap());
            }
        }
        None
    }

    #[test]
    fn reference_render_and_token_vectors() {
        let Some(tok) = test_tok() else { return };
        // Exact tokenizer vectors from reference tests/test_mistral_frontend.cpp.
        let check_eq = |text: &str, want: &[u32]| {
            let got = tok.encode(text, false);
            assert_eq!(got, want, "token mismatch for {text:?}");
        };
        check_eq("é", &[1346]);
        check_eq("e\u{0301}", &[1101, 6872]);
        check_eq("[INST]hello[/INST]", &[1091, 213975, 1093, 35909, 40002, 213975, 1093]);
        check_eq(
            "Hello, world! 1234567 12 123 1234",
            &[21424, 1044, 7451, 1033, 1032, 1049, 16557, 28299, 1032, 1690, 1032, 9768, 1032,
              1049, 16557],
        );
        check_eq(
            "   foo   bar\n\n  baz\r\n/",
            &[1256, 54714, 1256, 4754, 1266, 1032, 18895, 1013, 1010, 1047],
        );
        check_eq(
            "camelCase PascalCase ALLCAPS ALLCAPSLower",
            &[14088, 1314, 11723, 86731, 11723, 8644, 20674, 145048, 8644, 20674, 4610, 17190,
              3787],
        );
        check_eq(
            "https://example.com/a/b/c\n",
            &[3740, 2487, 14296, 2368, 13948, 7102, 5554, 1010],
        );
        check_eq(
            "{\"a\": 12345, \"b\": \"hello\\nworld\"}",
            &[3745, 1097, 1557, 1032, 1690, 20500, 1044, 1418, 1098, 1557, 1418, 35909, 2246,
              51482, 23665],
        );
        check_eq(
            "{\"a\": 12345, \"b\": \"hello\nworld\"}",
            &[3745, 1097, 1557, 1032, 1690, 20500, 1044, 1418, 1098, 1557, 1418, 35909, 1010,
              51482, 23665],
        );

        // Basic chat encoding matches mistral-common==2.0.0rc1 token-for-token (want_p1).
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "Hello!".into(),
            ..Default::default()
        }];
        let ids = encode_chat(&tok, &msgs, Some("high"), "high", &ResponseFormat::None, &[])
            .unwrap();
        assert_eq!(
            ids,
            vec![1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3,
                 21424, 1033, 4]
        );

        // System + Tools + ModelSettings + multi-turn (reference p2) decode back to the exact
        // reference rendered string (the reference p2 expected string uses the exact same tool
        // JSON wire form; note our render_tool_definitions key order is covered below).
        let msgs2 = vec![
            ChatMessage { role: "system".into(), content: "Be brief.".into(), ..Default::default() },
            ChatMessage { role: "user".into(), content: "First?".into(), ..Default::default() },
            ChatMessage { role: "assistant".into(), content: "One.".into(), ..Default::default() },
            ChatMessage { role: "user".into(), content: "Second?".into(), ..Default::default() },
        ];
        let tools = vec![
            r#"{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{}}}}"#.to_string(),
        ];
        let ids2 = encode_chat(
            &tok,
            &msgs2,
            Some("max"),
            "high",
            &ResponseFormat::None,
            &tools,
        )
        .unwrap();
        let rendered = tok.decode(&ids2, false);
        assert_eq!(
            rendered,
            r#"<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]First?[/INST]One.</s>[INST]Second?[/INST]"#
        );
    }

    #[test]
    fn model_settings_and_tool_choice_rendering() {
        let Some(tok) = test_tok() else { return };
        let user = vec![ChatMessage {
            role: "user".into(),
            content: "Hi".into(),
            ..Default::default()
        }];
        // json_object setting deliberately object-only to match shared mask.
        let ids = encode_chat(
            &tok,
            &user,
            Some("low"),
            "max",
            &ResponseFormat::JsonObject,
            &[],
        )
        .unwrap();
        assert!(tok
            .decode(&ids, false)
            .contains(r#"[MODEL_SETTINGS]{"json_schema": {"type": "object"}, "reasoning_effort": "low"}[/MODEL_SETTINGS]"#));

        let schema = r#"{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false}"#;
        let ids = encode_chat(
            &tok,
            &user,
            Some("high"),
            "max",
            &ResponseFormat::JsonSchema(schema.to_string()),
            &[],
        )
        .unwrap();
        let rendered = tok.decode(&ids, false);
        let want_settings = format!(
            "[MODEL_SETTINGS]{{\"json_schema\": {}, \"reasoning_effort\": \"high\"}}[/MODEL_SETTINGS]",
            py_json(&serde_json::from_str::<Value>(schema).unwrap())
        );
        assert!(rendered.contains(&want_settings), "{rendered}");

        // tools: prefix order type,function and function name,parameters,strict,description.
        let tools = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "f",
                "description": "d",
                "strict": false,
                "parameters": {"type": "object", "properties": {}}
            }
        }]);
        let rendered_tools = render_tool_definitions(&tools).unwrap();
        assert_eq!(rendered_tools.len(), 1);
        assert_eq!(rendered_tools[0].name, "f");
        assert_eq!(
            rendered_tools[0].json,
            r#"{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}, "strict": false, "description": "d"}}"#
        );
        assert!(render_tool_definitions(&serde_json::json!([{"type":"function","function":{"name":"x","strict":true}}])).is_err());
        assert!(render_tool_definitions(&serde_json::json!([{"type":"function","function":{"name":"x","parameters":[]}}])).is_err());
    }

    #[test]
    fn multi_turn_reasoning_tool_calls_and_tool_results() {
        let Some(tok) = test_tok() else { return };
        let msgs = vec![
            ChatMessage { role: "system".into(), content: "Be brief.".into(), ..Default::default() },
            ChatMessage { role: "user".into(), content: "First?".into(), ..Default::default() },
            ChatMessage {
                role: "assistant".into(),
                content: "One.".into(),
                reasoning_content: "thinking".into(),
                tool_calls: vec![ToolCall {
                    id: "call_1".into(),
                    name: "f".into(),
                    arguments_json: "{\"a\":1.0}".into(),
                }],
                ..Default::default()
            },
            ChatMessage {
                role: "tool".into(),
                content: "result".into(),
                tool_call_id: "call_1".into(),
                ..Default::default()
            },
            ChatMessage { role: "user".into(), content: "Second?".into(), ..Default::default() },
        ];
        let ids = encode_chat(&tok, &msgs, Some("max"), "high", &ResponseFormat::None, &[])
            .unwrap();
        let rendered = tok.decode(&ids, false);
        assert_eq!(
            rendered,
            "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]First?[/INST][THINK]thinking[/THINK]One.[TOOL_CALLS]f[ARGS]{\"a\": 1.0}</s>[TOOL_RESULTS]result[/TOOL_RESULTS][INST]Second?[/INST]"
        );
        // Arguments JSON round-trips through Python-style formatting in tool calls too.
        let msgs_arg = vec![ChatMessage {
            role: "assistant".into(),
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "i".into(),
                name: "f".into(),
                arguments_json: r#"{"x":1e-5}"#.into(),
            }],
            ..Default::default()
        }];
        let ids = encode_chat(&tok, &msgs_arg, Some("max"), "max", &ResponseFormat::None, &[])
            .unwrap();
        assert!(tok.decode(&ids, false).contains(r#"[ARGS]{"x": 1e-05}"#));
    }

    #[test]
    fn image_content_parts_emit_placeholders_in_order() {
        use crate::mistral5::config::{TOK_IMG, TOK_IMG_END};
        use base64::Engine as _;
        let Some(tok) = test_tok() else { return };
        // 28x28 solid PNG -> grid 2x2 -> 1 merged token row x 1 column -> [IMG][IMG_END].
        let mut png = Vec::new();
        image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(28, 28, image::Rgb([200, 10, 10])))
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
        let url = format!("data:image/png;base64,{b64}");
        let msgs = vec![ChatMessage {
            role: "user".into(),
            parts: vec![
                ContentPart::Text("before ".into()),
                ContentPart::ImageUrl(url),
                ContentPart::Text(" after".into()),
            ],
            ..Default::default()
        }];
        let enc = encode_chat_with_images(
            &tok,
            &msgs,
            Some("high"),
            "high",
            &ResponseFormat::None,
            &[],
        )
        .unwrap();
        assert_eq!(enc.images.len(), 1);
        let img = &enc.images[0];
        assert_eq!((img.image.grid_h, img.image.grid_w), (2, 2));
        assert_eq!(img.token_count, 1);
        assert_eq!(img.token_offset, enc.token_ids.iter().position(|&t| t == TOK_IMG).unwrap());
        assert_eq!(enc.token_ids[img.token_offset], TOK_IMG);
        assert_eq!(enc.token_ids[img.token_offset + 1], TOK_IMG_END);
        // "before " text precedes the placeholder, " after" follows it.
        let before = tok.encode("before ", false);
        let after = tok.encode(" after", false);
        let before_off = img.token_offset - before.len();
        assert_eq!(&enc.token_ids[before_off..img.token_offset], before.as_slice());
        assert_eq!(
            &enc.token_ids[img.token_offset + 2..img.token_offset + 2 + after.len()],
            after.as_slice()
        );

        // Images are rejected in system messages.
        let sys = vec![ChatMessage {
            role: "system".into(),
            parts: vec![ContentPart::ImageUrl("data:image/png;base64,AAAA".into())],
            ..Default::default()
        }];
        assert!(encode_chat_with_images(
            &tok,
            &sys,
            Some("high"),
            "high",
            &ResponseFormat::None,
            &[]
        )
        .is_err());
    }

    #[test]
    fn decode_modelsettings_prompt_and_system_only() {
        let Some(tok) = test_tok() else { return };
        // System-only: preamble still emitted at end, matching reference emit_preamble_once after loop.
        let msgs = vec![ChatMessage {
            role: "system".into(),
            content: "S".into(),
            ..Default::default()
        }];
        let ids = encode_chat(&tok, &msgs, Some("high"), "high", &ResponseFormat::None, &[])
            .unwrap();
        let rendered = tok.decode(&ids, false);
        assert!(rendered.starts_with("<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]"));
    }
}
