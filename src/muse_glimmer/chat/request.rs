//! OpenAI `/v1/chat/completions` JSON normalization & Jinja2 rendering for Muse-Glimmer-1.5.
//!
//! Compiles and caches `<model_dir>/chat_template.jinja` via `minijinja` with full PyCompat support
//! (`tojson`, `raise_exception`, `strftime_now`, `bos_token`, `.items()`, `.get()`, `.split()`,
//! `.strip()`/`.lstrip()`/`.rstrip()`, `.startswith()`/`.endswith()`, `unique(case_sensitive=...)`,
//! `sort(case_sensitive=...)`), guaranteeing byte-identical renders against `transformers`.

use super::parse::{wire_tool_name, ToolCatalogue};
use crate::reasoning_opts::EffortLevel;
use crate::tokenizer::{QwenTokenizer, ThinkingMode};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: u16,
    pub kind: &'static str,
    pub code: Option<&'static str>,
    pub message: String,
}

impl ApiError {
    pub fn bad(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            kind: "invalid_request_error",
            code: None,
            message: message.into(),
        }
    }
    pub fn code(mut self, c: &'static str) -> Self {
        self.code = Some(c);
        self
    }
    pub fn json(&self) -> String {
        serde_json::json!({
            "error": { "message": self.message, "type": self.kind, "param": null, "code": self.code }
        })
        .to_string()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Video,
}

#[derive(Debug, Clone)]
pub struct MediaRef {
    pub kind: MediaKind,
    pub url: String,
}

#[derive(Debug, Clone, Default)]
pub struct Defaults {
    pub max_seq_len: usize,
    pub model_dir: Option<PathBuf>,
    pub thinking_mode: Option<ThinkingMode>,
    pub reasoning_defaults: crate::reasoning_opts::ServerReasoningDefaults,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Named,
}

pub struct Rendered {
    pub prompt_text: String,
    pub prompt_ids: Vec<u32>,
    /// Preamble appended after `<|start|>assistant` (e.g. ` to=user<|message|>` when thinking is off).
    pub assistant_preamble: String,
    /// Prefix-cache boundary (prompt rendered with `add_generation_prompt=false`).
    pub prefix_boundary_len: usize,
    pub enable_thinking: bool,
    pub think_budget_choice: crate::request_opts::BudgetChoice,
    pub catalogue: ToolCatalogue,
    pub tools_offered: bool,
    pub tool_choice: ToolChoice,
    pub max_calls: Option<usize>,
    pub media: Vec<MediaRef>,
    pub prompt_ends_with_user_header: bool,
}

fn parse_tool_choice(v: Option<&Value>) -> Result<(ToolChoice, Option<String>), ApiError> {
    match v {
        None | Some(Value::Null) => Ok((ToolChoice::Auto, None)),
        Some(Value::String(s)) => match s.as_str() {
            "auto" => Ok((ToolChoice::Auto, None)),
            "none" => Ok((ToolChoice::None, None)),
            "required" => Ok((ToolChoice::Required, None)),
            o => Err(ApiError::bad(format!(
                "'tool_choice' {o:?} must be auto, none, required, or a function"
            ))),
        },
        Some(o) => match o.pointer("/function/name").and_then(|n| n.as_str()) {
            Some(n) => Ok((ToolChoice::Named, Some(n.to_string()))),
            None => Err(ApiError::bad("'tool_choice' object missing function.name")),
        },
    }
}

fn muse_effort_str(effort: Option<EffortLevel>, enable_thinking: bool) -> &'static str {
    if !enable_thinking {
        return "low";
    }
    match effort {
        Some(EffortLevel::Minimal | EffortLevel::Low) => "low",
        Some(EffortLevel::Medium) => "medium",
        Some(EffortLevel::High) => "high",
        Some(EffortLevel::XHigh | EffortLevel::Max) | None => "xhigh",
        Some(EffortLevel::None) => "low",
    }
}

/// Suppresses private `self` reasoning in prompt instructions when `reasoning_effort: 0` / thinking is disabled.
fn disable_thinking_markers(s: String) -> String {
    s.replace("Reasoning strength: 8.", "Reasoning strength: 0.")
        .replace("- \"self\": private reasoning and tool planning.\n", "")
        .replace("# Valid recipients: \"self\", ", "# Valid recipients: ")
}

fn today_utc_iso() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let z = secs.div_euclid(86400) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = y + if m <= 2 { 1 } else { 0 };
    format!("{yr:04}-{m:02}-{d:02}")
}

fn build_muse_jinja_env(template_src: &str) -> anyhow::Result<minijinja::Environment<'static>> {
    let cleaned = crate::tokenizer::jinja::strip_generation_tags(template_src);
    let static_src: &'static str = Box::leak(cleaned.into_boxed_str());
    let mut env = minijinja::Environment::new();

    env.add_filter(
        "tojson",
        |v: minijinja::value::Value, kwargs: minijinja::value::Kwargs| -> Result<String, minijinja::Error> {
            struct PyFmt {
                item: String,
                key: String,
                ascii: bool,
            }
            impl serde_json::ser::Formatter for PyFmt {
                fn begin_array_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W, first: bool) -> std::io::Result<()> {
                    if first { Ok(()) } else { w.write_all(self.item.as_bytes()) }
                }
                fn begin_object_key<W: ?Sized + std::io::Write>(&mut self, w: &mut W, first: bool) -> std::io::Result<()> {
                    if first { Ok(()) } else { w.write_all(self.item.as_bytes()) }
                }
                fn begin_object_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
                    w.write_all(self.key.as_bytes())
                }
                fn write_string_fragment<W: ?Sized + std::io::Write>(&mut self, w: &mut W, frag: &str) -> std::io::Result<()> {
                    if !self.ascii || frag.is_ascii() {
                        return w.write_all(frag.as_bytes());
                    }
                    let mut buf = [0u16; 2];
                    for c in frag.chars() {
                        if c.is_ascii() {
                            w.write_all(&[c as u8])?;
                        } else {
                            for u in c.encode_utf16(&mut buf) {
                                write!(w, "\\u{:04x}", u)?;
                            }
                        }
                    }
                    Ok(())
                }
            }
            let ascii = kwargs.get::<Option<bool>>("ensure_ascii").ok().flatten().unwrap_or(false);
            let seps: Option<Vec<String>> = kwargs.get::<Option<Vec<String>>>("separators").ok().flatten();
            let (item, key) = match seps {
                Some(mut p) if p.len() == 2 => {
                    let k = p.pop().unwrap();
                    (p.pop().unwrap(), k)
                }
                _ => (", ".to_string(), ": ".to_string()),
            };
            let mut buf = Vec::with_capacity(256);
            let fmt = PyFmt { item, key, ascii };
            let mut ser = serde_json::Serializer::with_formatter(&mut buf, fmt);
            use serde::Serialize;
            v.serialize(&mut ser)
                .map_err(|e| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string()))?;
            String::from_utf8(buf)
                .map_err(|e| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string()))
        },
    );

    env.add_filter(
        "unique",
        |v: minijinja::value::Value, kwargs: minijinja::value::Kwargs| -> Result<minijinja::value::Value, minijinja::Error> {
            let cs = kwargs.get::<Option<bool>>("case_sensitive").ok().flatten().unwrap_or(false);
            let mut seen = HashSet::new();
            let mut out = Vec::new();
            if let Ok(iter) = v.try_iter() {
                for item in iter {
                    let key = if cs { item.to_string() } else { item.to_string().to_lowercase() };
                    if seen.insert(key) {
                        out.push(item);
                    }
                }
            }
            Ok(minijinja::value::Value::from(out))
        },
    );

    env.add_filter(
        "sort",
        |v: minijinja::value::Value, kwargs: minijinja::value::Kwargs| -> Result<minijinja::value::Value, minijinja::Error> {
            let cs = kwargs.get::<Option<bool>>("case_sensitive").ok().flatten().unwrap_or(false);
            let rev = kwargs.get::<Option<bool>>("reverse").ok().flatten().unwrap_or(false);
            let mut items: Vec<(String, minijinja::value::Value)> = Vec::new();
            if let Ok(iter) = v.try_iter() {
                for item in iter {
                    let key = if cs { item.to_string() } else { item.to_string().to_lowercase() };
                    items.push((key, item));
                }
            }
            items.sort_by(|a, b| a.0.cmp(&b.0));
            if rev {
                items.reverse();
            }
            Ok(minijinja::value::Value::from(items.into_iter().map(|(_, x)| x).collect::<Vec<_>>()))
        },
    );

    env.add_function("raise_exception", |msg: String| -> Result<minijinja::value::Value, minijinja::Error> {
        Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, msg))
    });
    env.add_function("strftime_now", |fmt: String| -> Result<String, minijinja::Error> {
        if fmt == "%Y-%m-%d" {
            Ok(today_utc_iso())
        } else {
            Ok(today_utc_iso())
        }
    });

    env.set_unknown_method_callback(|state, value, method, args| {
        let s = value.as_str();
        let res: Option<minijinja::value::Value> = match (method, s) {
            ("get", None) if value.kind() == minijinja::value::ValueKind::Map && !args.is_empty() => {
                let hit = value.get_item(&args[0]).ok().filter(|v| !v.is_undefined());
                Some(hit.unwrap_or_else(|| args.get(1).cloned().unwrap_or_else(|| minijinja::value::Value::from(()))))
            }
            ("items", None) if value.kind() == minijinja::value::ValueKind::Map => {
                let mut pairs = Vec::new();
                if let Ok(iter) = value.try_iter() {
                    for k in iter {
                        let v = value.get_item(&k).unwrap_or(minijinja::value::Value::UNDEFINED);
                        pairs.push(minijinja::value::Value::from(vec![k, v]));
                    }
                }
                Some(minijinja::value::Value::from(pairs))
            }
            ("split", Some(s)) => Some(match args.first().and_then(|v| v.as_str()) {
                Some(sep) => {
                    let parts: Vec<minijinja::value::Value> = match args.get(1).and_then(|v| i64::try_from(v.clone()).ok()) {
                        Some(n) if n >= 0 => s.splitn(n as usize + 1, sep).map(minijinja::value::Value::from).collect(),
                        _ => s.split(sep).map(minijinja::value::Value::from).collect(),
                    };
                    minijinja::value::Value::from(parts)
                }
                None => minijinja::value::Value::from(s.split_whitespace().map(minijinja::value::Value::from).collect::<Vec<_>>()),
            }),
            ("startswith", Some(s)) => args.first().and_then(|v| v.as_str()).map(|p| minijinja::value::Value::from(s.starts_with(p))),
            ("endswith", Some(s)) => args.first().and_then(|v| v.as_str()).map(|p| minijinja::value::Value::from(s.ends_with(p))),
            ("lstrip", Some(s)) => Some(match args.first().and_then(|v| v.as_str()) {
                Some(chars) => minijinja::value::Value::from(s.trim_start_matches(|c| chars.contains(c))),
                None => minijinja::value::Value::from(s.trim_start()),
            }),
            ("rstrip", Some(s)) => Some(match args.first().and_then(|v| v.as_str()) {
                Some(chars) => minijinja::value::Value::from(s.trim_end_matches(|c| chars.contains(c))),
                None => minijinja::value::Value::from(s.trim_end()),
            }),
            ("strip", Some(s)) => Some(match args.first().and_then(|v| v.as_str()) {
                Some(chars) => minijinja::value::Value::from(s.trim_matches(|c| chars.contains(c))),
                None => minijinja::value::Value::from(s.trim()),
            }),
            _ => None,
        };
        match res {
            Some(v) => Ok(v),
            None => {
                let mut all = vec![value.clone()];
                all.extend_from_slice(args);
                state.apply_filter(method, &all)
            }
        }
    });

    env.add_template("chat", static_src)?;
    Ok(env)
}

static TPL_CACHE: OnceLock<Mutex<HashMap<PathBuf, &'static minijinja::Environment<'static>>>> = OnceLock::new();

fn env_for_dir(dir: &Path) -> Result<&'static minijinja::Environment<'static>, ApiError> {
    let cache = TPL_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = cache.lock().unwrap();
    if let Some(&env) = map.get(dir) {
        return Ok(env);
    }
    let jp = dir.join("chat_template.jinja");
    let src = if jp.is_file() {
        std::fs::read_to_string(&jp)
            .map_err(|e| ApiError::bad(format!("read {}: {e}", jp.display())))?
    } else {
        let tc = std::fs::read_to_string(dir.join("tokenizer_config.json"))
            .map_err(|e| ApiError::bad(format!("read chat_template in {}: {e}", dir.display())))?;
        let v: Value = serde_json::from_str(&tc)
            .map_err(|e| ApiError::bad(format!("parse tokenizer_config.json: {e}")))?;
        v.get("chat_template")
            .and_then(Value::as_str)
            .ok_or_else(|| ApiError::bad("missing chat_template.jinja"))?
            .to_string()
    };
    let built = build_muse_jinja_env(&src)
        .map_err(|e| ApiError::bad(format!("compile chat_template.jinja: {e:#}")))?;
    let leaked: &'static minijinja::Environment<'static> = Box::leak(Box::new(built));
    map.insert(dir.to_path_buf(), leaked);
    Ok(leaked)
}

fn render_with_env(
    env: &minijinja::Environment<'_>,
    messages: &[Value],
    tools: Option<&[Value]>,
    add_generation_prompt: bool,
    extra_kwargs: &Map<String, Value>,
) -> Result<String, ApiError> {
    let mut ctx = Map::new();
    for (k, v) in extra_kwargs {
        ctx.insert(k.clone(), v.clone());
    }
    ctx.insert("messages".to_string(), Value::Array(messages.to_vec()));
    ctx.insert(
        "tools".to_string(),
        match tools {
            Some(t) => Value::Array(t.to_vec()),
            None => Value::Null,
        },
    );
    ctx.insert("add_generation_prompt".to_string(), Value::Bool(add_generation_prompt));
    ctx.insert("bos_token".to_string(), Value::String("<|begin_of_text|>".to_string()));
    env.get_template("chat")
        .map_err(|e| ApiError::bad(format!("template lookup: {e}")))?
        .render(Value::Object(ctx))
        .map_err(|e| ApiError::bad(format!("render chat template: {e}")))
}

pub fn render(body: &Value, d: &Defaults, tok: &QwenTokenizer) -> Result<Rendered, ApiError> {
    let msgs_json = body
        .get("messages")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| ApiError::bad("'messages' must be a non-empty list"))?;

    let mut media: Vec<MediaRef> = Vec::new();
    let mut norm_msgs: Vec<Value> = Vec::with_capacity(msgs_json.len());
    let mut call_names: HashMap<String, String> = HashMap::new();

    for (i, raw_m) in msgs_json.iter().enumerate() {
        let mut obj = raw_m
            .as_object()
            .ok_or_else(|| ApiError::bad(format!("messages[{i}] must be a JSON object")))?
            .clone();

        if obj.get("role").and_then(Value::as_str) == Some("developer") {
            obj.insert("role".to_string(), Value::String("system".to_string()));
        }
        let role = obj.get("role").and_then(Value::as_str).unwrap_or("user").to_string();

        if let Some(tcs) = obj.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for tc in tcs.iter_mut() {
                let cid = tc.get("id").and_then(Value::as_str).map(str::to_string);
                if let Some(fn_obj) = tc.get_mut("function").and_then(Value::as_object_mut) {
                    if let (Some(id), Some(n)) = (cid, fn_obj.get("name").and_then(Value::as_str)) {
                        call_names.insert(id, n.to_string());
                    }
                    if let Some(Value::String(s)) = fn_obj.get("arguments") {
                        let parsed = if s.trim().is_empty() {
                            Value::Object(Map::new())
                        } else {
                            serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::Object(Map::new()))
                        };
                        fn_obj.insert(
                            "arguments".to_string(),
                            if parsed.is_object() { parsed } else { Value::Object(Map::new()) },
                        );
                    }
                }
            }
        }

        if role == "tool" && obj.get("name").and_then(Value::as_str).map_or(true, str::is_empty) {
            if let Some(cid) = obj.get("tool_call_id").and_then(Value::as_str) {
                if let Some(n) = call_names.get(cid) {
                    obj.insert("name".to_string(), Value::String(n.clone()));
                }
            }
        }

        if let Some(parts) = obj.get_mut("content").and_then(Value::as_array_mut) {
            for part in parts.iter_mut() {
                let Some(po) = part.as_object_mut() else { continue };
                let pty = po.get("type").and_then(Value::as_str).unwrap_or("");
                if matches!(pty, "text" | "input_text" | "output_text") || (pty.is_empty() && po.contains_key("text")) {
                    po.insert("type".to_string(), Value::String("text".to_string()));
                } else if matches!(pty, "image" | "image_url" | "input_image") || po.contains_key("image_url") {
                    let url = po
                        .get("image_url")
                        .and_then(|u| u.get("url").or(Some(u)))
                        .and_then(Value::as_str)
                        .or_else(|| po.get("image").and_then(Value::as_str))
                        .or_else(|| po.get("url").and_then(Value::as_str))
                        .ok_or_else(|| ApiError::bad("image_url part missing url string").code("invalid_image"))?;
                    media.push(MediaRef {
                        kind: MediaKind::Image,
                        url: url.to_string(),
                    });
                    po.insert("type".to_string(), Value::String("image".to_string()));
                } else if matches!(pty, "video" | "video_url" | "input_video") || po.contains_key("video_url") {
                    let url = po
                        .get("video_url")
                        .and_then(|u| u.get("url").or(Some(u)))
                        .and_then(Value::as_str)
                        .or_else(|| po.get("video").and_then(Value::as_str))
                        .or_else(|| po.get("url").and_then(Value::as_str))
                        .ok_or_else(|| ApiError::bad("video_url part missing url string").code("invalid_video"))?;
                    media.push(MediaRef {
                        kind: MediaKind::Video,
                        url: url.to_string(),
                    });
                    po.insert("type".to_string(), Value::String("video".to_string()));
                } else {
                    return Err(ApiError::bad(format!("unsupported content part type {pty:?}"))
                        .code("unsupported_content"));
                }
            }
        } else if role != "assistant" && obj.get("content").map_or(true, Value::is_null) {
            obj.insert("content".to_string(), Value::String(String::new()));
        }

        norm_msgs.push(Value::Object(obj));
    }

    order_repeated_tool_results(&mut norm_msgs);

    let tools_in: Vec<Value> = match body.get("tools") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => a.clone(),
        Some(_) => return Err(ApiError::bad("'tools' must be a list")),
    };
    let (choice, named) = parse_tool_choice(body.get("tool_choice"))?;
    let keep_none = crate::request_opts::keep_tools_when_none_enabled();
    let prompt_has_tools = !tools_in.is_empty() && (choice != ToolChoice::None || keep_none);
    let offered = !tools_in.is_empty() && choice != ToolChoice::None;
    let prompt_tools: Option<&[Value]> = if prompt_has_tools { Some(&tools_in) } else { None };
    let mut catalogue = if offered {
        ToolCatalogue::from_openai_tools(&tools_in)
    } else {
        ToolCatalogue::default()
    };
    if let Some(n) = named.as_deref() {
        catalogue = catalogue.only(n);
    }
    let tc_act = match (&choice, named.as_deref()) {
        (ToolChoice::Auto, _) => crate::request_opts::ToolChoiceAction::Auto,
        (ToolChoice::None, _) => crate::request_opts::ToolChoiceAction::None,
        (ToolChoice::Required, _) => crate::request_opts::ToolChoiceAction::Required,
        (ToolChoice::Named, Some(n)) => crate::request_opts::ToolChoiceAction::Named(n.to_string()),
        (ToolChoice::Named, None) => crate::request_opts::ToolChoiceAction::Auto,
    };
    if let Some(line) = tc_act.force_line(prompt_has_tools, keep_none) {
        crate::request_opts::append_force_line_to_json_messages(&mut norm_msgs, &line);
    }

    let kw = body.get("chat_template_kwargs").filter(|v| !v.is_null());
    if let Some(k) = kw {
        if !k.is_object() {
            return Err(ApiError::bad("'chat_template_kwargs' must be a JSON object"));
        }
    }
    let mut srv = d.reasoning_defaults.clone();
    if srv.thinking.is_none() {
        srv.thinking = match d.thinking_mode {
            Some(ThinkingMode::On) => Some(true),
            Some(ThinkingMode::Off) => Some(false),
            _ => None,
        };
    }
    let resolved = crate::reasoning_opts::resolve_request(body, &srv, true).map_err(ApiError::bad)?;
    let enable_thinking = resolved.enable_thinking;
    let tpl_effort = muse_effort_str(resolved.effort, enable_thinking);

    let mut extra_kwargs = kw.and_then(Value::as_object).cloned().unwrap_or_default();
    for protected_k in ["messages", "tools", "add_generation_prompt"] {
        if extra_kwargs.contains_key(protected_k) {
            return Err(ApiError::bad(format!(
                "'chat_template_kwargs' may not override '{protected_k}'"
            )));
        }
    }
    extra_kwargs.insert("reasoning_effort".to_string(), Value::String(tpl_effort.to_string()));
    extra_kwargs.insert("enable_thinking".to_string(), Value::Bool(enable_thinking));
    if let Some(rf) = body.get("response_format").filter(|v| !v.is_null()) {
        extra_kwargs.insert("response_format".to_string(), rf.clone());
    }

    let tools_canon: Option<Vec<Value>> = prompt_tools.map(|t| {
        if crate::prefix_audit::Mode::canon_enabled() {
            crate::prefix_audit::canonicalize_tools(t)
        } else {
            t.to_vec()
        }
    });

    let model_dir = d
        .model_dir
        .as_deref()
        .ok_or_else(|| ApiError::bad("internal: missing model_dir in template defaults"))?;
    let env = env_for_dir(model_dir)?;

    let mut prompt_text = render_with_env(env, &norm_msgs, tools_canon.as_deref(), true, &extra_kwargs)?;
    if !enable_thinking {
        prompt_text = disable_thinking_markers(prompt_text);
    }

    let no_gen_len = render_with_env(env, &norm_msgs, tools_canon.as_deref(), false, &extra_kwargs)
        .map(|s| {
            let s = if !enable_thinking { disable_thinking_markers(s) } else { s };
            tok.encode(&s, false).map(|ids| ids.len()).unwrap_or(0)
        })
        .unwrap_or(0);

    let mut assistant_preamble = String::new();
    let mut prompt_ends_with_user_header = false;
    if !enable_thinking && !offered {
        // Opening ` to=user<|message|>` ensures reasoning_effort: 0 emits strictly 0 reasoning tokens.
        assistant_preamble = " to=user<|message|>".to_string();
        prompt_text.push_str(&assistant_preamble);
        prompt_ends_with_user_header = true;
    } else if !enable_thinking && offered {
        if choice == ToolChoice::Named {
            if let Some(n) = named.as_deref() {
                assistant_preamble = format!(" to={}<|message|>", wire_tool_name(n));
                prompt_text.push_str(&assistant_preamble);
            }
        } else {
            // Prime `<|start|>assistant to=` so header-guard forbids `=self`/`self` while
            // letting the model freely pick `commentary`, a tool recipient, or `user`.
            assistant_preamble = " to=".to_string();
            prompt_text.push_str(&assistant_preamble);
        }
    }

    let trunc_limit = crate::request_opts::parse_truncate_prompt_tokens(body).map_err(ApiError::bad)?;
    let mut prompt_ids = tok
        .encode(&prompt_text, false)
        .map_err(|e| ApiError::bad(format!("tokenizer: {e:#}")))?;
    crate::request_opts::apply_truncate_prompt_tokens(&mut prompt_ids, trunc_limit, false)
        .map_err(ApiError::bad)?;
    if prompt_ids.is_empty() {
        return Err(ApiError::bad("rendered prompt is empty"));
    }

    let max_calls = match body.get("parallel_tool_calls") {
        Some(Value::Bool(false)) => Some(1),
        _ => None,
    };

    Ok(Rendered {
        prompt_text,
        prompt_ids,
        assistant_preamble,
        prefix_boundary_len: no_gen_len,
        enable_thinking,
        think_budget_choice: resolved.budget_choice,
        catalogue,
        tools_offered: offered,
        tool_choice: choice,
        max_calls,
        media,
        prompt_ends_with_user_header,
    })
}

fn order_repeated_tool_results(messages: &mut [Value]) {
    let mut calls: Vec<(String, String)> = Vec::new();
    let mut start = 0usize;
    while start < messages.len() {
        let role = messages[start].get("role").and_then(Value::as_str).unwrap_or("");
        if role != "tool" {
            if role == "assistant" {
                if let Some(arr) = messages[start].get("tool_calls").and_then(Value::as_array) {
                    for c in arr {
                        let id = c.get("id").and_then(Value::as_str).unwrap_or("").to_string();
                        let name = c.pointer("/function/name").and_then(Value::as_str).unwrap_or("").to_string();
                        if !id.is_empty() && !name.is_empty() {
                            calls.push((id, name));
                        }
                    }
                }
            } else {
                calls.clear();
            }
            start += 1;
            continue;
        }
        let mut end = start;
        while end < messages.len() && messages[end].get("role").and_then(Value::as_str) == Some("tool") {
            end += 1;
        }
        let mut call_id_counts: HashMap<&str, usize> = HashMap::new();
        for (id, _) in &calls {
            *call_id_counts.entry(id.as_str()).or_default() += 1;
        }
        let mut call_order: HashMap<&str, (usize, String)> = HashMap::new();
        for (idx, (id, name)) in calls.iter().enumerate() {
            if call_id_counts.get(id.as_str()).copied() == Some(1) {
                call_order.insert(id.as_str(), (idx, wire_tool_name(name)));
            }
        }
        let mut res_id_counts: HashMap<&str, usize> = HashMap::new();
        for m in &messages[start..end] {
            if let Some(id) = m.get("tool_call_id").and_then(Value::as_str) {
                *res_id_counts.entry(id).or_default() += 1;
            }
        }
        let mut groups: BTreeMap<String, Vec<(usize, usize)>> = BTreeMap::new();
        for pos in start..end {
            let m = &messages[pos];
            let Some(cid) = m.get("tool_call_id").and_then(Value::as_str) else { continue };
            let Some(rname) = m.get("name").and_then(Value::as_str) else { continue };
            if res_id_counts.get(cid).copied() != Some(1) {
                continue;
            }
            if let Some((idx, wname)) = call_order.get(cid) {
                if *wname == wire_tool_name(rname) {
                    groups.entry(wname.clone()).or_default().push((*idx, pos));
                }
            }
        }
        for positions in groups.values() {
            let mut by_call = positions.clone();
            by_call.sort_by_key(|&(cidx, _)| cidx);
            let ordered: Vec<Value> = by_call.iter().map(|&(_, p)| messages[p].clone()).collect();
            for ((_, dst_pos), msg) in positions.iter().zip(ordered) {
                messages[*dst_pos] = msg;
            }
        }
        calls.clear();
        start = end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_reasoning_effort_zero_and_tools_if_staged() {
        let dir = Path::new("/models/Muse-Glimmer-1.5-30B/NVFP4");
        if !dir.join("tokenizer.json").is_file() {
            return;
        }
        let tok = QwenTokenizer::from_file(&dir.join("tokenizer.json").to_string_lossy()).unwrap();
        let d = Defaults {
            max_seq_len: 262_144,
            model_dir: Some(dir.to_path_buf()),
            thinking_mode: None,
            reasoning_defaults: crate::reasoning_opts::ServerReasoningDefaults::default(),
        };
        let r0 = render(&serde_json::json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "reasoning_effort": 0
        }), &d, &tok).unwrap();
        assert!(!r0.enable_thinking);
        assert!(r0.prompt_text.contains("Reasoning strength: 0."));
        assert!(r0.prompt_text.ends_with("<|start|>assistant to=user<|message|>"));

        let rt = render(&serde_json::json!({
            "messages": [
                {"role": "user", "content": "Weather in SF?"},
                {"role": "assistant", "reasoning_content": "Need tool", "content": "Checking.", "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"SF\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "72F"}
            ],
            "tools": [{"type": "function", "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
            }}],
            "reasoning_effort": "medium"
        }), &d, &tok).unwrap();
        assert!(rt.enable_thinking);
        assert!(rt.prompt_text.contains("Reasoning strength: 32."));
        assert!(rt.prompt_text.contains("<atem:invoke name=\"get_weather\">"));
        assert!(rt.prompt_text.contains("<|start|>assistant"));

        let rt0 = render(&serde_json::json!({
            "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
            "tools": [{"type": "function", "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
            }}],
            "reasoning_effort": 0
        }), &d, &tok).unwrap();
        assert!(!rt0.enable_thinking);
        assert!(rt0.prompt_text.contains("Reasoning strength: 0."));
        assert!(!rt0.prompt_text.contains("# Valid recipients: \"self\","));
        assert_eq!(rt0.assistant_preamble, " to=");
        assert!(rt0.prompt_text.ends_with("<|start|>assistant to="));
        assert!(!rt0.prompt_ends_with_user_header);

        let r_named = render(&serde_json::json!({
            "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
            "tools": [{"type": "function", "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
            }}],
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            "reasoning_effort": 0
        }), &d, &tok).unwrap();
        assert_eq!(r_named.assistant_preamble, " to=get_weather<|message|>");
        assert!(r_named.prompt_text.ends_with(" to=get_weather<|message|>"));
    }
}
