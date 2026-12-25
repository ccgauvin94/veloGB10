//! OpenAI `/v1/chat/completions` request normalization for Gemma 4's `chat_template.jinja`.
//!
//! Key Gemma 4 template requirements (verified from `chat_template.jinja` 2026-07-09):
//! 1. `tool_calls[].function.arguments` MUST be a JSON object (mapping), NOT a JSON string —
//!    OpenAI clients send it as a JSON string, so we parse it to a `serde_json::Value::Object`
//!    before invoking `minijinja`.
//! 2. `enable_thinking` defaults to `true` on THE POSTURE unless explicitly disabled by the
//!    request (`chat_template_kwargs.enable_thinking: false` or `reasoning_effort: "none"`).
//! 3. Image content parts (`type: "image_url"` / `"image"`) are extracted in prompt order so the
//!    vision tower encodes them and splices `<|image> + N * <|image|> + <image|>` into token ids.

use anyhow::{Context, Result};
use serde_json::{Map, Value};

/// An extracted image URL/base64 reference from a user/tool message in prompt order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageRef {
    pub url: String,
}

/// Normalized inputs ready for `minijinja` rendering with Gemma 4's `chat_template.jinja`.
#[derive(Clone, Debug)]
pub struct PreparedChat {
    pub messages: Vec<Value>,
    pub tools: Option<Vec<Value>>,
    pub enable_thinking: bool,
    pub preserve_thinking: bool,
    pub extra_template_kwargs: Map<String, Value>,
    pub images: Vec<ImageRef>,
    pub think_budget_choice: crate::request_opts::BudgetChoice,
    pub max_calls: Option<usize>,
}

/// Normalize an OpenAI Chat Completions JSON body for Gemma 4's Jinja template.
pub fn prepare_request(body: &Value, default_thinking: bool) -> Result<PreparedChat> {
    prepare_request_with_defaults(
        body,
        default_thinking,
        &crate::reasoning_opts::ServerReasoningDefaults::default(),
    )
}

/// Normalize an OpenAI Chat Completions JSON body using server CLI reasoning defaults.
pub fn prepare_request_with_defaults(
    body: &Value,
    default_thinking: bool,
    reasoning_defaults: &crate::reasoning_opts::ServerReasoningDefaults,
) -> Result<PreparedChat> {
    let raw_msgs = body
        .get("messages")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .context("gemma4 chat: 'messages' must be a non-empty array")?;

    let mut messages = Vec::with_capacity(raw_msgs.len());
    let mut images = Vec::new();

    for msg in raw_msgs {
        let mut obj = msg
            .as_object()
            .context("gemma4 chat: message must be a JSON object")?
            .clone();

        // Map OpenAI `developer` role -> `system` if template expects standard roles, and bridge
        // `reasoning_content` / `reasoning` -> `thinking` on assistant history messages when absent.
        if obj.get("role").and_then(Value::as_str) == Some("developer") {
            obj.insert("role".to_string(), Value::String("system".to_string()));
        }
        if obj.get("role").and_then(Value::as_str) == Some("assistant")
            && obj.get("thinking").map_or(true, Value::is_null)
        {
            if let Some(rc) = obj
                .get("reasoning_content")
                .or_else(|| obj.get("reasoning"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
            {
                obj.insert("thinking".to_string(), Value::String(rc));
            }
        }

        // 1. Collect images & normalize content part types (`input_text`/`output_text` -> `text`,
        //    `input_image` -> `image`); reject unsupported media types (audio/video/file) with 400.
        if let Some(parts) = obj.get_mut("content").and_then(Value::as_array_mut) {
            for part in parts.iter_mut() {
                let Some(po) = part.as_object_mut() else { continue };
                match po.get("type").and_then(Value::as_str) {
                    Some("text") | None => {}
                    Some("input_text" | "output_text") => {
                        po.insert("type".to_string(), Value::String("text".to_string()));
                    }
                    Some("image_url") => {
                        if let Some(url) = po
                            .get("image_url")
                            .and_then(|u| u.get("url").or(Some(u)))
                            .and_then(Value::as_str)
                            .or_else(|| po.get("url").and_then(Value::as_str))
                        {
                            images.push(ImageRef { url: url.to_string() });
                        }
                    }
                    Some("image" | "input_image") => {
                        if let Some(url) = po
                            .get("image")
                            .and_then(Value::as_str)
                            .or_else(|| po.get("url").and_then(Value::as_str))
                            .or_else(|| {
                                po.get("image_url")
                                    .and_then(|u| u.get("url").or(Some(u)))
                                    .and_then(Value::as_str)
                            })
                        {
                            images.push(ImageRef { url: url.to_string() });
                        }
                        po.insert("type".to_string(), Value::String("image".to_string()));
                    }
                    Some(other) => {
                        anyhow::bail!(
                            "content part type '{other}' is not supported (text and images only)"
                        );
                    }
                }
            }
        }

        // 2. Deserialize `tool_calls[].function.arguments` from JSON string -> JSON object (template requirement).
        if let Some(tcs) = obj.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for tc in tcs.iter_mut() {
                if let Some(fn_obj) = tc.get_mut("function").and_then(Value::as_object_mut) {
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

        messages.push(Value::Object(obj));
    }

    let tc_act = crate::request_opts::parse_tool_choice(body.get("tool_choice"))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let keep_none = crate::request_opts::keep_tools_when_none_enabled();
    let raw_tools = body
        .get("tools")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .map(|a| {
            if crate::prefix_audit::Mode::canon_enabled() {
                crate::prefix_audit::canonicalize_tools(a)
            } else {
                a.clone()
            }
        });
    let tools = if tc_act.is_none() && !keep_none {
        None
    } else if let Some(name) = tc_act.named() {
        raw_tools.map(|arr| {
            let filt: Vec<Value> = arr
                .iter()
                .filter(|t| crate::request_opts::tool_def_name(t) == Some(name))
                .cloned()
                .collect();
            if filt.is_empty() { arr } else { filt }
        })
    } else {
        raw_tools
    };
    if let Some(line) = tc_act.force_line(tools.is_some(), keep_none) {
        crate::request_opts::append_force_line_to_json_messages(&mut messages, &line);
    }

    // Universal reasoning & thinking toggle resolution (`crate::reasoning_opts`):
    // handles numeric `0`/`0.0`, `"0"`, `"none"`, `"off"`, `"no_think"`, `thinking` (bool/str/obj),
    // `reasoning` (bool/num/str/obj), `enable_thinking`, `chat_template_kwargs`, and CLI defaults.
    let resolved = crate::reasoning_opts::resolve_request(
        body,
        reasoning_defaults,
        default_thinking,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    let enable_thinking = resolved.enable_thinking;
    let max_calls = if body.get("parallel_tool_calls").and_then(Value::as_bool) == Some(false) {
        Some(1)
    } else {
        None
    };

    let mut extra_template_kwargs = Map::new();
    if let Some(ctk) = body.get("chat_template_kwargs").filter(|v| !v.is_null()) {
        let obj = ctk
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("'chat_template_kwargs' must be a JSON object"))?;
        for (k, val) in obj {
            match k.as_str() {
                "messages" | "tools" | "add_generation_prompt" | "bos_token" | "eos_token" => {
                    anyhow::bail!("'chat_template_kwargs' may not override engine key '{k}'");
                }
                "enable_thinking" | "thinking" | "reasoning_effort" | "thinking_effort" | "preserve_thinking" => {}
                _ => {
                    extra_template_kwargs.insert(k.clone(), val.clone());
                }
            }
        }
    }

    let preserve_thinking = match body
        .pointer("/chat_template_kwargs/preserve_thinking")
        .filter(|v| !v.is_null())
        .or_else(|| body.get("preserve_thinking").filter(|v| !v.is_null()))
    {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(other) => anyhow::bail!("'preserve_thinking' must be a boolean (got {other})"),
    };

    Ok(PreparedChat {
        messages,
        tools,
        enable_thinking,
        preserve_thinking,
        extra_template_kwargs,
        images,
        think_budget_choice: resolved.budget_choice,
        max_calls,
    })
}

/// Render a `PreparedChat` using the model's `chat_template.jinja` via `minijinja` (with `preserve_order`).
pub fn render_template(template_src: &str, prep: &PreparedChat, add_generation_prompt: bool) -> Result<String> {
    let mut env = minijinja::Environment::new();
    env.set_unknown_method_callback(|_state, value, method, args| {
        match method {
            "get" => {
                let key = args.first().cloned().unwrap_or(minijinja::Value::UNDEFINED);
                let default = args.get(1).cloned().unwrap_or(minijinja::Value::from(()));
                let got = value.get_item(&key).unwrap_or(minijinja::Value::UNDEFINED);
                Ok(if got.is_undefined() { default } else { got })
            }
            "split" => {
                let s = value.as_str().unwrap_or("");
                let sep = args.first().and_then(|v| v.as_str());
                let parts: Vec<minijinja::Value> = match sep {
                    Some(sp) => s.split(sp).map(minijinja::Value::from).collect(),
                    None => s.split_whitespace().map(minijinja::Value::from).collect(),
                };
                Ok(minijinja::Value::from(parts))
            }
            _ => Err(minijinja::Error::from(minijinja::ErrorKind::UnknownMethod)),
        }
    });
    env.add_function("raise_exception", |msg: String| -> Result<String, minijinja::Error> {
        Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, msg))
    });
    env.add_filter("dictsort", |v: minijinja::Value| -> Result<minijinja::Value, minijinja::Error> {
        let mut pairs: Vec<(String, minijinja::Value, minijinja::Value)> = Vec::new();
        if let Ok(iter) = v.try_iter() {
            for k in iter {
                let val = v.get_item(&k).unwrap_or(minijinja::Value::UNDEFINED);
                pairs.push((k.to_string(), k, val));
            }
        }
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        let out: Vec<minijinja::Value> = pairs
            .into_iter()
            .map(|(_, k, val)| minijinja::Value::from(vec![k, val]))
            .collect();
        Ok(minijinja::Value::from(out))
    });
    env.add_filter("tojson", |v: minijinja::Value| -> Result<String, minijinja::Error> {
        serde_json::to_string(&v).map_err(|e| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string()))
    });
    env.add_template("chat", template_src).context("compile gemma4 chat_template.jinja")?;
    let tmpl = env.get_template("chat")?;
    // Official Google Gemma-4 `chat_template.jinja` checks `item['type'] == 'image'` rather than
    // OpenAI's `'image_url'`. Normalize `image_url` -> `image` on a temporary view when the
    // template does not reference `image_url` directly so OpenAI Vision clients always emit `<|image|>`.
    let norm_messages;
    let render_messages: &[Value] = if !prep.images.is_empty() && !template_src.contains("image_url") {
        norm_messages = prep
            .messages
            .iter()
            .map(|m| {
                let mut cloned = m.clone();
                if let Some(parts) = cloned.get_mut("content").and_then(Value::as_array_mut) {
                    for part in parts.iter_mut() {
                        if let Some(obj) = part.as_object_mut() {
                            if obj.get("type").and_then(Value::as_str) == Some("image_url") {
                                obj.insert("type".to_string(), Value::String("image".to_string()));
                            }
                        }
                    }
                }
                cloned
            })
            .collect::<Vec<_>>();
        &norm_messages
    } else {
        &prep.messages
    };
    let mut ctx = serde_json::Map::new();
    for (k, v) in &prep.extra_template_kwargs {
        ctx.insert(k.clone(), v.clone());
    }
    ctx.insert("messages".into(), Value::Array(render_messages.to_vec()));
    ctx.insert(
        "tools".into(),
        match &prep.tools {
            Some(t) => Value::Array(t.clone()),
            None => Value::Null,
        },
    );
    ctx.insert("add_generation_prompt".into(), Value::Bool(add_generation_prompt));
    ctx.insert("enable_thinking".into(), Value::Bool(prep.enable_thinking));
    ctx.insert("preserve_thinking".into(), Value::Bool(prep.preserve_thinking));
    ctx.insert("bos_token".into(), Value::String(super::special::BOS_TOKEN.into()));
    ctx.insert("eos_token".into(), Value::String(super::special::EOS_TOKEN.into()));
    let rendered = tmpl
        .render(Value::Object(ctx))
        .context("render gemma4 chat_template.jinja")?;
    Ok(rendered)
}

/// Returns true when the rendered generation prompt already opened `<|channel>thought\n`
/// (e.g., continuing after a `tool_response` turn with `enable_thinking = true`), so the
/// output parser starts in `InThought` state instead of waiting for a second opening tag.
pub fn prompt_opens_thought(rendered: &str) -> bool {
    rendered.ends_with(super::special::THOUGHT_OPEN)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_string_tool_arguments_and_extracts_images() {
        let body = serde_json::json!({
            "messages": [
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    {"type": "text", "text": "What is in this image?"}
                ]},
                {"role": "assistant", "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{\"q\":\"cat\",\"n\":3}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_1", "content": "feline"}
            ],
            "enable_thinking": true
        });
        let p = prepare_request(&body, false).unwrap();
        assert!(p.enable_thinking);
        assert_eq!(p.images.len(), 1);
        assert_eq!(p.images[0].url, "data:image/png;base64,AAAA");
        let args = p.messages[1].pointer("/tool_calls/0/function/arguments").unwrap();
        assert!(args.is_object());
        assert_eq!(args["q"], "cat");
        assert_eq!(args["n"], 3);
    }

    #[test]
    fn renders_real_gemma4_jinja_template_all_modes() {
        // Test against the canonical Google Gemma 4 chat_template.jinja when present in /tmp/gemma4_meta,
        // and always test an embedded subset exercising dictsort, .get(), .split(), tools, thinking, and vision.
        let mini_tmpl = r#"{{- bos_token -}}
{%- if enable_thinking or tools or (messages and messages[0]['role'] == 'system') -%}
{{- '<|turn>system\n' -}}
{%- if enable_thinking -%}{{- '<|think|>\n' -}}{%- endif -%}
{%- if messages and messages[0]['role'] == 'system' -%}{{- messages[0]['content'] | trim -}}{%- set msgs = messages[1:] -%}{%- else -%}{%- set msgs = messages -%}{%- endif -%}
{%- if tools -%}{%- for t in tools -%}{{- '<|tool>declaration:' + t['function']['name'] + '<tool|>' -}}{%- endfor -%}{%- endif -%}
{{- '<turn|>\n' -}}
{%- else -%}{%- set msgs = messages -%}{%- endif -%}
{%- for m in msgs -%}
{{- '<|turn>' + ('model' if m['role'] == 'assistant' else m['role']) + '\n' -}}
{%- if m.get('tool_calls') -%}
{%- for tc in m.get('tool_calls') -%}
{{- '<|tool_call>call:' + tc['function']['name'] + '{' -}}
{%- for k, v in tc['function']['arguments'] | dictsort -%}{{- k -}}:{{- v -}}{%- if not loop.last %},{% endif -%}{%- endfor -%}
{{- '}<tool_call|>' -}}
{%- endfor -%}
{%- endif -%}
{%- if m.get('content') is string -%}{{- m['content'] -}}{%- elif m.get('content') is sequence -%}
{%- for it in m['content'] -%}{%- if it.get('type') == 'image_url' -%}{{- '<|image|>' -}}{%- elif it.get('type') == 'text' -%}{{- it['text'] -}}{%- endif -%}{%- endfor -%}
{%- endif -%}
{{- '<turn|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|turn>model\n' -}}{%- if not enable_thinking -%}{{- '<|channel>thought\n<channel|>' -}}{%- endif -%}{%- endif -%}"#;

        let body = serde_json::json!({
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
                    {"type": "text", "text": "Look up Paris."}
                ]},
                {"role": "assistant", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "weather", "arguments": "{\"z\":1,\"a\":\"Paris\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "18C sunny"}
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "tags": {"type": "array", "items": {"type": "string"}}
                        },
                        "required": ["city"]
                    }
                }
            }],
            "enable_thinking": true
        });
        let prep = prepare_request(&body, true).unwrap();
        let out = render_template(mini_tmpl, &prep, true).unwrap();
        assert!(out.contains("<|think|>\n"));
        assert!(out.contains("<|image|>Look up Paris."));
        assert!(out.contains("<|tool_call>call:weather{a:Paris,z:1}<tool_call|>"));

        // Also exercise the full 390-line canonical Google Gemma 4 template if present on disk
        let real_candidates = [
            std::path::Path::new("/tmp/gemma4_meta/sc4_template.jinja"),
            std::path::Path::new("/path/to/models/gemma-4-31B-it-NVFP4-RedHatAI/chat_template.jinja"),
        ];
        if let Some(real_path) = real_candidates.iter().find(|p| p.is_file()) {
            let full_tmpl = std::fs::read_to_string(real_path).unwrap();
            let rendered_think = render_template(&full_tmpl, &prep, true).unwrap();
            assert!(rendered_think.starts_with("<bos><|turn>system\n<|think|>\nBe concise."));
            assert!(rendered_think.contains("<|tool>declaration:weather{"));
            assert!(rendered_think.contains("<|image|>Look up Paris."));
            assert!(rendered_think.contains("<|tool_call>call:weather{a:<|\"|>Paris<|\"|>,z:1}<tool_call|>"));
            assert!(rendered_think.contains("<|tool_response>response:weather{value:<|\"|>18C sunny<|\"|>}<tool_response|>"));
            assert!(prompt_opens_thought(&rendered_think), "post-tool-response thinking prompt must end with <|channel>thought\\n");

            let body_simple = serde_json::json!({"messages": [{"role": "user", "content": "hi"}], "enable_thinking": false});
            let prep_simple = prepare_request(&body_simple, false).unwrap();
            let rendered_nothink = render_template(&full_tmpl, &prep_simple, true).unwrap();
            assert!(rendered_nothink.ends_with("<|turn>model\n<|channel>thought\n<channel|>"));
            assert!(!prompt_opens_thought(&rendered_nothink));

            // Exercise `items.type` as an array (triggers `| map('upper') | list` on line 51 of real template)
            let body_union_items = serde_json::json!({
                "messages": [{"role": "user", "content": "test union schema"}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "batch_read",
                        "description": "Read items",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "ids": {"type": "array", "items": {"type": ["string", "null"]}}
                            }
                        }
                    }
                }]
            });
            let prep_union = prepare_request(&body_union_items, true).unwrap();
            let rendered_union = render_template(&full_tmpl, &prep_union, true).unwrap();
            assert!(rendered_union.contains("declaration:batch_read"));
            assert!(rendered_union.contains("STRING"));
        }
    }

    #[test]
    fn handles_thinking_object_no_think_and_tool_choice_none() {
        let b_disabled = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "disabled"}
        });
        assert!(!prepare_request(&b_disabled, true).unwrap().enable_thinking);

        let b_enabled = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "enabled"}
        });
        assert!(prepare_request(&b_enabled, false).unwrap().enable_thinking);

        let b_no_think = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "no_think"
        });
        assert!(!prepare_request(&b_no_think, true).unwrap().enable_thinking);

        let b_num_zero = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": 0
        });
        assert!(!prepare_request(&b_num_zero, true).unwrap().enable_thinking);

        let b_nested_zero = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning": {"effort": 0}
        });
        assert!(!prepare_request(&b_nested_zero, true).unwrap().enable_thinking);

        let b_tool_none = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "foo"}}],
            "tool_choice": "none"
        });
        assert!(prepare_request(&b_tool_none, true).unwrap().tools.is_none());

        let b_tool_auto = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "foo"}}],
            "tool_choice": "auto"
        });
        assert_eq!(prepare_request(&b_tool_auto, true).unwrap().tools.unwrap().len(), 1);
    }

    #[test]
    fn openai_image_url_renders_with_hf_image_template() {
        let hf_tmpl = r#"{%- for m in messages -%}{%- for it in m['content'] -%}{%- if it['type'] == 'image' -%}{{- '<|image|>' -}}{%- elif it['type'] == 'text' -%}{{- it['text'] -}}{%- endif -%}{%- endfor -%}{%- endfor -%}"#;
        let body = serde_json::json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
                    {"type": "text", "text": "What color?"}
                ]
            }]
        });
        let prep = prepare_request(&body, false).unwrap();
        assert_eq!(prep.images.len(), 1);
        let out = render_template(hf_tmpl, &prep, false).unwrap();
        assert_eq!(out, "<|image|>What color?");
    }

    #[test]
    fn chat_template_kwargs_forwards_extras_and_validates_types() {
        let tmpl = r#"custom={{ custom_flag | default('none') }}|preserve={{ preserve_thinking }}"#;
        let body = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"preserve_thinking": true, "custom_flag": "hello"}
        });
        let prep = prepare_request(&body, true).unwrap();
        assert!(prep.preserve_thinking);
        assert_eq!(render_template(tmpl, &prep, false).unwrap(), "custom=hello|preserve=true");

        // Non-object chat_template_kwargs, non-bool preserve_thinking, and engine-key overrides fail.
        assert!(prepare_request(
            &serde_json::json!({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": "bad"}),
            true,
        ).is_err());
        assert!(prepare_request(
            &serde_json::json!({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"preserve_thinking": "yes"}}),
            true,
        ).is_err());
        assert!(prepare_request(
            &serde_json::json!({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"messages": []}}),
            true,
        ).is_err());
    }
}
