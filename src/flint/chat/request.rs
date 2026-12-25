//! OpenAI `/v1/chat/completions` JSON -> rendered Flint 1.1 prompt (`chat_template.jinja`) + token IDs
//! + tool catalogue + thinking control.

use super::parse::ToolCatalogue;
use crate::tokenizer::{ChatMessage, QwenTokenizer, ThinkingMode};
use serde_json::Value;

#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: u16,
    pub kind: &'static str,
    pub code: Option<&'static str>,
    pub message: String,
}

impl ApiError {
    pub fn bad(message: impl Into<String>) -> Self {
        Self { status: 400, kind: "invalid_request_error", code: None, message: message.into() }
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

#[derive(Debug, Clone, Default)]
pub struct Defaults {
    pub max_seq_len: usize,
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
    /// Prefix-cache safe boundary (prompt rendered with `add_generation_prompt=false`).
    pub prefix_boundary_len: usize,
    pub enable_thinking: bool,
    pub think_budget_choice: crate::request_opts::BudgetChoice,
    pub catalogue: ToolCatalogue,
    pub tools_offered: bool,
    pub tool_choice: ToolChoice,
    pub max_calls: Option<usize>,
}

fn parse_tool_choice(v: Option<&Value>) -> Result<(ToolChoice, Option<String>), ApiError> {
    match v {
        None | Some(Value::Null) => Ok((ToolChoice::Auto, None)),
        Some(Value::String(s)) => match s.as_str() {
            "auto" => Ok((ToolChoice::Auto, None)),
            "none" => Ok((ToolChoice::None, None)),
            "required" => Ok((ToolChoice::Required, None)),
            o => Err(ApiError::bad(format!("'tool_choice' {o:?} must be auto, none, required, or a function"))),
        },
        Some(o) => match o.pointer("/function/name").and_then(|n| n.as_str()) {
            Some(n) => Ok((ToolChoice::Named, Some(n.to_string()))),
            None => Err(ApiError::bad("'tool_choice' object missing function.name")),
        },
    }
}

pub fn render(body: &Value, d: &Defaults, tok: &QwenTokenizer) -> Result<Rendered, ApiError> {
    let msgs_json = body
        .get("messages")
        .and_then(|m| m.as_array())
        .filter(|a| !a.is_empty())
        .ok_or_else(|| ApiError::bad("'messages' must be a non-empty list"))?;
    let mut messages: Vec<ChatMessage> = msgs_json
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let mut cm = serde_json::from_value::<ChatMessage>(m.clone())
                .map_err(|e| ApiError::bad(format!("messages[{i}]: {e}")))?;
            // Flint's native chat template distinguishes `<|developer|>` (`150018`) from `<|system|>`.
            if m.get("role").and_then(Value::as_str) == Some("developer") {
                cm.role = "developer".to_string();
            }
            Ok(cm)
        })
        .collect::<Result<_, ApiError>>()?;

    if let Some(m) = messages.iter().find(|m| !m.unsupported_parts.is_empty()) {
        return Err(ApiError::bad(format!(
            "content part {:?} is not supported by Flint 1.1 (text-only model)",
            m.unsupported_parts[0]
        ))
        .code("unsupported_content"));
    }
    if messages.iter().any(|m| !m.images.is_empty()) {
        return Err(ApiError::bad("Flint 1.1 is a text-only model; image inputs are not supported")
            .code("unsupported_content"));
    }

    // Ensure non-assistant `None` content becomes `""` so `flint_text(m.content)` never renders `"none"`.
    for m in &mut messages {
        if m.role != "assistant" && m.content.is_none() {
            m.content = Some(String::new());
        }
    }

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
        crate::request_opts::append_force_line_to_chat_messages(&mut messages, &line);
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
    let resolved = crate::reasoning_opts::resolve_request(body, &srv, true)
        .map_err(ApiError::bad)?;
    let enable_thinking = resolved.enable_thinking;
    let effort = resolved.effort.map(|e| e.as_openai_str());
    let server_mode = d.thinking_mode.unwrap_or(ThinkingMode::Auto);
    let mut kwargs = kw.cloned().unwrap_or_else(|| serde_json::json!({}));
    kwargs["enable_thinking"] = Value::Bool(enable_thinking);

    let mut prompt_text = tok
        .apply_chat_template(&messages, prompt_tools, effort, Some(&kwargs), server_mode)
        .map_err(|e| ApiError::bad(format!("{e:#}")))?;
    let trunc_limit = crate::request_opts::parse_truncate_prompt_tokens(body).map_err(ApiError::bad)?;
    let mut prompt_ids = tok
        .encode(&prompt_text, false)
        .map_err(|e| ApiError::bad(format!("tokenizer: {e:#}")))?;
    if !enable_thinking && prompt_ids.last() == Some(&super::TOK_ASSISTANT) {
        prompt_text.push_str("<think></think>");
        prompt_ids.push(super::TOK_THINK_OPEN);
        prompt_ids.push(super::TOK_THINK_CLOSE);
    }
    crate::request_opts::apply_truncate_prompt_tokens(&mut prompt_ids, trunc_limit, false)
        .map_err(ApiError::bad)?;
    if prompt_ids.is_empty() {
        return Err(ApiError::bad("rendered prompt is empty"));
    }
    if d.max_seq_len > 0 && prompt_ids.len() + 1 > d.max_seq_len {
        return Err(ApiError::bad(format!(
            "maximum context length is {} tokens, prompt has {}",
            d.max_seq_len,
            prompt_ids.len()
        ))
        .code("context_length_exceeded"));
    }

    let prefix_boundary_len = prompt_ids.len().saturating_sub(1);

    let max_calls = match body.get("parallel_tool_calls") {
        Some(Value::Bool(false)) => Some(1),
        _ => None,
    };

    Ok(Rendered {
        prompt_text,
        prompt_ids,
        prefix_boundary_len,
        enable_thinking,
        think_budget_choice: resolved.budget_choice,
        catalogue,
        tools_offered: offered,
        tool_choice: choice,
        max_calls,
    })
}
