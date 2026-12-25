//! Universal, family-agnostic `reasoning_effort` / `thinking` / `enable_thinking` / `reasoning`
//! request parser shared across every serving model family.
//!
//! Normalizes every client convention so NO family silently drops `reasoning_effort: 0`, `"0"`,
//! `"none"`, `"off"`, `"no_think"`, `"disabled"`, `"minimal"`, `"medium"`, `"thinking": false`,
//! `"thinking": {"type": "disabled"}`, `"reasoning": {"effort": ...}`, or CLI defaults
//! (`--reasoning-effort`, `--thinking`):
//!
//! - Effort sources (highest to lowest priority):
//!   1. `chat_template_kwargs.reasoning_effort` / `chat_template_kwargs.thinking_effort`
//!   2. Top-level `reasoning_effort` / `thinking_effort`
//!   3. Nested `reasoning` (bool, number, string, or `{"effort": ...}`)
//!   4. Server CLI `--reasoning-effort`
//! - Explicit thinking toggle sources (highest to lowest priority):
//!   1. `chat_template_kwargs.enable_thinking`
//!   2. Top-level `enable_thinking`
//!   3. Top-level `thinking` (bool, `"on"|"off"|"enabled"|"disabled"|"0"|"1"`, or `{"type": "enabled"|"disabled"}`)
//!   4. Nested `reasoning` (`false`/`true` or `{"enabled": bool}`)
//!   5. Effort == `EffortLevel::None` (e.g. `0`, `0.0`, `"0"`, `"none"`, `"off"`, `"no_think"`, `"disabled"`) -> disables thinking
//!   6. Server CLI `--thinking on|off` (or `--reasoning-effort none|off|0`)
//!   7. Model family default (`default_thinking`)

use serde::Deserializer;
use serde_json::Value;

/// Canonical cross-family reasoning effort tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffortLevel {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl EffortLevel {
    pub fn is_off(self) -> bool {
        matches!(self, Self::None)
    }

    pub fn as_openai_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }

    /// Map onto GLM-5.3 / GLM-5.3-Flash's `chat_template.jinja` `Reasoning Effort:` system header.
    /// Returns `None` when thinking is disabled so the prompt omits `<|system|>Reasoning Effort: Max`
    /// (matching `{%- if effective_reasoning_effort is not none -%}` in `chat_template.jinja`).
    pub fn as_glm53_header(effort: Option<Self>, enable_thinking: bool) -> Option<&'static str> {
        if !enable_thinking {
            return None;
        }
        match effort {
            Some(Self::None) => None,
            Some(Self::Minimal | Self::Low) => Some("Low"),
            Some(Self::Medium | Self::High) => Some("High"),
            Some(Self::XHigh | Self::Max) | None => Some("Max"),
        }
    }

    /// Map onto Kimi-K3.1's `thinking_effort` template vocabulary (`low | medium | high | max`).
    pub fn as_kimi31_effort(effort: Option<Self>, enable_thinking: bool) -> Option<&'static str> {
        if !enable_thinking {
            return None;
        }
        match effort {
            None | Some(Self::None) => None,
            Some(Self::Minimal | Self::Low) => Some("low"),
            Some(Self::Medium) => Some("medium"),
            Some(Self::High) => Some("high"),
            Some(Self::XHigh | Self::Max) => Some("max"),
        }
    }

    /// Map onto Hy4-flash's `chat_template.jinja` `reasoning_effort` vocabulary (`'no_think' | 'high'`).
    pub fn as_hy4_effort(effort: Option<Self>, enable_thinking: bool) -> &'static str {
        if !enable_thinking || matches!(effort, Some(Self::None)) {
            "no_think"
        } else {
            "high"
        }
    }
}

/// Server-wide reasoning defaults read from `--reasoning-effort` and `--thinking`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServerReasoningDefaults {
    pub effort: Option<String>,
    pub thinking: Option<bool>,
}

impl ServerReasoningDefaults {
    pub fn from_args(args: &[String]) -> Self {
        let effort = crate::opt_or_arg(args, "--reasoning-effort")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let thinking = crate::opt_or_arg(args, "--thinking").and_then(|s| {
            match s.trim().to_ascii_lowercase().as_str() {
                "on" | "true" | "1" | "enabled" => Some(true),
                "off" | "false" | "0" | "disabled" | "none" => Some(false),
                _ => None, // "auto" or unrecognized -> model default
            }
        });
        Self { effort, thinking }
    }

    /// Resolve whether thinking is enabled by default for servers that only store a boolean default.
    pub fn default_thinking_enabled(&self, model_default: bool) -> bool {
        if let Some(b) = self.thinking {
            return b;
        }
        if let Some(s) = self.effort.as_deref() {
            if let Ok(Some(e)) = parse_effort_str(s) {
                return !e.is_off();
            }
        }
        model_default
    }
}

/// Resolved request-level reasoning configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedReasoning {
    pub enable_thinking: bool,
    pub effort: Option<EffortLevel>,
    pub budget: Option<usize>,
    pub budget_choice: crate::request_opts::BudgetChoice,
}

pub fn parse_effort_number(x: f64) -> Result<EffortLevel, String> {
    if !x.is_finite() || !(0.0..=100.0).contains(&x) {
        return Err(format!(
            "reasoning_effort {x} is out of range (expected 0..=1.0 or 0..=100)"
        ));
    }
    if x == 0.0 {
        return Ok(EffortLevel::None);
    }
    let u = if x <= 1.0 { x } else { x / 100.0 };
    if u <= 0.15 {
        Ok(EffortLevel::Minimal)
    } else if u <= 0.35 {
        Ok(EffortLevel::Low)
    } else if u <= 0.70 {
        Ok(EffortLevel::Medium)
    } else if u <= 0.90 {
        Ok(EffortLevel::High)
    } else if u < 1.0 {
        Ok(EffortLevel::XHigh)
    } else {
        Ok(EffortLevel::Max)
    }
}

pub fn parse_effort_str(raw: &str) -> Result<Option<EffortLevel>, String> {
    let k = raw.trim().to_ascii_lowercase();
    if k.is_empty() {
        return Ok(None);
    }
    match k.as_str() {
        "none" | "off" | "no_think" | "nothink" | "disabled" | "false" => {
            Ok(Some(EffortLevel::None))
        }
        "minimal" => Ok(Some(EffortLevel::Minimal)),
        "low" => Ok(Some(EffortLevel::Low)),
        "medium" | "med" => Ok(Some(EffortLevel::Medium)),
        "high" => Ok(Some(EffortLevel::High)),
        "xhigh" | "extra_high" | "very_high" => Ok(Some(EffortLevel::XHigh)),
        "max" => Ok(Some(EffortLevel::Max)),
        "on" | "true" | "enabled" => Ok(Some(EffortLevel::High)),
        _ => {
            if let Ok(x) = k.parse::<f64>() {
                return parse_effort_number(x).map(Some);
            }
            Err(format!(
                "reasoning_effort must be none|minimal|low|medium|high|xhigh|max or a number in 0..=1 (got {raw:?})"
            ))
        }
    }
}

pub fn parse_effort_value(v: &Value) -> Result<Option<EffortLevel>, String> {
    match v {
        Value::Null => Ok(None),
        Value::Bool(false) => Ok(Some(EffortLevel::None)),
        Value::Bool(true) => Ok(Some(EffortLevel::High)),
        Value::Number(n) => {
            let x = n
                .as_f64()
                .ok_or_else(|| "reasoning_effort must be a finite number".to_string())?;
            parse_effort_number(x).map(Some)
        }
        Value::String(s) => parse_effort_str(s),
        _ => Err("reasoning_effort must be a string, number, or boolean".into()),
    }
}

/// Normalize a JSON effort value into a lowercase OpenAI effort string for shared `server::*` routes.
/// Numeric values (JSON numbers or numeric strings like `"0"`, `"0.2"`, `"0.5"`) map onto
/// `"none"|"minimal"|"low"|"medium"|"high"|"xhigh"|"max"`; non-numeric strings pass through
/// trimmed/lowercased so existing validation messages stay intact.
pub fn normalize_effort_value_to_str(v: &Value) -> Result<Option<String>, String> {
    match v {
        Value::Null => Ok(None),
        Value::Bool(false) => Ok(Some("none".to_string())),
        Value::Bool(true) => Ok(Some("high".to_string())),
        Value::Number(n) => {
            let x = n
                .as_f64()
                .ok_or_else(|| "reasoning_effort must be a finite number".to_string())?;
            Ok(Some(parse_effort_number(x)?.as_openai_str().to_string()))
        }
        Value::String(s) => {
            let k = s.trim().to_ascii_lowercase();
            if k.is_empty() {
                return Ok(Some(k));
            }
            if matches!(k.as_str(), "nothink" | "disabled" | "false") {
                return Ok(Some("none".to_string()));
            }
            if let Ok(x) = k.parse::<f64>() {
                return Ok(Some(parse_effort_number(x)?.as_openai_str().to_string()));
            }
            Ok(Some(k))
        }
        _ => Err("reasoning_effort must be a string, number, or boolean".into()),
    }
}

/// Serde custom deserializer for `Option<String>` effort fields (`ChatRequest::reasoning_effort`)
/// accepting JSON numbers (`0`, `0.0`, `0.5`, ...), booleans, or strings without rejecting `0` as 422.
pub fn deserialize_effort_opt<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let opt = Option::<Value>::deserialize(deserializer)?;
    match opt {
        None | Some(Value::Null) => Ok(None),
        Some(v) => normalize_effort_value_to_str(&v).map_err(serde::de::Error::custom),
    }
}

use serde::Deserialize;

fn parse_budget_choice_field(v: &Value, field: &str) -> Result<crate::request_opts::BudgetChoice, String> {
    crate::request_opts::parse_budget_choice(Some(v), field, true)
}

fn parse_thinking_switch_choice(
    v: Option<&Value>,
) -> Result<(Option<bool>, crate::request_opts::BudgetChoice), String> {
    use crate::request_opts::BudgetChoice;
    match v {
        None | Some(Value::Null) => Ok((None, BudgetChoice::Unset)),
        Some(Value::Bool(b)) => Ok((Some(*b), BudgetChoice::Unset)),
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "on" | "true" | "enabled" | "1" => Ok((Some(true), BudgetChoice::Unset)),
            "off" | "false" | "disabled" | "0" | "none" => Ok((Some(false), BudgetChoice::Unset)),
            _ => Err("'thinking' must be a boolean or {\"type\": \"enabled\" | \"disabled\"}".into()),
        },
        Some(Value::Object(o)) => {
            let budget = match o.get("budget_tokens").filter(|x| !x.is_null()) {
                Some(bv) => parse_budget_choice_field(bv, "thinking.budget_tokens")?,
                None => BudgetChoice::Unset,
            };
            let sw = match o
                .get("type")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref()
            {
                Some("enabled" | "on" | "true") => Some(true),
                Some("disabled" | "off" | "none" | "false") => Some(false),
                None if !matches!(budget, BudgetChoice::Unset) => Some(true),
                _ => return Err("'thinking.type' must be \"enabled\" or \"disabled\"".into()),
            };
            Ok((sw, budget))
        }
        Some(_) => Err("'thinking' must be a boolean or {\"type\": \"enabled\" | \"disabled\"}".into()),
    }
}

/// Parse `thinking` / `enable_thinking` toggle (bool, string, or `{"type": "enabled"|"disabled", "budget_tokens": N}`).
pub fn parse_thinking_switch(v: Option<&Value>) -> Result<(Option<bool>, Option<usize>), String> {
    let (sw, bc) = parse_thinking_switch_choice(v)?;
    Ok((sw, bc.resolve(None)))
}

fn parse_nested_reasoning_choice(
    v: Option<&Value>,
) -> Result<(Option<EffortLevel>, Option<bool>, crate::request_opts::BudgetChoice), String> {
    use crate::request_opts::BudgetChoice;
    let Some(val) = v.filter(|x| !x.is_null()) else {
        return Ok((None, None, BudgetChoice::Unset));
    };
    match val {
        Value::Bool(true) => Ok((None, Some(true), BudgetChoice::Unset)),
        Value::Bool(false) => Ok((Some(EffortLevel::None), Some(false), BudgetChoice::Unset)),
        Value::Number(_) | Value::String(_) => {
            let eff = parse_effort_value(val)?;
            let sw = eff.and_then(|e| if e.is_off() { Some(false) } else { None });
            Ok((eff, sw, BudgetChoice::Unset))
        }
        Value::Object(o) => {
            let eff = match o.get("effort").filter(|x| !x.is_null()) {
                Some(ev) => parse_effort_value(ev)?,
                None => None,
            };
            let enabled = match o.get("enabled").filter(|x| !x.is_null()) {
                Some(Value::Bool(b)) => Some(*b),
                Some(_) => return Err("'reasoning.enabled' must be a boolean".into()),
                None => None,
            };
            let budget = if let Some(mv) = o.get("max_tokens").filter(|x| !x.is_null()) {
                parse_budget_choice_field(mv, "reasoning.max_tokens")?
            } else if let Some(bv) = o.get("budget_tokens").filter(|x| !x.is_null()) {
                parse_budget_choice_field(bv, "reasoning.budget_tokens")?
            } else {
                BudgetChoice::Unset
            };
            let eff_final = match (eff, enabled) {
                (None, Some(false)) => Some(EffortLevel::None),
                (e, _) => e,
            };
            Ok((eff_final, enabled, budget))
        }
        _ => Err("'reasoning' must be an object, string, number, or boolean".into()),
    }
}

/// Parse nested `reasoning` field (`false`, `true`, `0`, `"low"`, or `{"effort": ..., "enabled": ..., "max_tokens": ...}`).
pub fn parse_nested_reasoning(
    v: Option<&Value>,
) -> Result<(Option<EffortLevel>, Option<bool>, Option<usize>), String> {
    let (eff, sw, bc) = parse_nested_reasoning_choice(v)?;
    Ok((eff, sw, bc.resolve(None)))
}

/// Universal per-request reasoning & thinking resolver shared by all serving families.
pub fn resolve_request(
    body: &Value,
    server: &ServerReasoningDefaults,
    default_thinking: bool,
) -> Result<ResolvedReasoning, String> {
    let (nest_eff, nest_enabled, nest_budget) = parse_nested_reasoning_choice(body.get("reasoning"))?;

    // Effort precedence: chat_template_kwargs > top-level > nested reasoning.effort > server CLI
    let req_eff_val = body
        .pointer("/chat_template_kwargs/reasoning_effort")
        .or_else(|| body.pointer("/chat_template_kwargs/thinking_effort"))
        .or_else(|| body.get("reasoning_effort"))
        .or_else(|| body.get("thinking_effort"))
        .filter(|v| !v.is_null());
    let req_eff = match req_eff_val {
        Some(v) => parse_effort_value(v)?,
        None => nest_eff,
    };
    let srv_eff = match server.effort.as_deref() {
        Some(s) => parse_effort_str(s)?,
        None => None,
    };
    let effort = req_eff.or(srv_eff);

    // Explicit thinking toggle precedence:
    //   chat_template_kwargs.enable_thinking > chat_template_kwargs.thinking >
    //   top-level enable_thinking > top-level thinking > reasoning.enabled
    let ctk_think = match body
        .pointer("/chat_template_kwargs/enable_thinking")
        .or_else(|| body.pointer("/chat_template_kwargs/thinking"))
        .filter(|v| !v.is_null())
    {
        Some(v) => parse_thinking_switch_choice(Some(v))?.0,
        None => None,
    };
    let top_enable = match body.get("enable_thinking").filter(|v| !v.is_null()) {
        Some(v) => parse_thinking_switch_choice(Some(v))?.0,
        None => None,
    };
    let (top_think, think_obj_budget) = parse_thinking_switch_choice(body.get("thinking"))?;
    let explicit_think = ctk_think.or(top_enable).or(top_think).or(nest_enabled);

    let enable_thinking = if let Some(b) = explicit_think {
        b
    } else if let Some(e) = req_eff {
        !e.is_off()
    } else if let Some(b) = server.thinking {
        b
    } else if let Some(e) = srv_eff {
        !e.is_off()
    } else {
        default_thinking
    };

    let b1 = crate::request_opts::parse_budget_choice(body.get("thinking_token_budget"), "thinking_token_budget", true)?;
    let b2 = crate::request_opts::parse_budget_choice(body.get("think_budget"), "think_budget", true)?;
    let b3 = crate::request_opts::parse_budget_choice(body.get("thinking_budget"), "thinking_budget", true)?;
    let b4 = crate::request_opts::parse_budget_choice(body.get("max_thinking_tokens"), "max_thinking_tokens", true)?;
    let budget_choice = b1
        .or_else_choice(b2)
        .or_else_choice(b3)
        .or_else_choice(b4)
        .or_else_choice(nest_budget)
        .or_else_choice(think_obj_budget);
    let budget = budget_choice.resolve(None);

    Ok(ResolvedReasoning {
        enable_thinking,
        effort,
        budget,
        budget_choice,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn numeric_and_string_zero_disable_thinking_universally() {
        let d = ServerReasoningDefaults::default();
        for body in [
            json!({"reasoning_effort": 0}),
            json!({"reasoning_effort": 0.0}),
            json!({"reasoning_effort": "0"}),
            json!({"reasoning_effort": "0.0"}),
            json!({"reasoning_effort": "none"}),
            json!({"reasoning_effort": "OFF"}),
            json!({"reasoning_effort": "no_think"}),
            json!({"reasoning_effort": "disabled"}),
            json!({"reasoning_effort": false}),
            json!({"chat_template_kwargs": {"reasoning_effort": 0}}),
            json!({"thinking": false}),
            json!({"thinking": "off"}),
            json!({"thinking": {"type": "disabled"}}),
            json!({"enable_thinking": false}),
            json!({"reasoning": false}),
            json!({"reasoning": 0}),
            json!({"reasoning": {"effort": 0}}),
            json!({"reasoning": {"effort": "none"}}),
            json!({"reasoning": {"enabled": false}}),
        ] {
            let r = resolve_request(&body, &d, true).unwrap_or_else(|e| panic!("failed for {body}: {e}"));
            assert!(
                !r.enable_thinking,
                "expected enable_thinking=false for {body}, got {r:?}"
            );
            assert_eq!(
                EffortLevel::as_glm53_header(r.effort, r.enable_thinking),
                None,
                "expected no GLM-5.3 Reasoning Effort header when off for {body}"
            );
        }
    }

    #[test]
    fn effort_tiers_and_budgets_resolve_cleanly() {
        let d = ServerReasoningDefaults::default();
        let low = resolve_request(&json!({"reasoning_effort": 0.2}), &d, true).unwrap();
        assert!(low.enable_thinking);
        assert_eq!(low.effort, Some(EffortLevel::Low));
        assert_eq!(EffortLevel::as_glm53_header(low.effort, low.enable_thinking), Some("Low"));

        let med = resolve_request(&json!({"reasoning_effort": "medium"}), &d, true).unwrap();
        assert!(med.enable_thinking);
        assert_eq!(med.effort, Some(EffortLevel::Medium));
        assert_eq!(EffortLevel::as_glm53_header(med.effort, med.enable_thinking), Some("High"));

        let def = resolve_request(&json!({}), &d, true).unwrap();
        assert!(def.enable_thinking);
        assert_eq!(def.effort, None);
        assert_eq!(EffortLevel::as_glm53_header(def.effort, def.enable_thinking), Some("Max"));

        let b = resolve_request(
            &json!({"reasoning": {"effort": "low", "max_tokens": 2048}}),
            &d,
            true,
        )
        .unwrap();
        assert_eq!(b.effort, Some(EffortLevel::Low));
        assert_eq!(b.budget, Some(2048));
        assert_eq!(b.budget_choice, crate::request_opts::BudgetChoice::Cap(2048));

        // Explicit -1 on thinking_token_budget overrides nested reasoning.max_tokens and server defaults
        let unlim = resolve_request(
            &json!({"thinking_token_budget": -1, "reasoning": {"max_tokens": 512}}),
            &d,
            true,
        )
        .unwrap();
        assert_eq!(unlim.budget, None);
        assert_eq!(unlim.budget_choice, crate::request_opts::BudgetChoice::Unlimited);
        assert_eq!(unlim.budget_choice.resolve(Some(1024)), None);

        // `think_budget` alias works too
        let alias = resolve_request(&json!({"think_budget": 128}), &d, true).unwrap();
        assert_eq!(alias.budget, Some(128));
    }

    #[test]
    fn server_defaults_and_serde_deserializer_work() {
        let srv = ServerReasoningDefaults {
            effort: Some("low".into()),
            thinking: None,
        };
        let r = resolve_request(&json!({}), &srv, true).unwrap();
        assert!(r.enable_thinking);
        assert_eq!(r.effort, Some(EffortLevel::Low));

        let srv_off = ServerReasoningDefaults {
            effort: Some("0".into()),
            thinking: None,
        };
        let r2 = resolve_request(&json!({}), &srv_off, true).unwrap();
        assert!(!r2.enable_thinking);

        #[derive(serde::Deserialize)]
        struct Req {
            #[serde(default, deserialize_with = "deserialize_effort_opt")]
            reasoning_effort: Option<String>,
        }
        let a: Req = serde_json::from_value(json!({"reasoning_effort": 0})).unwrap();
        assert_eq!(a.reasoning_effort.as_deref(), Some("none"));
        let b: Req = serde_json::from_value(json!({"reasoning_effort": "0"})).unwrap();
        assert_eq!(b.reasoning_effort.as_deref(), Some("none"));
        let c: Req = serde_json::from_value(json!({"reasoning_effort": 0.2})).unwrap();
        assert_eq!(c.reasoning_effort.as_deref(), Some("low"));
        let d: Req = serde_json::from_value(json!({"reasoning_effort": "bogus"})).unwrap();
        assert_eq!(d.reasoning_effort.as_deref(), Some("bogus"));
    }
}
