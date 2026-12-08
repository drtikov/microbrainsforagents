//! Deterministic per-session resource quota tracker (`cpu_ms`, `memory_mb`, `tokens`, `spend_usd`, `deadline_ms`).
//!
//! Pure in-memory `std` data structures (safe on both native and `wasm32`).

use std::collections::HashMap;

use crate::json::{obj, JsonValue};

pub const PREEMPT_QUOTA_EXCEEDED: &str = "PREEMPT_QUOTA_EXCEEDED";
pub const SIMPLEX_DAMPING_STOP: &str = "SIMPLEX_DAMPING_STOP";

#[derive(Debug, Clone, PartialEq)]
pub struct QuotaBudget {
    pub max_cpu_ms: f64,
    pub max_memory_mb: f64,
    pub max_tokens: u64,
    pub max_spend_usd: f64,
    pub deadline_ms: f64,
    pub is_robot: bool,
    pub max_pids: u32,
}

impl Default for QuotaBudget {
    fn default() -> Self {
        Self {
            max_cpu_ms: 5000.0,
            max_memory_mb: 512.0,
            max_tokens: 100_000,
            max_spend_usd: 5.0,
            deadline_ms: 60_000.0,
            is_robot: false,
            max_pids: 64,
        }
    }
}

fn require_non_neg_finite(val: f64, name: &str) -> Result<f64, String> {
    if !val.is_finite() || val < 0.0 {
        return Err(format!("{name} must be finite and >= 0"));
    }
    Ok(val)
}

impl QuotaBudget {
    pub fn from_json(val: &JsonValue) -> Result<Self, String> {
        let def = Self::default();
        if val.as_object().is_none() {
            return Err("budget must be a JSON object".to_string());
        }
        let get_f64 = |k: &str, fallback: f64| -> Result<f64, String> {
            match val.get(k) {
                None | Some(JsonValue::Null) => Ok(fallback),
                Some(JsonValue::Number(n)) => require_non_neg_finite(*n, k),
                _ => Err(format!("{k} must be a number")),
            }
        };
        let max_tokens = match val.get("max_tokens") {
            None | Some(JsonValue::Null) => def.max_tokens,
            Some(JsonValue::Number(n)) if n.is_finite() && *n >= 0.0 => *n as u64,
            _ => return Err("max_tokens must be a non-negative integer".to_string()),
        };
        let is_robot = match val.get("is_robot") {
            None | Some(JsonValue::Null) => def.is_robot,
            Some(JsonValue::Bool(b)) => *b,
            _ => return Err("is_robot must be a boolean".to_string()),
        };
        let max_pids = match val.get("max_pids") {
            None | Some(JsonValue::Null) => def.max_pids,
            Some(JsonValue::Number(n)) if n.is_finite() && *n >= 1.0 => (*n as u32).max(1),
            _ => return Err("max_pids must be >= 1".to_string()),
        };
        Ok(Self {
            max_cpu_ms: get_f64("max_cpu_ms", def.max_cpu_ms)?,
            max_memory_mb: get_f64("max_memory_mb", def.max_memory_mb)?,
            max_tokens,
            max_spend_usd: get_f64("max_spend_usd", def.max_spend_usd)?,
            deadline_ms: get_f64("deadline_ms", def.deadline_ms)?,
            is_robot,
            max_pids,
        })
    }

    pub fn to_json(&self) -> JsonValue {
        obj(vec![
            ("max_cpu_ms", JsonValue::Number(self.max_cpu_ms)),
            ("max_memory_mb", JsonValue::Number(self.max_memory_mb)),
            ("max_tokens", JsonValue::Number(self.max_tokens as f64)),
            ("max_spend_usd", JsonValue::Number(self.max_spend_usd)),
            ("deadline_ms", JsonValue::Number(self.deadline_ms)),
            ("is_robot", JsonValue::Bool(self.is_robot)),
            ("max_pids", JsonValue::Number(self.max_pids as f64)),
        ])
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct QuotaUsage {
    pub cpu_ms: f64,
    pub memory_mb: f64,
    pub tokens: u64,
    pub spend_usd: f64,
    pub elapsed_ms: f64,
}

impl QuotaUsage {
    pub fn to_json(&self) -> JsonValue {
        obj(vec![
            ("cpu_ms", JsonValue::Number(self.cpu_ms)),
            ("memory_mb", JsonValue::Number(self.memory_mb)),
            ("tokens", JsonValue::Number(self.tokens as f64)),
            ("spend_usd", JsonValue::Number(self.spend_usd)),
            ("elapsed_ms", JsonValue::Number(self.elapsed_ms)),
        ])
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PreemptVerdict {
    pub session_id: String,
    pub allowed: bool,
    pub preempted: bool,
    pub preempt_action: Option<String>,
    pub exceeded_dimensions: Vec<String>,
    pub usage: QuotaUsage,
    pub budget: QuotaBudget,
    pub charges: u64,
}

impl PreemptVerdict {
    pub fn to_json(&self) -> JsonValue {
        let remaining = obj(vec![
            (
                "cpu_ms",
                JsonValue::Number((self.budget.max_cpu_ms - self.usage.cpu_ms).max(0.0)),
            ),
            (
                "memory_mb",
                JsonValue::Number((self.budget.max_memory_mb - self.usage.memory_mb).max(0.0)),
            ),
            (
                "tokens",
                JsonValue::Number(self.budget.max_tokens.saturating_sub(self.usage.tokens) as f64),
            ),
            (
                "spend_usd",
                JsonValue::Number((self.budget.max_spend_usd - self.usage.spend_usd).max(0.0)),
            ),
            (
                "deadline_ms",
                JsonValue::Number((self.budget.deadline_ms - self.usage.elapsed_ms).max(0.0)),
            ),
        ]);
        let exceeded = JsonValue::Array(
            self.exceeded_dimensions
                .iter()
                .map(|s| JsonValue::Str(s.clone()))
                .collect(),
        );
        let action = match &self.preempt_action {
            Some(a) => JsonValue::Str(a.clone()),
            None => JsonValue::Null,
        };
        obj(vec![
            ("session_id", JsonValue::Str(self.session_id.clone())),
            ("allowed", JsonValue::Bool(self.allowed)),
            ("preempted", JsonValue::Bool(self.preempted)),
            ("preempt_action", action),
            ("exceeded_dimensions", exceeded),
            ("usage", self.usage.to_json()),
            ("budget", self.budget.to_json()),
            ("remaining", remaining),
            ("charges", JsonValue::Number(self.charges as f64)),
        ])
    }
}

#[derive(Debug, Clone)]
struct SessionQuotaState {
    budget: QuotaBudget,
    usage: QuotaUsage,
    preempted: bool,
    exceeded_dimensions: Vec<String>,
    charges: u64,
}

impl SessionQuotaState {
    fn new(budget: QuotaBudget) -> Self {
        Self {
            budget,
            usage: QuotaUsage::default(),
            preempted: false,
            exceeded_dimensions: Vec::new(),
            charges: 0,
        }
    }

    fn evaluate_exceeded(&self) -> Vec<String> {
        let mut exceeded = Vec::new();
        if self.usage.cpu_ms > self.budget.max_cpu_ms {
            exceeded.push("cpu_ms".to_string());
        }
        if self.usage.memory_mb > self.budget.max_memory_mb {
            exceeded.push("memory_mb".to_string());
        }
        if self.usage.tokens > self.budget.max_tokens {
            exceeded.push("tokens".to_string());
        }
        if self.usage.spend_usd > self.budget.max_spend_usd {
            exceeded.push("spend_usd".to_string());
        }
        if self.usage.elapsed_ms > self.budget.deadline_ms {
            exceeded.push("deadline_ms".to_string());
        }
        exceeded
    }

    fn verdict(&self, session_id: &str) -> PreemptVerdict {
        let preempt_action = if self.preempted {
            Some(if self.budget.is_robot {
                SIMPLEX_DAMPING_STOP.to_string()
            } else {
                PREEMPT_QUOTA_EXCEEDED.to_string()
            })
        } else {
            None
        };
        PreemptVerdict {
            session_id: session_id.to_string(),
            allowed: !self.preempted,
            preempted: self.preempted,
            preempt_action,
            exceeded_dimensions: self.exceeded_dimensions.clone(),
            usage: self.usage.clone(),
            budget: self.budget.clone(),
            charges: self.charges,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct QuotaTracker {
    sessions: HashMap<String, SessionQuotaState>,
    default_budget: QuotaBudget,
}

impl QuotaTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_default_budget(default_budget: QuotaBudget) -> Self {
        Self {
            sessions: HashMap::new(),
            default_budget,
        }
    }

    fn normalize_session_id(session_id: &str) -> String {
        let trimmed = session_id.trim();
        if trimmed.is_empty() {
            "default".to_string()
        } else {
            trimmed.to_string()
        }
    }

    pub fn set_budget(&mut self, session_id: &str, budget: QuotaBudget) -> PreemptVerdict {
        let sid = Self::normalize_session_id(session_id);
        let default_b = self.default_budget.clone();
        let entry = self
            .sessions
            .entry(sid.clone())
            .or_insert_with(|| SessionQuotaState::new(default_b));
        entry.budget = budget;
        let exceeded = entry.evaluate_exceeded();
        entry.exceeded_dimensions = exceeded;
        entry.preempted = !entry.exceeded_dimensions.is_empty();
        entry.verdict(&sid)
    }

    pub fn charge(
        &mut self,
        session_id: &str,
        cpu_ms: f64,
        memory_mb: f64,
        tokens: u64,
        spend_usd: f64,
        elapsed_ms: f64,
    ) -> Result<PreemptVerdict, String> {
        let d_cpu = require_non_neg_finite(cpu_ms, "cpu_ms")?;
        let d_mem = require_non_neg_finite(memory_mb, "memory_mb")?;
        let d_usd = require_non_neg_finite(spend_usd, "spend_usd")?;
        let d_elapsed = require_non_neg_finite(elapsed_ms, "elapsed_ms")?;

        let sid = Self::normalize_session_id(session_id);
        let default_b = self.default_budget.clone();
        let entry = self
            .sessions
            .entry(sid.clone())
            .or_insert_with(|| SessionQuotaState::new(default_b));

        entry.usage.cpu_ms += d_cpu;
        entry.usage.memory_mb = entry.usage.memory_mb.max(d_mem);
        entry.usage.tokens = entry.usage.tokens.saturating_add(tokens);
        entry.usage.spend_usd += d_usd;
        entry.usage.elapsed_ms = entry.usage.elapsed_ms.max(d_elapsed);
        entry.charges = entry.charges.saturating_add(1);

        let newly_exceeded = entry.evaluate_exceeded();
        for dim in newly_exceeded {
            if !entry.exceeded_dimensions.contains(&dim) {
                entry.exceeded_dimensions.push(dim);
            }
        }
        entry.preempted = entry.preempted || !entry.exceeded_dimensions.is_empty();
        Ok(entry.verdict(&sid))
    }

    pub fn get_status(&self, session_id: &str) -> PreemptVerdict {
        let sid = Self::normalize_session_id(session_id);
        match self.sessions.get(&sid) {
            Some(st) => st.verdict(&sid),
            None => SessionQuotaState::new(self.default_budget.clone()).verdict(&sid),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quota_tracker_preempts_agent_and_robot_with_correct_actions() {
        let mut tracker = QuotaTracker::new();
        tracker.set_budget(
            "agent-1",
            QuotaBudget {
                max_cpu_ms: 100.0,
                max_tokens: 500,
                is_robot: false,
                ..QuotaBudget::default()
            },
        );
        let ok_v = tracker
            .charge("agent-1", 40.0, 10.0, 200, 0.1, 10.0)
            .unwrap();
        assert!(ok_v.allowed);
        assert!(!ok_v.preempted);
        assert_eq!(ok_v.preempt_action, None);

        let exc_v = tracker
            .charge("agent-1", 80.0, 10.0, 100, 0.1, 20.0)
            .unwrap();
        assert!(!exc_v.allowed);
        assert!(exc_v.preempted);
        assert_eq!(
            exc_v.preempt_action.as_deref(),
            Some(PREEMPT_QUOTA_EXCEEDED)
        );
        assert_eq!(exc_v.exceeded_dimensions, vec!["cpu_ms".to_string()]);

        tracker.set_budget(
            "robot-1",
            QuotaBudget {
                deadline_ms: 50.0,
                is_robot: true,
                ..QuotaBudget::default()
            },
        );
        let rob_v = tracker.charge("robot-1", 5.0, 10.0, 0, 0.0, 60.0).unwrap();
        assert!(!rob_v.allowed);
        assert!(rob_v.preempted);
        assert_eq!(rob_v.preempt_action.as_deref(), Some(SIMPLEX_DAMPING_STOP));
        assert_eq!(rob_v.exceeded_dimensions, vec!["deadline_ms".to_string()]);
    }
}
