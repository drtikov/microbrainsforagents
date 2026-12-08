//! Pure-Rust stateful trajectory loop detector (WASM + native C-ABI safe).

use crate::json::{obj, parse_json, to_json_string, JsonValue};

fn is_read_or_search(tool: &str) -> bool {
    matches!(
        tool,
        "read"
            | "read_file"
            | "repo_read"
            | "view_file"
            | "grep"
            | "grep_search"
            | "search_code"
            | "glob"
            | "list_dir"
    )
}

fn is_edit(tool: &str) -> bool {
    matches!(
        tool,
        "edit"
            | "edit_file"
            | "write"
            | "write_file"
            | "multiedit"
            | "notebookedit"
            | "str_replace_editor"
            | "apply_patch"
            | "repo_write"
            | "patch"
    )
}

fn is_search_cmd(tool: &str, cmd: &str) -> bool {
    if matches!(tool, "grep" | "grep_search" | "search_code" | "glob") {
        return true;
    }
    let first = cmd.split_whitespace().next().unwrap_or("");
    matches!(first, "grep" | "rg" | "find" | "fd" | "ag")
}

/// Evaluate recent trajectory events JSON and flag loop/oscillation/budget breaches.
pub fn check_trajectory_json(req_json: &str) -> String {
    let req = match parse_json(req_json.trim()) {
        Ok(v) if v.as_object().is_some() => v,
        _ => {
            return to_json_string(&obj(vec![
                ("state", JsonValue::Str("invalid".to_string())),
                ("findings", JsonValue::Array(Vec::new())),
                ("decision", JsonValue::Str("escalate".to_string())),
                (
                    "reason_code",
                    JsonValue::Str("trajectory_invalid_json".to_string()),
                ),
            ]));
        }
    };

    let max_actions = req
        .get("max_actions")
        .and_then(|v| v.as_i64())
        .filter(|&n| n > 0)
        .unwrap_or(200) as usize;

    let empty: Vec<JsonValue> = Vec::new();
    let events = match req.get("events") {
        Some(JsonValue::Array(items)) => items,
        _ => &empty,
    };

    let mut findings: Vec<String> = Vec::new();
    if events.len() >= max_actions {
        findings.push("action_budget_exhausted".to_string());
    }

    // Extract normalized tuples: (tool, path, cmd)
    let norm: Vec<(String, String, String)> = events
        .iter()
        .map(|ev| {
            let t = ev
                .get("tool")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let p = ev
                .get("path")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .replace('\\', "/")
                .to_ascii_lowercase();
            let c = ev
                .get("cmd")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            (t, p, c)
        })
        .collect();

    if let Some((last_tool, last_path, last_cmd)) = norm.last() {
        // 1) Re-read churn: 3+ reads of the same path without any intervening edit
        if !last_path.is_empty() && is_read_or_search(last_tool) {
            let mut streak = 0usize;
            for (t, p, _) in norm.iter().rev() {
                if is_edit(t) && p == last_path {
                    break;
                }
                if is_read_or_search(t) && p == last_path {
                    streak += 1;
                }
            }
            if streak >= 3 {
                findings.push("reread_churn".to_string());
            }
        }

        // 2) Search loop: 3+ identical search commands without intervening edit
        if is_search_cmd(last_tool, last_cmd) {
            let mut streak = 0usize;
            for (t, _, c) in norm.iter().rev() {
                if is_edit(t) {
                    break;
                }
                if is_search_cmd(t, c) && c == last_cmd {
                    streak += 1;
                }
            }
            if streak >= 3 && !findings.contains(&"search_loop".to_string()) {
                findings.push("search_loop".to_string());
            }
        }

        // 3) Tool oscillation: A -> B -> A -> B over the last 4 calls
        if norm.len() >= 4 {
            let w = &norm[norm.len() - 4..];
            let k = |(t, p, c): &(String, String, String)| format!("{t}|{p}|{c}");
            let (k0, k1, k2, k3) = (k(&w[0]), k(&w[1]), k(&w[2]), k(&w[3]));
            if k0 == k2 && k1 == k3 && k0 != k1 {
                findings.push("tool_oscillation".to_string());
            }
        }
    }

    let (state, decision, reason_code) = if findings.iter().any(|f| f == "action_budget_exhausted")
    {
        ("exhausted", "escalate", "trajectory_budget_exhausted")
    } else if !findings.is_empty() {
        (
            "stalled",
            "escalate",
            match findings[0].as_str() {
                "reread_churn" => "trajectory_reread_churn",
                "search_loop" => "trajectory_search_loop",
                "tool_oscillation" => "trajectory_tool_oscillation",
                _ => "trajectory_loop_detected",
            },
        )
    } else {
        ("running", "allow", "trajectory_clean")
    };

    to_json_string(&obj(vec![
        ("state", JsonValue::Str(state.to_string())),
        (
            "findings",
            JsonValue::Array(findings.into_iter().map(JsonValue::Str).collect()),
        ),
        ("decision", JsonValue::Str(decision.to_string())),
        ("reason_code", JsonValue::Str(reason_code.to_string())),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_reread_churn_and_oscillation() {
        let req = r#"{"events":[{"tool":"Read","path":"a.py"},{"tool":"Read","path":"a.py"},{"tool":"Read","path":"a.py"}]}"#;
        let out = parse_json(&check_trajectory_json(req)).unwrap();
        assert_eq!(
            out.get("decision").and_then(|v| v.as_str()),
            Some("escalate")
        );
        assert_eq!(
            out.get("reason_code").and_then(|v| v.as_str()),
            Some("trajectory_reread_churn")
        );

        let osc = r#"{"events":[{"tool":"Bash","cmd":"ls"},{"tool":"Glob","path":"*.py"},{"tool":"Bash","cmd":"ls"},{"tool":"Glob","path":"*.py"}]}"#;
        let osc_out = parse_json(&check_trajectory_json(osc)).unwrap();
        assert_eq!(
            osc_out.get("reason_code").and_then(|v| v.as_str()),
            Some("trajectory_tool_oscillation")
        );
    }
}
