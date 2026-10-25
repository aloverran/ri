//! The differences between two JSON values, as text a person reads in a log.
//!
//! Each difference is one line that names its place as a JSON Pointer in
//! brackets and shows both sides. Object fields compare without regard to
//! order. Long values are cut and their full length noted, so the text stays
//! small even when the values are large.

use serde_json::Value;

/// Every place where `actual` differs from `expected`, one line each, or
/// `None` when the two are equal.
///
/// The first ten differences are listed, and a last line counts the rest.
pub fn find_json_difference(expected: &Value, actual: &Value) -> Option<String> {
    let mut lines = Vec::new();
    collect_differences(expected, actual, &mut String::new(), &mut lines);
    if lines.is_empty() {
        return None;
    }
    let total = lines.len();
    if total > MAX_DIFFERENCE_LINES {
        lines.truncate(MAX_DIFFERENCE_LINES);
        lines.push(format!("and {} more differences", total - MAX_DIFFERENCE_LINES));
    }
    Some(lines.join("\n"))
}

const MAX_DIFFERENCE_LINES: usize = 10;
const MAX_VALUE_CHARS: usize = 100;

fn collect_differences(expected: &Value, actual: &Value, pointer: &mut String, lines: &mut Vec<String>) {
    match (expected, actual) {
        (Value::Object(expected_fields), Value::Object(actual_fields)) => {
            for (key, expected_value) in expected_fields {
                let len = pointer.len();
                push_pointer_token(pointer, key);
                match actual_fields.get(key) {
                    Some(actual_value) => collect_differences(expected_value, actual_value, pointer, lines),
                    None => lines.push(describe_missing_value(pointer, expected_value)),
                }
                pointer.truncate(len);
            }
            for (key, actual_value) in actual_fields {
                if !expected_fields.contains_key(key) {
                    let len = pointer.len();
                    push_pointer_token(pointer, key);
                    lines.push(describe_unexpected_value(pointer, actual_value));
                    pointer.truncate(len);
                }
            }
        }
        (Value::Array(expected_items), Value::Array(actual_items)) => {
            for (index, (expected_value, actual_value)) in expected_items.iter().zip(actual_items).enumerate() {
                let len = pointer.len();
                push_pointer_token(pointer, &index.to_string());
                collect_differences(expected_value, actual_value, pointer, lines);
                pointer.truncate(len);
            }
            for (index, expected_value) in expected_items.iter().enumerate().skip(actual_items.len()) {
                let len = pointer.len();
                push_pointer_token(pointer, &index.to_string());
                lines.push(describe_missing_value(pointer, expected_value));
                pointer.truncate(len);
            }
            for (index, actual_value) in actual_items.iter().enumerate().skip(expected_items.len()) {
                let len = pointer.len();
                push_pointer_token(pointer, &index.to_string());
                lines.push(describe_unexpected_value(pointer, actual_value));
                pointer.truncate(len);
            }
        }
        _ if expected == actual => {}
        (Value::String(expected_text), Value::String(actual_text)) => {
            let first_differing_char = expected_text
                .chars()
                .zip(actual_text.chars())
                .take_while(|(a, b)| a == b)
                .count();
            lines.push(format!(
                "[{}] differs at char {}: expected {}, found {}",
                pointer,
                first_differing_char,
                excerpt(expected_text, first_differing_char),
                excerpt(actual_text, first_differing_char),
            ));
        }
        _ => lines.push(format!(
            "[{}] differs: expected {}, found {}",
            pointer, abbreviate(expected), abbreviate(actual),
        )),
    }
}

fn describe_missing_value(pointer: &str, value: &Value) -> String {
    format!("[{}] is missing, expected {}", pointer, abbreviate(value))
}

fn describe_unexpected_value(pointer: &str, value: &Value) -> String {
    format!("[{}] is unexpected, found {}", pointer, abbreviate(value))
}

/// Append one reference token to a JSON Pointer, escaped as RFC 6901 says.
fn push_pointer_token(pointer: &mut String, token: &str) {
    pointer.push('/');
    pointer.push_str(&token.replace('~', "~0").replace('/', "~1"));
}

/// A value's compact JSON, cut after `MAX_VALUE_CHARS` chars with its full
/// length noted. A string's length counts its own chars.
fn abbreviate(value: &Value) -> String {
    if let Value::String(s) = value {
        return excerpt(s, 0);
    }
    let json = value.to_string();
    let count = json.chars().count();
    if count <= MAX_VALUE_CHARS {
        return json;
    }
    let head: String = json.chars().take(MAX_VALUE_CHARS).collect();
    format!("{}... ({} chars)", head, count)
}

/// A string quoted as JSON, or, when it is long, `MAX_VALUE_CHARS` of its
/// chars from a little before char `from`, with its full length noted.
fn excerpt(s: &str, from: usize) -> String {
    let count = s.chars().count();
    if count <= MAX_VALUE_CHARS {
        return Value::from(s).to_string();
    }
    let start = from.saturating_sub(20);
    let cut: String = s.chars().skip(start).take(MAX_VALUE_CHARS).collect();
    let lead = if start > 0 { "..." } else { "" };
    let trail = if start + MAX_VALUE_CHARS < count { "..." } else { "" };
    format!("{}{}{} ({} chars)", lead, Value::from(cut), trail, count)
}
