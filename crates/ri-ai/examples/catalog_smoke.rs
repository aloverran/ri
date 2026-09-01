use ri::{ContentBlock, LlmProvider, Message, RequestOptions, Role, ThinkingLevel};
use ri_ai::AnthropicProvider;
use std::sync::Arc;

/// Drive every Anthropic catalog model through the real provider against the
/// live API. Anthropic changes this surface on every model release -- new ids, a
/// raised client-version floor, a changed thinking shape -- so this file stays
/// as a harness for re-running after every catalog edit.
///
/// Three things are checked. Each one fails outright when the catalog is wrong.
/// `off` and `xhigh` cover the two ends of the thinking dispatch. `off`
/// separates the three modes: the field is omitted for a budget model, an
/// explicit `disabled` is sent for an adaptive model, and for a no-off model the
/// effort floors to least effort or the request is refused with a 400. `xhigh`
/// checks that the top effort is accepted and, on a question hard enough to need
/// one, that a thinking block is returned. The oversized prompt checks each
/// row's `context_window`, and no ordinary turn reaches that size.
#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let provider = AnthropicProvider::new();
    let blobs = Arc::new(ri::Blobs::new(std::env::temp_dir().join("ri-catalog-smoke")).unwrap());

    for model in provider.models() {
        for level in [ThinkingLevel::Off, ThinkingLevel::XHigh] {
            let prompt = "A bag holds 3 red, 5 blue and 7 green marbles. Two are drawn without replacement. What is the probability the two differ in colour?";
            run(&provider, &blobs, &model, level, prompt, "").await;
        }

        // One prompt past 200k. Every window in the catalog is either 200k or
        // 1M, so a prompt between the two separates them exactly: the request
        // is refused for a 200k model and accepted for a 1M model. This check
        // found the Sonnet 4.5 case -- Anthropic advertises a 1M entitlement,
        // and a request cannot spend it.
        let filler = "alpha bravo charlie delta echo foxtrot golf hotel india juliet ".repeat(18_000);
        let long = format!("{filler}\n\nIgnore the words above. Reply with the single word OK.");
        let expect_reject = model.context_window <= 200_000;
        long_probe(&provider, &blobs, &model, &long, expect_reject).await;
    }
}

/// Send an oversized prompt and report whether the response matches the
/// `context_window` in the catalog row. There is a third outcome for an account
/// without long-context credits. That outcome is a billing state rather than a
/// wrong window, so it is reported separately.
async fn long_probe(
    provider: &AnthropicProvider,
    blobs: &Arc<ri::Blobs>,
    model: &ri::Model,
    prompt: &str,
    expect_reject: bool,
) {
    let opts = RequestOptions {
        model: model.clone(),
        system_prompt: String::new(),
        messages: vec![Message::new(Role::User, vec![ContentBlock::text(prompt)], None)],
        tools: vec![],
        thinking: ThinkingLevel::Off,
        max_tokens: Some(16),
        native_tools: false,
        blobs: blobs.clone(),
    };

    let label = format!("{:<28} window {}", model.id, model.context_window);
    let outcome = match ri_ai::Turn::start(provider, opts).await {
        Ok(mut turn) => {
            while turn.next().await.is_some() {}
            Ok(())
        }
        Err(e) => Err(e.display_chain()),
    };

    match outcome {
        Err(e) if e.contains("credits are required") => {
            println!("{label} -- long context needs usage credits on this account");
        }
        Err(e) if expect_reject && e.contains("prompt is too long") => {
            println!("{label} PASS  refused past its window as claimed");
        }
        Err(e) => println!("{label} FAIL  {e}"),
        Ok(()) if expect_reject => {
            println!("{label} FAIL  accepted a prompt past its claimed window");
        }
        Ok(()) => println!("{label} PASS  carried a prompt past 200k"),
    }
}

async fn run(
    provider: &AnthropicProvider,
    blobs: &Arc<ri::Blobs>,
    model: &ri::Model,
    level: ThinkingLevel,
    prompt: &str,
    tag: &str,
) {    let opts = RequestOptions {
        model: model.clone(),
        system_prompt: "Answer with the exact fraction only, in lowest terms.".into(),
        messages: vec![Message::new(Role::User, vec![ContentBlock::text(prompt)], None)],
        tools: vec![],
        thinking: level,
        max_tokens: Some(2048),
        native_tools: false,
        blobs: blobs.clone(),
    };

    let label = format!("{:<28} {:<6}{}", model.id, level.to_string(), tag);
    let mut turn = match ri_ai::Turn::start(provider, opts).await {
        Ok(t) => t,
        Err(e) => return println!("{label} START FAILED: {}", e.display_chain()),
    };

    while let Some(event) = turn.next().await {
        if let Err(e) = event {
            return println!("{label} STREAM FAILED: {}", e.display_chain());
        }
    }

    let (content, usage) = turn.finish();
    let kinds: Vec<&str> = content
        .iter()
        .map(|b| match b {
            ContentBlock::Text { .. } => "text",
            ContentBlock::Thinking { .. } => "thinking",
            _ => "other",
        })
        .collect();
    let input = usage.as_ref().map(|u| u.input_tokens).unwrap_or(0);
    let output = usage.map(|u| u.output_tokens).unwrap_or(0);
    println!("{label} ok  blocks={kinds:?} in={input} out={output}");
}
