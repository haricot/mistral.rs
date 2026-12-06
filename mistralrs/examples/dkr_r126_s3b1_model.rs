//! R1.26 first real contiguous-cache qualification, not a deployment claim.
//! Reuse the S6.8.4 raw-logit and deterministic generation request contracts.
use anyhow::{ensure, Context, Result};
use mistralrs::{
    DType, Device, DeviceMapMetadata, GgufModelBuilder, Model, PrefixCacheCapacity, RequestBuilder,
    TextMessageRole,
};
use serde_json::{json, Value};
use std::{path::Path, time::Instant};

fn request(text: &str, raw: bool) -> RequestBuilder {
    RequestBuilder::new()
        .set_deterministic_sampler()
        // The engine validates max_tokens even for raw-logit requests.
        .set_sampler_max_len(if raw { 1 } else { 24 })
        .set_sampler_ignore_eos(!raw)
        .return_logprobs(!raw)
        .set_sampler_topn_logprobs(if raw { 0 } else { 5 })
        .add_message(TextMessageRole::User, text)
}

async fn raw(model: &Model, text: &str) -> Result<Value> {
    let (chunks, tokens) = model.send_raw_chat_request(request(text, true)).await?;
    ensure!(
        !chunks.is_empty() && !tokens.is_empty(),
        "missing raw logits or prompt tokens"
    );
    let mut vocab = None;
    let mut rows = 0usize;
    let mut last = None;
    for chunk in chunks {
        let dims = chunk.dims();
        let v = *dims.last().context("scalar logits")?;
        ensure!(v > 1 && chunk.elem_count() % v == 0, "invalid logits shape");
        ensure!(
            vocab.is_none() || vocab == Some(v),
            "vocabulary changed between chunks"
        );
        vocab = Some(v);
        let count = chunk.elem_count() / v;
        ensure!(count > 0, "empty logits chunk");
        rows += count;
        let last_row = chunk
            .reshape((count, v))?
            .narrow(0, count - 1, 1)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        ensure!(
            last_row.len() == v && last_row.iter().all(|x| x.is_finite()),
            "invalid last vocabulary row"
        );
        last = Some(last_row);
    }
    Ok(json!({"prompt_ids":tokens,"vocab":vocab.unwrap(),"raw_rows":rows,"logits":last.unwrap()}))
}
async fn generation(model: &Model, text: &str) -> Result<Value> {
    let start = Instant::now();
    let response = model.send_chat_request(request(text, false)).await?;
    let wall = start.elapsed().as_secs_f64();
    ensure!(
        response.choices.len() == 1,
        "unexpected generation choice count"
    );
    let choice = &response.choices[0];
    let probs = choice
        .logprobs
        .as_ref()
        .and_then(|p| p.content.as_ref())
        .context("missing generated logprobs")?;
    ensure!(
        response.usage.completion_tokens == 24 && probs.len() == 24,
        "incomplete 24-token generation"
    );
    ensure!(
        probs.iter().all(|p| p.logprob.is_finite()),
        "nonfinite generation logprob"
    );
    // Thinking-enabled templates may place the entire 24-token budget in
    // reasoning_content. Preserve both channels; do not require final prose.
    let content = &choice.message.content;
    let reasoning = &choice.message.reasoning_content;
    ensure!(
        content.is_some() || reasoning.is_some(),
        "both response channels missing"
    );
    // Raw generated token spellings and byte sequences, not retokenized text.
    let tokens = probs
        .iter()
        .map(|p| json!({"token":p.token,"bytes":p.bytes,"logprob":p.logprob}))
        .collect::<Vec<_>>();
    Ok(
        json!({"content":content,"reasoning_content":reasoning,"finish_reason":choice.finish_reason,"tokens":tokens,
        "usage":response.usage,"wall_seconds":wall}),
    )
}

#[tokio::main]
async fn main() -> Result<()> {
    let _evidence = mistralrs_kernel_runtime::RuntimeEvidenceGuard;
    let mode = std::env::var("CANDLE_DKR_IMAGE_MODE")?;
    ensure!(
        mode == "ptx" || mode == "cubin",
        "qualification requires explicit image mode"
    );
    ensure!(
        std::env::var("MISTRALRS_DKR_ARTIFACT_SOURCE").as_deref() == Ok("embedded"),
        "qualification requires embedded typed artifacts"
    );
    ensure!(
        std::env::var("DKR_REQUIRE_MODEL_SCOPE").as_deref() == Ok("1"),
        "scope required"
    );
    ensure!(
        std::env::var_os("DKR_KERNEL_PACKAGES").is_none()
            && std::env::var_os("CANDLE_DKR_S31_DIR").is_none(),
        "unexpected external/legacy root"
    );
    let gguf = std::path::PathBuf::from(std::env::var("DKR_S3B1_GGUF")?);
    ensure!(
        gguf.is_absolute() && gguf.is_file(),
        "absolute local GGUF file missing"
    );
    ensure!(
        gguf.extension().and_then(|s| s.to_str()) == Some("gguf"),
        "expected named GGUF file"
    );
    let dest = std::env::var("DKR_S3B1_OUTPUT")?;
    ensure!(
        !Path::new(&dest).exists(),
        "qualification output already exists"
    );
    let root = mistralrs_kernel_runtime::universal_cuda::KernelExecutionCache::package_root()
        .context("embedded typed root unavailable")?;
    let admission_start = Instant::now();
    let cache = mistralrs_kernel_runtime::universal_cuda::KernelExecutionCache::discover(&root)?;
    let admission_seconds = admission_start.elapsed().as_secs_f64();
    let scope = cache
        .scope_id()
        .context("missing verified scope receipt")?
        .to_owned();
    println!("DKR_R126_S3B1_SCOPE=ADMITTED scope_id={scope} image_mode={mode}");
    let parent = gguf
        .parent()
        .context("GGUF parent")?
        .to_str()
        .context("non-UTF8 GGUF path")?;
    let filename = gguf
        .file_name()
        .context("GGUF filename")?
        .to_str()
        .context("non-UTF8 filename")?;
    let device_start = Instant::now();
    let device = Device::new_cuda(0)?;
    let device_init_seconds = device_start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut builder = GgufModelBuilder::new(parent, vec![filename])
        .with_device(device)
        .with_device_mapping(DeviceMapMetadata::dummy())
        .with_max_num_seqs(1)
        .with_max_model_len(1024)
        .with_prefix_cache_n(PrefixCacheCapacity::DISABLED)
        .with_logging();
    if let Ok(template) = std::env::var("DKR_S3B1_CHAT_TEMPLATE") {
        ensure!(Path::new(&template).is_file(), "chat template missing");
        builder = builder.with_chat_template(template);
    }
    builder = builder.without_paged_attn();
    let model = builder.build().await?;
    let load_seconds = start.elapsed().as_secs_f64();
    let prompts = [
        ("short", "Write one sentence about the Moon.".to_string()),
        (
            "medium",
            "Explain how to verify a matrix multiplication. Use short concrete steps. ".repeat(5),
        ),
    ];
    let mut results = serde_json::Map::new();
    let mut first_raw_seconds = None;
    for (key, prompt) in prompts {
        eprintln!("DKR_R126_S3B1_CASE_BEGIN {key} raw=1");
        let raw_start = Instant::now();
        let a = raw(&model, &prompt)
            .await
            .with_context(|| format!("{key} raw 1"))?;
        if first_raw_seconds.is_none() {
            first_raw_seconds = Some(raw_start.elapsed().as_secs_f64());
        }
        eprintln!("DKR_R126_S3B1_CASE_BEGIN {key} raw=2");
        let b = raw(&model, &prompt)
            .await
            .with_context(|| format!("{key} raw 2"))?;
        eprintln!("DKR_R126_S3B1_CASE_BEGIN {key} generation=1");
        let first = generation(&model, &prompt)
            .await
            .with_context(|| format!("{key} generation 1"))?;
        eprintln!("DKR_R126_S3B1_CASE_BEGIN {key} generation=2");
        let second = generation(&model, &prompt)
            .await
            .with_context(|| format!("{key} generation 2"))?;
        eprintln!("DKR_R126_S3B1_CASE_PASS {key}");
        results.insert(key.into(), json!({"raw":[a,b],"generation":[first,second]}));
    }
    std::fs::write(
        dest,
        serde_json::to_vec(&json!({"schema":"DKR-R126-S3B1-MODEL-V1",
        "mode":mode,"paged_requested":false,"scope_id":scope,"model":gguf.to_string_lossy(),
        "load_seconds":load_seconds,"admission_seconds":admission_seconds,
        "device_init_seconds":device_init_seconds,"first_raw_request_seconds":first_raw_seconds,
        "cases":results}))?,
    )?;
    println!("DKR_R126_S3B1_MODEL=EXECUTED image_mode={mode} coverage=UNPROVEN deployable=false");
    Ok(())
}
