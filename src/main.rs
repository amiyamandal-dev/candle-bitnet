use anyhow::Result;
use candle_core::{Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use hf_hub::{api::sync::Api, Repo, RepoType};
use tokenizers::Tokenizer;
use std::io::{self, Write};

mod bitnet;
mod utils;

use bitnet::{BitNetConfig, BitNetForCausalLM, GenerationConfig, KVCache};
use utils::{format_llama3_chat, ConversationHistory};

const FLOATING_DTYPE: candle_core::DType = candle_core::DType::F32;

fn get_optimal_device() -> Result<Device> {
    #[cfg(target_os = "macos")]
    {
        if let Ok(device) = Device::new_metal(0) {
            println!("✓ Using Apple GPU (Metal) - optimal for Apple Silicon");
            return Ok(device);
        }
    }

    #[cfg(feature = "cuda")]
    {
        if let Ok(device) = Device::new_cuda(0) {
            println!("✓ Using NVIDIA GPU (CUDA)");
            return Ok(device);
        }
    }

    println!("⚠ Using CPU - consider using GPU for better performance");
    Ok(Device::Cpu)
}

fn build_model_and_tokenizer() -> Result<(BitNetForCausalLM, Tokenizer, Device)> {
    let device = get_optimal_device()?;
    let model_id = "microsoft/bitnet-b1.58-2B-4T".to_string();
    let revision = "main".to_string();
    let repo = Repo::with_revision(model_id, RepoType::Model, revision);

    println!("🔍 Fetching model files from Hugging Face...");
    let api = Api::new()?;
    let api = api.repo(repo);

    let config_filename = api.get("config.json")?;
    let tokenizer_filename = api.get("tokenizer.json")?;
    let weights_filename = api.get("model.safetensors")?;

    println!("📄 Loading configuration...");
    let config_str = std::fs::read_to_string(config_filename)?;
    let json_config: serde_json::Value = serde_json::from_str(&config_str)?;
    
    let config = BitNetConfig {
        vocab_size: json_config["vocab_size"].as_u64().unwrap_or(128256) as usize,
        hidden_size: json_config["hidden_size"].as_u64().unwrap_or(2560) as usize,
        intermediate_size: json_config["intermediate_size"].as_u64().unwrap_or(6912) as usize,
        num_layers: json_config["num_hidden_layers"].as_u64().unwrap_or(30) as usize,
        num_heads: json_config["num_attention_heads"].as_u64().unwrap_or(20) as usize,
        num_key_value_heads: json_config["num_key_value_heads"].as_u64().unwrap_or(5) as usize,
        max_positions: json_config["max_position_embeddings"].as_u64().unwrap_or(4096) as usize,
        activation: json_config["hidden_act"]
            .as_str()
            .or(json_config["activation"].as_str())
            .unwrap_or("relu2")
            .to_string(),
        rms_norm_eps: json_config["rms_norm_eps"].as_f64().unwrap_or(1e-5),
        rope_theta: json_config["rope_theta"].as_f64().unwrap_or(10000.0) as f32,
    };

    println!("\n📊 Model Configuration:");
    println!("  • Vocab size: {}", config.vocab_size);
    println!("  • Hidden size: {}", config.hidden_size);
    println!("  • Intermediate size: {}", config.intermediate_size);
    println!("  • Number of layers: {}", config.num_layers);
    println!("  • Number of attention heads: {}", config.num_heads);
    println!("  • Number of KV heads: {}", config.num_key_value_heads);
    println!("  • Max position embeddings: {}", config.max_positions);

    println!("\n🔤 Loading tokenizer...");
    let tokenizer = Tokenizer::from_file(tokenizer_filename).map_err(anyhow::Error::msg)?;

    println!("⚙️  Loading model weights to {:?}...", device);
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&[weights_filename], FLOATING_DTYPE, &device)?
    };

    let model = BitNetForCausalLM::load(&vb, &config)?;
    println!("✓ Model loaded successfully!\n");

    Ok((model, tokenizer, device))
}

fn generate_response(
    model: &BitNetForCausalLM,
    tokenizer: &Tokenizer,
    device: &Device,
    user_message: &str,
    system_message: Option<&str>,
    gen_config: &GenerationConfig,
) -> Result<String> {
    let system = system_message.unwrap_or("You are a helpful AI assistant.");
    let chat_prompt = format_llama3_chat(system, user_message);

    // Tokenize
    let encoding = tokenizer
        .encode(chat_prompt.clone(), true)
        .map_err(anyhow::Error::msg)?;
    let tokens = encoding.get_ids();
    let input_ids: Vec<u32> = tokens.iter().map(|&x| x as u32).collect();

    let eos_tokens = vec![128001, 128009, 128008];
    let mut generated_tokens = input_ids.clone();
    let mut cache = KVCache::new(30); // 30 layers

    println!("⚡ Generating response...");
    let start_time = std::time::Instant::now();

    for step in 0..gen_config.max_new_tokens {
        // Only process new tokens after first iteration
        let start_pos = if step == 0 { 0 } else { generated_tokens.len() - 1 };
        let input_len = if step == 0 {
            generated_tokens.len()
        } else {
            1
        };
        
        let current_tokens = &generated_tokens[generated_tokens.len() - input_len..];
        let current_input = Tensor::from_vec(
            current_tokens.to_vec(),
            (1, input_len),
            device
        )?;

        // Forward pass with cache
        let logits = model.forward_with_cache(&current_input, &mut cache, start_pos)?;

        // Get logits for last token
        let last_token_logits = logits.i((0, input_len - 1))?;

        // Sample next token
        let next_token = if gen_config.do_sample {
            sample_token_with_top_p(
                &last_token_logits,
                gen_config.temperature,
                gen_config.top_p,
                &generated_tokens,
                gen_config.repetition_penalty,
            )?
        } else {
            sample_greedy(&last_token_logits)?
        };

        // Check for EOS
        if eos_tokens.contains(&next_token) {
            break;
        }

        generated_tokens.push(next_token);

        // Progress indicator every 20 tokens
        if (step + 1) % 20 == 0 {
            print!(".");
            io::stdout().flush()?;
        }
    }

    let generation_time = start_time.elapsed();
    let tokens_generated = generated_tokens.len() - input_ids.len();
    println!("\n✓ Generated {} tokens in {:.2}s ({:.1} tokens/sec)", 
        tokens_generated,
        generation_time.as_secs_f64(),
        tokens_generated as f64 / generation_time.as_secs_f64()
    );

    // Decode response
    let response_tokens = &generated_tokens[input_ids.len()..];
    let response = tokenizer
        .decode(response_tokens, true)
        .map_err(anyhow::Error::msg)?;

    Ok(response.trim().to_string())
}

fn main() -> Result<()> {
    println!("🚀 BitNet b1.58 2B4T - Native 1-bit LLM");
    println!("{}", "=".repeat(60));

    let args: Vec<String> = std::env::args().collect();
    let (model, tokenizer, device) = build_model_and_tokenizer()?;

    // Default generation config
    let mut gen_config = GenerationConfig::default();

    // Parse generation arguments
    let mut arg_idx = 1;
    while arg_idx < args.len() {
        match args[arg_idx].as_str() {
            "--interactive" | "-i" => {
                return run_interactive_chat(&model, &tokenizer, &device, &gen_config);
            }
            "--max-tokens" => {
                arg_idx += 1;
                if arg_idx < args.len() {
                    gen_config.max_new_tokens = args[arg_idx].parse().unwrap_or(512);
                }
            }
            "--temperature" | "-t" => {
                arg_idx += 1;
                if arg_idx < args.len() {
                    gen_config.temperature = args[arg_idx].parse().unwrap_or(0.7);
                }
            }
            "--top-p" | "-p" => {
                arg_idx += 1;
                if arg_idx < args.len() {
                    gen_config.top_p = args[arg_idx].parse().unwrap_or(0.9);
                }
            }
            "--greedy" => {
                gen_config.do_sample = false;
            }
            _ => {
                // Treat as query
                let user_message = args[arg_idx..].join(" ");
                return run_single_query(&model, &tokenizer, &device, &user_message, &gen_config);
            }
        }
        arg_idx += 1;
    }

    // Default: prompt for single input
    println!("\nEnter your message (or use --interactive for chat mode):");
    print!("👤 You: ");
    io::stdout().flush()?;

    let mut input = String::new();
    io::stdin().read_line(&mut input)?;
    let user_message = input.trim();

    if user_message.is_empty() {
        println!("\nUsage:");
        println!("  cargo run \"Your question here\"");
        println!("  cargo run --interactive");
        println!("  cargo run --max-tokens 1024 \"Your question\"");
        println!("  cargo run --temperature 0.8 --top-p 0.95 \"Question\"");
        return Ok(());
    }

    run_single_query(&model, &tokenizer, &device, user_message, &gen_config)
}

fn run_single_query(
    model: &BitNetForCausalLM,
    tokenizer: &Tokenizer,
    device: &Device,
    user_message: &str,
    gen_config: &GenerationConfig,
) -> Result<()> {
    println!("\n💬 Query: {}", user_message);
    
    let response = generate_response(model, tokenizer, device, user_message, None, gen_config)?;

    println!("\n{}", "=".repeat(60));
    println!("🤖 Response:\n{}", response);
    println!("{}", "=".repeat(60));

    Ok(())
}

fn run_interactive_chat(
    model: &BitNetForCausalLM,
    tokenizer: &Tokenizer,
    device: &Device,
    gen_config: &GenerationConfig,
) -> Result<()> {
    println!("\n🤖 Interactive Chat Mode");
    println!("Commands: 'quit'/'exit' to end, 'clear' to reset, 'help' for info");
    println!("{}", "=".repeat(60));

    let mut history = ConversationHistory::new(
        "You are a helpful, friendly AI assistant.".to_string()
    );

    loop {
        print!("\n👤 You: ");
        io::stdout().flush()?;

        let mut input = String::new();
        io::stdin().read_line(&mut input)?;
        let input = input.trim();

        if input.is_empty() {
            continue;
        }

        match input.to_lowercase().as_str() {
            "quit" | "exit" => {
                println!("👋 Goodbye!");
                break;
            }
            "clear" => {
                history.clear();
                println!("✓ Conversation history cleared");
                continue;
            }
            "help" => {
                println!("Commands:");
                println!("  quit/exit - End conversation");
                println!("  clear - Reset conversation history");
                println!("  help - Show this message");
                continue;
            }
            _ => {}
        }

        history.add_user_message(input.to_string());
        let prompt = history.get_prompt();

        // Generate with conversation context
        let encoding = tokenizer.encode(prompt, true).map_err(anyhow::Error::msg)?;
        let tokens: Vec<u32> = encoding.get_ids().iter().map(|&x| x as u32).collect();
        
        let mut cache = KVCache::new(30);
        let mut generated_tokens = tokens.clone();
        let eos_tokens = vec![128001, 128009, 128008];

        print!("🤖 Assistant: ");
        io::stdout().flush()?;

        let start_time = std::time::Instant::now();

        for step in 0..gen_config.max_new_tokens {
            let start_pos = if step == 0 { 0 } else { generated_tokens.len() - 1 };
            let input_len = if step == 0 { generated_tokens.len() } else { 1 };
            
            let current_tokens = &generated_tokens[generated_tokens.len() - input_len..];
            let current_input = Tensor::from_vec(current_tokens.to_vec(), (1, input_len), device)?;

            let logits = model.forward_with_cache(&current_input, &mut cache, start_pos)?;
            let last_token_logits = logits.i((0, input_len - 1))?;

            let next_token = if gen_config.do_sample {
                sample_token_with_top_p(
                    &last_token_logits,
                    gen_config.temperature,
                    gen_config.top_p,
                    &generated_tokens,
                    gen_config.repetition_penalty,
                )?
            } else {
                sample_greedy(&last_token_logits)?
            };

            if eos_tokens.contains(&next_token) {
                break;
            }

            generated_tokens.push(next_token);
        }

        let response_tokens = &generated_tokens[tokens.len()..];
        let response = tokenizer.decode(response_tokens, true).map_err(anyhow::Error::msg)?;
        let response = response.trim().to_string();

        println!("{}", response);
        
        let elapsed = start_time.elapsed();
        let tokens_gen = generated_tokens.len() - tokens.len();
        println!("   ({} tokens, {:.1} tok/s)", tokens_gen, tokens_gen as f64 / elapsed.as_secs_f64());

        history.add_assistant_message(response);
    }

    Ok(())
}

/// Greedy sampling
fn sample_greedy(logits: &Tensor) -> Result<u32> {
    let logits_vec = logits.to_vec1::<f32>()?;
    let max_idx = logits_vec
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(idx, _)| idx)
        .unwrap_or(0);
    Ok(max_idx as u32)
}

/// Top-p sampling with repetition penalty
fn sample_token_with_top_p(
    logits: &Tensor,
    temperature: f32,
    top_p: f32,
    generated_tokens: &[u32],
    repetition_penalty: f32,
) -> Result<u32> {
    let mut logits_vec = logits.to_vec1::<f32>()?;

    // Apply repetition penalty
    if repetition_penalty != 1.0 {
        for &token in generated_tokens.iter() {
            let idx = token as usize;
            if idx < logits_vec.len() {
                if logits_vec[idx] > 0.0 {
                    logits_vec[idx] /= repetition_penalty;
                } else {
                    logits_vec[idx] *= repetition_penalty;
                }
            }
        }
    }

    // Apply temperature
    if temperature != 1.0 {
        for val in logits_vec.iter_mut() {
            *val /= temperature;
        }
    }

    // Compute softmax
    let max_logit = logits_vec.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut exp_logits: Vec<f32> = logits_vec.iter().map(|&x| (x - max_logit).exp()).collect();
    let sum_exp: f32 = exp_logits.iter().sum();
    for val in exp_logits.iter_mut() {
        *val /= sum_exp;
    }

    // Sort by probability
    let mut prob_indices: Vec<(usize, f32)> = exp_logits
        .iter()
        .enumerate()
        .map(|(i, &p)| (i, p))
        .collect();
    prob_indices.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // Top-p filtering
    let mut cumulative = 0.0;
    let mut cutoff_idx = prob_indices.len();
    for (i, (_, p)) in prob_indices.iter().enumerate() {
        cumulative += p;
        if cumulative >= top_p {
            cutoff_idx = i + 1;
            break;
        }
    }

    let top_tokens = &prob_indices[..cutoff_idx];
    if top_tokens.is_empty() {
        return Ok(prob_indices[0].0 as u32);
    }

    // Renormalize
    let sum: f32 = top_tokens.iter().map(|(_, p)| p).sum();
    if sum == 0.0 {
        return Ok(top_tokens[0].0 as u32);
    }

    // Sample
    use rand::Rng;
    let mut rng = rand::thread_rng();
    let sample = rng.gen::<f32>() * sum;

    let mut cumulative = 0.0;
    for (idx, prob) in top_tokens.iter() {
        cumulative += prob;
        if cumulative >= sample {
            return Ok(*idx as u32);
        }
    }

    Ok(top_tokens[0].0 as u32)
}